//! `probe` and `play`: run the closed loop from a config file.

use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use flyplay_brain::{Brain, Params, Readout};
use flyplay_doom::DoomEnv;
use flyplay_snake::{layout_name, HELD_OUT_LAYOUTS};
use flyplay_train::es::load_gains;
use flyplay_train::{
    play_brain, play_random, probe_brain, settled, summarize, turn_name, Agent, Env, EpisodeStats, SnakeEnv,
};
use flyplay_vision::Retina;

use crate::config::Config;

/// Side of the image the game gives: Doom's eye image, or Snake's view.
fn image_side(cfg: &Config) -> usize {
    cfg.doom.as_ref().map_or(cfg.view.size, |d| d.side)
}

/// `n` games of whichever game the config names; Snake games play `layouts`.
/// Proportional steering needs both halves: a graded readout and a game that turns by degrees.
pub fn check_steering(cfg: &Config) -> Result<()> {
    if let Some(d) = &cfg.doom {
        ensure!(
            (d.turn_degrees > 0.0) == (cfg.readout.proportional > 0.0),
            "proportional steering needs both [doom] turn_degrees and [readout] proportional above 0"
        );
    }
    Ok(())
}

pub fn make_env(cfg: &Config, layouts: &[u32], n: usize) -> Result<Box<dyn Env>> {
    check_steering(cfg)?;
    Ok(match &cfg.doom {
        Some(d) => Box::new(DoomEnv::new(d, n)?),
        None => Box::new(SnakeEnv::new(cfg.game.clone(), cfg.view.clone(), layouts.to_vec(), n)),
    })
}

/// Give every brain in the batch the per-cell-type gains saved by `flyplay evolve`.
pub fn set_gains(agent: &mut Agent, cfg: &Config, graph: Option<&Path>, path: &Path) -> Result<()> {
    let types = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?.cell_types;
    let gains = load_gains(path, &types, cfg.brain.gain).with_context(|| format!("reading {}", path.display()))?;
    for (t, g) in gains.into_iter().enumerate() {
        for b in 0..agent.brain.batch() {
            let i = agent.params.idx(t, b);
            agent.params.gain[i] = g;
        }
    }
    Ok(())
}

pub fn build_agent(cfg: &Config, batch: usize, graph: Option<&Path>) -> Result<Agent> {
    let path = graph.unwrap_or(&cfg.graph.path);
    let c = flyplay_connectome::load(path)?;
    let retina = Retina::new(&c, &cfg.vision, image_side(cfg))?;
    let readout = Readout::new(&c, cfg.readout.clone())?;
    let mut brain = Brain::new(&c, cfg.brain.clone(), batch);
    let lesioned = c.select(&cfg.graph.lesion_types, None);
    brain.lesion(&lesioned);
    eprintln!(
        "graph {} ({} neurons, {} edges)\n  photoreceptor taps {} (uncovered pixels {})\n  steering neurons {} left, {} right\n  lesioned neurons {}",
        path.display(),
        c.n_neurons(),
        c.csr.nnz(),
        retina.taps.len(),
        retina.uncovered_pixels(),
        readout.left.len(),
        readout.right.len(),
        lesioned.len()
    );
    let params = Params::uniform(c.n_cell_types(), batch, &cfg.brain);
    Ok(Agent { brain, params, retina, readout })
}

/// Milestone 2 gate: does activity stay stable and reach the descending neurons?
pub fn probe(cfg: &Config, graph: Option<&Path>, ticks: u32) -> Result<()> {
    let mut agent = build_agent(cfg, 1, graph)?;
    println!(
        "{:>5} {:>9} {:>7} {:>9} {:>11} {:>11}  action",
        "tick", "mean", "active", "saturated", "steer mean", "steer signal"
    );
    let mut probes = Vec::new();
    let turn_threshold = agent.readout.cfg.threshold;
    let mut env = make_env(cfg, &cfg.run.layouts[..1], 1)?;
    let eps = probe_brain(&mut agent, &mut *env, cfg.run.seed, ticks, |p| {
        println!(
            "{:>5} {:>9.5} {:>7.4} {:>9.4} {:>11.6} {:>11.6}  {}",
            p.tick,
            p.activity.mean,
            p.activity.active,
            p.activity.saturated,
            p.steering_mean,
            p.steering_signal,
            turn_name(p.turn)
        );
        probes.push(*p);
    });
    let Some(last) = probes.last() else { return Ok(()) };
    let reached = probes.iter().map(|p| p.steering_mean).fold(0.0f32, f32::max);
    let max_diff = probes.iter().map(|p| p.steering_signal.abs()).fold(0.0f32, f32::max);
    println!("\ngames during probe: {}", summarize(&eps));
    println!(
        "last tick: {:.2}% active, {:.2}% saturated, mean rate {:.5}",
        100.0 * last.activity.active,
        100.0 * last.activity.saturated,
        last.activity.mean
    );
    match settled(&probes, 10) {
        Ok(()) => println!("activity settled: yes"),
        Err(why) => println!("activity settled: NO ({why})"),
    }
    println!("reaches steering neurons: {}  (peak mean rate {reached:.6})", if reached > 1e-4 { "yes" } else { "NO" });
    println!(
        "steering strong enough to turn: {}  (peak |signal| {max_diff:.6}, turn threshold {turn_threshold})",
        if max_diff > turn_threshold { "yes" } else { "NO" }
    );
    Ok(())
}

pub fn play(
    cfg: &Config,
    graph: Option<&Path>,
    random: bool,
    games: usize,
    held_out: bool,
    gains: Option<&Path>,
) -> Result<()> {
    ensure!(!(random && gains.is_some()), "--gains has no effect with --random");
    ensure!(!(held_out && cfg.doom.is_some()), "--held-out is for Snake layouts; Doom has none");
    let layouts: Vec<u32> = if held_out { HELD_OUT_LAYOUTS.collect() } else { cfg.run.layouts.clone() };
    let names = match &cfg.doom {
        Some(d) => format!("scenario {}", d.scenario),
        None => format!("layouts {}", layouts.iter().map(|&l| layout_name(l)).collect::<String>()),
    };
    let bs = cfg.run.batch.max(1);
    let rounds = games.div_ceil(bs);
    let t = Instant::now();
    let mut all: Vec<EpisodeStats> = Vec::new();
    if random && cfg.doom.is_none() {
        // Snake is cheap: play every game at once.
        let mut env = make_env(cfg, &layouts, rounds * bs)?;
        all = play_random(&mut *env, cfg.run.seed, cfg.run.max_ticks);
    } else {
        let mut agent = if random { None } else { Some(build_agent(cfg, bs, graph)?) };
        if let (Some(a), Some(p)) = (&mut agent, gains) {
            set_gains(a, cfg, graph, p)?;
        }
        let mut env = make_env(cfg, &layouts, bs)?;
        for k in 0..rounds {
            let seed = cfg.run.seed + (k * bs) as u64;
            all.extend(match &mut agent {
                Some(a) => play_brain(a, &mut *env, seed, cfg.run.max_ticks, |_| {}),
                None => play_random(&mut *env, seed, cfg.run.max_ticks),
            });
        }
    }
    println!(
        "policy {}  {names}\n{}\n({:.1}s)",
        if random { "random" } else { "brain" },
        summarize(&all),
        t.elapsed().as_secs_f32()
    );
    Ok(())
}
