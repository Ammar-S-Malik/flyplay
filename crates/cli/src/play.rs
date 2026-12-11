//! `probe` and `play`: run the closed loop from a config file.

use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use flyplay_brain::{Brain, Params, Readout, Turn, FULL_TURN};
use flyplay_doom::DoomEnv;
use flyplay_snake::{layout_name, HELD_OUT_LAYOUTS};
use flyplay_stk::StkEnv;
use flyplay_train::es::load_gains;
use flyplay_train::{
    play_brain, play_fixed, play_random, probe_brain, settled, summarize, turn_name, Agent, Env, EpisodeStats, SnakeEnv,
};
use flyplay_vision::Retina;

use crate::config::Config;

/// Side of the image the game gives: Doom's or SuperTuxKart's eye image, or Snake's view.
pub fn image_side(cfg: &Config) -> usize {
    match (&cfg.doom, &cfg.stk) {
        (Some(d), _) => d.side,
        (_, Some(s)) => s.side,
        _ => cfg.view.size,
    }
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
    ensure!(cfg.doom.is_none() || cfg.stk.is_none(), "a config can have [doom] or [stk], not both");
    Ok(match (&cfg.doom, &cfg.stk) {
        (Some(d), _) => Box::new(DoomEnv::new(d, n)?),
        (_, Some(s)) => {
            let s = flyplay_stk::StkConfig { proportional: cfg.readout.proportional > 0.0, ..s.clone() };
            Box::new(StkEnv::new(&s, n)?)
        }
        _ => Box::new(SnakeEnv::new(cfg.game.clone(), cfg.view.clone(), layouts.to_vec(), n)),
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
        "graph {} ({} neurons, {} edges)\n  photoreceptor taps {} (uncovered pixels {})\n  look-ahead cue taps {}\n  steering neurons {} left, {} right\n  lesioned neurons {}",
        path.display(),
        c.n_neurons(),
        c.csr.nnz(),
        retina.taps.len(),
        retina.uncovered_pixels(),
        retina.cue_taps.len(),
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
    turn: Option<&str>,
    games: usize,
    held_out: bool,
    gains: Option<&Path>,
) -> Result<()> {
    ensure!(!(random && turn.is_some()), "--random and --turn are separate baselines; pick one");
    ensure!(!((random || turn.is_some()) && gains.is_some()), "--gains has no effect without the brain");
    ensure!(
        !(held_out && cfg.doom.is_some()),
        "--held-out is for Snake layouts and SuperTuxKart tracks; Doom has none"
    );
    let mut cfg = cfg.clone();
    if let (true, Some(s)) = (held_out, &mut cfg.stk) {
        ensure!(!s.held_out.is_empty(), "--held-out needs [stk] held_out tracks");
        s.tracks = s.held_out.clone();
    }
    let cfg = &cfg;
    let layouts: Vec<u32> = if held_out { HELD_OUT_LAYOUTS.collect() } else { cfg.run.layouts.clone() };
    let names = match (&cfg.doom, &cfg.stk) {
        (Some(d), _) => format!("scenario {}", d.scenario),
        (_, Some(s)) => format!("tracks {}", s.tracks.join(",")),
        _ => format!("layouts {}", layouts.iter().map(|&l| layout_name(l)).collect::<String>()),
    };
    // A fixed turn at full strength: ±1 for plain readouts, ±127 for proportional ones.
    let full: Turn = if cfg.readout.proportional > 0.0 { FULL_TURN } else { 1 };
    let fixed: Option<Turn> = turn.map(|t| match t {
        "left" => -full,
        "right" => full,
        _ => 0,
    });
    let brain = !random && fixed.is_none();
    let bs = cfg.run.batch.max(1);
    let rounds = games.div_ceil(bs);
    let t = Instant::now();
    let mut all: Vec<EpisodeStats> = Vec::new();
    if random && cfg.doom.is_none() && cfg.stk.is_none() {
        // Snake is cheap: play every game at once.
        let mut env = make_env(cfg, &layouts, rounds * bs)?;
        all = play_random(&mut *env, cfg.run.seed, cfg.run.max_ticks);
    } else {
        let mut agent = if brain { Some(build_agent(cfg, bs, graph)?) } else { None };
        if let (Some(a), Some(p)) = (&mut agent, gains) {
            set_gains(a, cfg, graph, p)?;
        }
        let mut env = make_env(cfg, &layouts, bs)?;
        for k in 0..rounds {
            let seed = cfg.run.seed + (k * bs) as u64;
            all.extend(match (&mut agent, fixed) {
                (Some(a), _) => play_brain(a, &mut *env, seed, cfg.run.max_ticks, |_| {}),
                (None, Some(t)) => play_fixed(&mut *env, seed, cfg.run.max_ticks, t),
                (None, None) => play_random(&mut *env, seed, cfg.run.max_ticks),
            });
        }
    }
    println!(
        "policy {}  {names}\n{}\n({:.1}s)",
        match (random, turn) {
            (true, _) => "random".to_string(),
            (_, Some(t)) => format!("always {t}"),
            _ => "brain".to_string(),
        },
        summarize(&all),
        t.elapsed().as_secs_f32()
    );
    // SuperTuxKart mixes tracks; show each, so a track that rewards one steering habit shows up.
    if let Some(s) = &cfg.stk {
        for (i, track) in s.tracks.iter().enumerate() {
            let eps: Vec<EpisodeStats> = all.iter().filter(|e| e.layout as usize == i).copied().collect();
            if !eps.is_empty() {
                println!("  {track}: {}", summarize(&eps));
            }
        }
    }
    Ok(())
}
