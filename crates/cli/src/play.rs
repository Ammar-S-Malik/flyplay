//! `probe` and `play`: run the closed loop from a config file.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use flyplay_brain::{Brain, Params, Readout};
use flyplay_snake::{layout_name, HELD_OUT_LAYOUTS};
use flyplay_train::{
    play_brain, play_random, probe_brain, settled, summarize, turn_name, Agent, EpisodeStats, SnakeEnv,
};
use flyplay_vision::Retina;

use crate::config::Config;

pub fn build_agent(cfg: &Config, batch: usize, graph: Option<&Path>) -> Result<Agent> {
    let path = graph.unwrap_or(&cfg.graph.path);
    let c = flyplay_connectome::load(path)?;
    let retina = Retina::new(&c, &cfg.vision, cfg.view.size)?;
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
    let mut env = SnakeEnv::new(cfg.game.clone(), cfg.view.clone(), cfg.run.layouts[..1].to_vec(), 1);
    let eps = probe_brain(&mut agent, &mut env, cfg.run.seed, ticks, |p| {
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

pub fn play(cfg: &Config, graph: Option<&Path>, random: bool, games: usize, held_out: bool) -> Result<()> {
    let layouts: Vec<u32> = if held_out { HELD_OUT_LAYOUTS.collect() } else { cfg.run.layouts.clone() };
    let names: String = layouts.iter().map(|&l| layout_name(l)).collect();
    let bs = cfg.run.batch.max(1);
    let rounds = games.div_ceil(bs);
    let t = Instant::now();
    let mut all: Vec<EpisodeStats> = Vec::new();
    if random {
        let mut env = SnakeEnv::new(cfg.game.clone(), cfg.view.clone(), layouts.clone(), rounds * bs);
        all = play_random(&mut env, cfg.run.seed, cfg.run.max_ticks);
    } else {
        let mut agent = build_agent(cfg, bs, graph)?;
        let mut env = SnakeEnv::new(cfg.game.clone(), cfg.view.clone(), layouts.clone(), bs);
        for k in 0..rounds {
            let seed = cfg.run.seed + (k * bs) as u64;
            all.extend(play_brain(&mut agent, &mut env, seed, cfg.run.max_ticks, |_| {}));
        }
    }
    println!(
        "policy {}  layouts {names}\n{}\n({:.1}s)",
        if random { "random" } else { "brain" },
        summarize(&all),
        t.elapsed().as_secs_f32()
    );
    Ok(())
}
