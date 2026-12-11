//! `learn`: Stage B sessions. One brain drives several episodes in a row on different seeds;
//! activity resets between episodes but what its Kenyon cell → MBON synapses learned does not.
//! The conditions (learning, frozen, mushroom body removed) are configs: `[plasticity] lr = 0`
//! freezes, and `[graph] lesion_types` lists the Kenyon cell types to remove them.
//!
//! Writes `episodes.csv` (one line per session and episode) to the output folder and prints the
//! mean score by episode number and the change from the first two episodes to the last two.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use flyplay_train::{mean_ci, play_brain_seeds};

use crate::config::Config;
use crate::play::{build_agent, make_env, set_gains};

/// Stage B sessions use seeds from here up, away from training, validation and evaluation.
pub const LEARN_SEEDS: u64 = 3_000_000;

pub fn learn(
    cfg: &Config,
    graph: Option<&Path>,
    gains: Option<&Path>,
    sessions: usize,
    episodes: usize,
    label: &str,
    out: &Path,
) -> Result<()> {
    let bs = cfg.run.batch;
    ensure!(
        sessions > 0 && sessions.is_multiple_of(bs),
        "sessions ({sessions}) must be a multiple of [run] batch ({bs})"
    );
    ensure!(episodes >= 4, "a session needs at least 4 episodes to compare the first two with the last two");
    let c = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?;
    let types = c.cell_types.clone();
    let mut agent = build_agent(cfg, bs, graph)?;
    if let Some(p) = gains {
        set_gains(&mut agent, cfg, graph, p)?;
    }
    let pc = cfg.plasticity.clone().unwrap_or_default();
    agent.brain.enable_plasticity(&types, pc.clone());
    if let Some(th) = pc.kc_threshold {
        let mut kc_types: Vec<usize> = agent
            .brain
            .plastic
            .as_ref()
            .unwrap()
            .kc_neurons()
            .iter()
            .map(|&k| c.neurons.cell_type[k as usize] as usize)
            .collect();
        kc_types.sort_unstable();
        kc_types.dedup();
        for &t in &kc_types {
            for b in 0..bs {
                let i = agent.params.idx(t, b);
                agent.params.threshold[i] = th;
            }
        }
        eprintln!("  Kenyon cell threshold {th} on {} types (engineered sparseness)", kc_types.len());
    }
    drop(c);
    {
        let p = agent.brain.plastic.as_ref().unwrap();
        eprintln!(
            "  plastic: {} Kenyon cell -> MBON synapses onto {} MBONs from {} Kenyon cells; {} reward and {} punishment dopamine neurons; lr {}",
            p.n_edges(),
            p.n_mbons(),
            p.n_kcs(),
            p.reward_neurons.len(),
            p.punish_neurons.len(),
            pc.lr
        );
    }
    let mut env = make_env(cfg, &cfg.run.layouts, bs)?;
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let mut csv = String::from("session,episode,seed,metres,decisions,depression,kc_trace,kc_active\n");
    // scores[session][episode]
    let mut scores = vec![vec![0.0f64; episodes]; sessions];
    let t0 = Instant::now();
    for round in 0..sessions / bs {
        if let Some(p) = agent.brain.plastic.as_mut() {
            p.reset_learning();
        }
        for k in 0..episodes {
            let seeds: Vec<u64> = (0..bs).map(|b| LEARN_SEEDS + (((round * bs + b) * episodes + k) as u64)).collect();
            let eps = play_brain_seeds(&mut agent, &mut *env, &seeds, cfg.run.max_ticks, |_| {});
            for b in 0..bs {
                let s = round * bs + b;
                let st = agent.brain.plastic.as_ref().unwrap().stats(agent.brain.rates(), b);
                scores[s][k] = eps[b].food as f64;
                writeln!(
                    csv,
                    "{s},{k},{},{},{},{:.5},{:.5},{:.4}",
                    seeds[b], eps[b].food, eps[b].ticks, st.depression, st.kc_trace, st.kc_active
                )?;
            }
            let mean = (0..bs).map(|b| scores[round * bs + b][k]).sum::<f64>() / bs as f64;
            let dep = (0..bs)
                .map(|b| agent.brain.plastic.as_ref().unwrap().stats(agent.brain.rates(), b).depression)
                .sum::<f32>()
                / bs as f32;
            eprintln!(
                "  sessions {}-{}, episode {k}: {mean:.1} m mean, synapses depressed {:.2}% ({:.1} min)",
                round * bs,
                round * bs + bs - 1,
                -100.0 * dep,
                t0.elapsed().as_secs_f32() / 60.0
            );
            std::fs::write(out.join("episodes.csv"), &csv)?;
        }
    }

    println!("{label}: {sessions} sessions of {episodes} episodes, lr {}", pc.lr);
    for k in 0..episodes {
        let (m, ci) = mean_ci(&scores.iter().map(|s| s[k]).collect::<Vec<_>>());
        println!("  episode {k}: {m:.1} ± {ci:.1} m");
    }
    let change: Vec<f64> =
        scores.iter().map(|s| (s[episodes - 2] + s[episodes - 1]) / 2.0 - (s[0] + s[1]) / 2.0).collect();
    let (m, ci) = mean_ci(&change);
    println!("  last two minus first two: {m:+.1} ± {ci:.1} m per session");
    println!("({:.1} min)", t0.elapsed().as_secs_f32() / 60.0);
    Ok(())
}
