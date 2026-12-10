//! `decode`: is food direction (left or right of the heading) linearly
//! readable from the descending neurons at all?
//!
//! Two image sets, each labelled by which side of the heading the food is on
//! (images with food dead ahead are left out):
//!
//! - `clean`: one food cell on a blank view, at a random position.
//! - `game`: real frames from games played with random moves, food in view.
//!
//! Or, with `--frames`, one set of labelled frames recorded elsewhere, such as
//! Doom frames from `python/doom/look.py`.
//!
//! Each image is held for a few ticks on a fresh brain. Ridge decoders are fit
//! on several feature sets and scored on held-out images:
//!
//! - raw pixels (ceiling: the answer is in the image),
//! - all descending neurons,
//! - the four configured steering neurons,
//! - the current readout rule (left minus right of the steering neurons).

use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use flyplay_snake::{Action, Game, View};
use flyplay_train::decode::fit_and_test;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::Config;
use crate::play::build_agent;

struct Sample {
    image: Vec<f32>,
    /// +1 food to the right of the heading, −1 to the left.
    label: f64,
}

pub fn decode(
    cfg: &Config,
    graph: Option<&Path>,
    frames: Option<&Path>,
    gains: &[f32],
    n: usize,
    ticks: u32,
    seed: u64,
) -> Result<()> {
    let c = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?;
    let descending: Vec<u32> = {
        let idx = c.super_classes.iter().position(|s| s == "descending");
        (0..c.n_neurons() as u32).filter(|&i| idx == Some(c.neurons.super_class[i as usize] as usize)).collect()
    };
    ensure!(!descending.is_empty(), "graph has no neurons of super class 'descending'");

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let sets: Vec<(&str, Vec<Sample>)> = match frames {
        Some(path) => {
            let mut s = load_frames(path, cfg.view.size)?;
            s.shuffle(&mut rng);
            vec![("recorded", s)]
        }
        None => vec![("clean", clean_images(&cfg.view, n, &mut rng)), ("game", game_images(cfg, n, &mut rng))],
    };
    let counts: Vec<String> = sets.iter().map(|(name, s)| format!("{} {name}", s.len())).collect();
    println!("{} descending neurons; {} images; {ticks} ticks per image\n", descending.len(), counts.join(" and "));

    for (name, samples) in &sets {
        let pixels: Vec<Vec<f32>> = samples.iter().map(|s| s.image.clone()).collect();
        let labels: Vec<f64> = samples.iter().map(|s| s.label).collect();
        let r = fit_and_test(&pixels, &labels);
        println!("== {name} images: raw pixels decode at {:.1}% (ceiling)", 100.0 * r.test_accuracy);
        println!(
            "  {:>5} {:>8} {:>13} {:>13} {:>13} {:>8}",
            "gain", "active", "all DNs", "4 steering", "L-R rule", "time"
        );
        for &gain in gains {
            let t = Instant::now();
            let mut run_cfg = cfg.clone();
            run_cfg.brain.gain = gain;
            let (features, steering, rule, active) = simulate(&run_cfg, graph, samples, &descending, ticks)?;
            let dn = fit_and_test(&features, &labels);
            let st = fit_and_test(&steering, &labels);
            println!(
                "  {gain:>5} {:>7.1}% {:>12.1}% {:>12.1}% {:>12.1}% {:>7.1}s",
                100.0 * active,
                100.0 * dn.test_accuracy,
                100.0 * st.test_accuracy,
                100.0 * rule,
                t.elapsed().as_secs_f32()
            );
        }
        println!();
    }
    println!("Chance is 50%. 'L-R rule' scores the current readout's sign on all images, no fitting.");
    Ok(())
}

/// Run every image through a fresh brain; return DN features, steering features,
/// the accuracy of the fixed left-minus-right rule, and the mean share of active neurons.
#[allow(clippy::type_complexity)]
fn simulate(
    cfg: &Config,
    graph: Option<&Path>,
    samples: &[Sample],
    descending: &[u32],
    ticks: u32,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, f64, f32)> {
    let bs = cfg.run.batch.max(1);
    let mut agent = build_agent(cfg, bs, graph)?;
    let steering: Vec<u32> = agent.readout.neurons().collect();
    let (mut dn, mut st) = (Vec::new(), Vec::new());
    let (mut rule_hits, mut active) = (0usize, 0.0f32);
    for chunk in samples.chunks(bs) {
        agent.brain.reset();
        for (b, s) in chunk.iter().enumerate() {
            agent.retina.apply(&s.image, &mut agent.brain.ext, bs, b);
        }
        for _ in 0..ticks {
            agent.brain.tick(&agent.params);
        }
        for (b, s) in chunk.iter().enumerate() {
            dn.push(descending.iter().map(|&i| agent.brain.rate(i as usize, b)).collect());
            st.push(steering.iter().map(|&i| agent.brain.rate(i as usize, b)).collect());
            // The readout turns left when left > right, i.e. predicts "food left" (−1).
            let says_right = agent.readout.difference(&agent.brain, b) < 0.0;
            rule_hits += (says_right == (s.label > 0.0)) as usize;
            active += agent.brain.stats(b).active;
        }
    }
    Ok((dn, st, rule_hits as f64 / samples.len() as f64, active / samples.len() as f32))
}

/// Labelled frames recorded elsewhere (e.g. `python/doom/look.py`):
/// `FLYFRAME`, then `u32` count and `u32` side (little-endian), then per frame
/// `side²` grey bytes (row-major) and one `i8` label (−1 left, +1 right).
fn load_frames(path: &Path, side: usize) -> Result<Vec<Sample>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(bytes.len() >= 16 && &bytes[..8] == b"FLYFRAME", "{} is not a FLYFRAME file", path.display());
    let n = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
    let s = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
    ensure!(s == side, "frames are {s}x{s} but the view is {side}x{side}");
    let rec = s * s + 1;
    ensure!(bytes.len() == 16 + n * rec, "{} has the wrong length for {n} frames", path.display());
    Ok(bytes[16..]
        .chunks_exact(rec)
        .map(|r| Sample {
            image: r[..s * s].iter().map(|&v| v as f32 / 255.0).collect(),
            label: (r[s * s] as i8).signum() as f64,
        })
        .collect())
}

fn clean_images(view: &View, n: usize, rng: &mut ChaCha8Rng) -> Vec<Sample> {
    let ahead = (view.size / view.cell_px - view.cells_behind - 1) as i32;
    let half = (view.size / view.cell_px / 2) as i32 - 1;
    (0..n)
        .map(|_| {
            let fwd = rng.random_range(1..=ahead);
            let right = loop {
                let r = rng.random_range(-half..=half);
                if r != 0 {
                    break r;
                }
            };
            let mut image = vec![view.empty; view.pixels()];
            for py in 0..view.size {
                for px in 0..view.size {
                    if view.cell_offset(px, py) == (fwd, right) {
                        image[py * view.size + px] = view.food;
                    }
                }
            }
            Sample { image, label: right.signum() as f64 }
        })
        .collect()
}

fn game_images(cfg: &Config, n: usize, rng: &mut ChaCha8Rng) -> Vec<Sample> {
    let view = &cfg.view;
    let mut out = Vec::with_capacity(n);
    let mut attempt = 0u64;
    while out.len() < n {
        attempt += 1;
        let layout = cfg.run.layouts[rng.random_range(0..cfg.run.layouts.len())];
        let mut g = Game::new(cfg.game.clone(), layout, cfg.run.seed.wrapping_add(attempt));
        for _ in 0..rng.random_range(0..40) {
            if g.done {
                break;
            }
            g.step(Action::ALL[rng.random_range(0..3)]);
        }
        let Some(food) = g.food.filter(|_| !g.done) else { continue };
        let (hx, hy) = g.head();
        let (fx, fy) = g.dir.delta();
        let (dx, dy) = (food.0 - hx, food.1 - hy);
        let fwd = dx * fx + dy * fy;
        let right = dx * -fy + dy * fx;
        let mut image = vec![0.0; view.pixels()];
        view.render(&g, &mut image);
        let visible = (0..view.size)
            .flat_map(|py| (0..view.size).map(move |px| (px, py)))
            .any(|(px, py)| view.cell_offset(px, py) == (fwd, right));
        if right != 0 && visible {
            out.push(Sample { image, label: right.signum() as f64 });
        }
    }
    out.shuffle(rng);
    out
}
