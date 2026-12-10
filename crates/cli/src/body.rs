//! `flyplay body-speed`: drive simulated fly bodies with random drives and time them
//! (milestone 1 of docs/body-plan.md).

use std::time::Instant;

use std::path::Path;

use anyhow::{Context, Result};
use flyplay_body::{turned, BodyConfig, BodyEnv};
use flyplay_brain::{Brain, Params, Readout};
use flyplay_train::mean_ci;
use flyplay_vision::compound::CompoundEye;

use crate::config::Config;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub fn speed(flies: &[usize], decisions: usize, vision: bool, exact: bool) -> Result<()> {
    let cfg = BodyConfig { vision, exact, ..BodyConfig::default() };
    println!(
        "body speed: {decisions} decisions of {} ms each, random drives, vision {}, {} loop",
        cfg.decision * 1000.0,
        if vision { "on" } else { "off" },
        if exact { "FlyGym's exact" } else { "lean" }
    );
    for &n in flies {
        let mut env = BodyEnv::new(&cfg, n)?;
        let seeds: Vec<u64> = (0..n as u64).collect();
        env.reset_each(&seeds);
        let start: Vec<_> = (0..n).map(|b| env.state(b)).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let t0 = Instant::now();
        for _ in 0..decisions {
            // A fresh random drive pair per fly, held for one decision.
            let drives: Vec<[f32; 2]> =
                (0..n).map(|_| [rng.random_range(0.2..1.4), rng.random_range(0.2..1.4)]).collect();
            env.step(&drives);
        }
        let secs = t0.elapsed().as_secs_f64();
        let fly_s = decisions as f64 * cfg.decision as f64;
        let mut walked = 0.0;
        let mut turn = 0.0;
        let mut flipped = 0;
        for (b, s) in start.iter().enumerate() {
            let e = env.state(b);
            walked += ((e.x - s.x).powi(2) + (e.y - s.y).powi(2)).sqrt() as f64 / n as f64;
            turn += turned(s.heading, e.heading).abs() as f64 / n as f64;
            flipped += e.flipped as usize;
        }
        println!(
            "{n:>3} flies: {:6.1} decisions/s in total ({:.2} per fly), {:.2}x real time in total; \
             mean {walked:.1} mm walked, {turn:.0} deg net turn, {flipped} flipped",
            (n * decisions) as f64 / secs,
            decisions as f64 / secs,
            n as f64 * fly_s / secs,
        );
    }
    Ok(())
}

/// Milestone 2 gate: the fly stands still with a dark pillar ahead-left, ahead-right,
/// dead ahead or nowhere; its compound eyes drive the connectome through the column
/// map, and DNa01/DNa02 are read on each side, as step 3 of
/// docs/notes/2026-12-09-steering-diagnosis.md did with Doom-like images.
pub fn eye_probe(cfg: &Config, graph: Option<&Path>, ticks: u32, distance: f32, offset: f32) -> Result<()> {
    let path = graph.unwrap_or(&cfg.graph.path);
    let c = flyplay_connectome::load(path)?;
    let eye = CompoundEye::new(&c, &cfg.eye)?;
    for (e, name) in ["left", "right"].iter().enumerate() {
        let (used, cols, dist) = eye.report[e];
        println!(
            "{name} eye: {} ommatidia onto {used} of {cols} FlyWire columns (mean match distance {dist:.2} sd)",
            eye.per_eye
        );
    }
    println!("photoreceptors driven: {} ({:?})", eye.neurons(), cfg.eye.types);
    let readout = Readout::new(&c, cfg.readout.clone())?;
    let scenes: [(&str, Option<[f32; 3]>); 4] = [
        ("none", None),
        ("ahead-left", Some([distance, offset, 1.0])),
        ("ahead-right", Some([distance, -offset, 1.0])),
        ("dead ahead", Some([distance, 0.0, 1.0])),
    ];
    let base = cfg.body.clone().unwrap_or_default();
    let mut views = vec![];
    for (_, p) in &scenes {
        let bc = BodyConfig { vision: true, pillars: p.iter().copied().collect(), ..base.clone() };
        let mut env = BodyEnv::new(&bc, 1)?;
        env.reset_each(&[0]);
        env.step(&[[0.0, 0.0]]); // stand still for one decision
        views.push(env.eyes(0).to_vec());
    }
    let bs = scenes.len();
    let mut brain = Brain::new(&c, cfg.brain.clone(), bs);
    brain.lesion(&c.select(&cfg.graph.lesion_types, None));
    let params = Params::uniform(c.n_cell_types(), bs, &cfg.brain);
    brain.reset();
    for (b, v) in views.iter().enumerate() {
        eye.apply(v, &mut brain.ext, bs, b);
    }
    let mean = |ns: &[u32], b: usize, brain: &Brain| {
        ns.iter().map(|&i| brain.rate(i as usize, b)).sum::<f32>() / ns.len().max(1) as f32
    };
    println!(
        "\nsteering neurons, mean rate left / right (gain {}); pillar {distance} mm ahead, {offset} mm aside",
        cfg.brain.gain
    );
    print!("{:>5}", "tick");
    for (name, _) in &scenes {
        print!(" | {name:^19}");
    }
    println!(" | L−R minus none: ahead-left, ahead-right");
    for t in 0..ticks {
        brain.tick(&params);
        if t < 6 || (t + 1) % 5 == 0 {
            print!("{t:>5}");
            let mut d = vec![];
            for b in 0..bs {
                let (l, r) = (mean(&readout.left, b, &brain), mean(&readout.right, b, &brain));
                d.push(l - r);
                print!(" | {l:.5} / {r:.5}");
            }
            println!(" | {:+.6}, {:+.6}", d[1] - d[0], d[2] - d[0]);
        }
    }
    println!("\n(ipsilateral steering: a pillar on the left should raise L−R above the no-pillar scene, and on the right lower it)");
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, clap::ValueEnum)]
pub enum Policy {
    /// The connectome: compound eyes in, DNa01/DNa02 steering out.
    Brain,
    /// A random steering strength each decision.
    Random,
    /// Always straight.
    Straight,
}

/// Brain ticks on the first view before a T1 episode starts.
const WARMUP_TICKS: usize = 100;

/// Task T1 closed loop (body milestone 3): flies walk among bright pillars for
/// `decisions` decisions; the score is pillars touched per episode.
///
/// With `approach` = (x, y), there is instead one fixed pillar at (x, y) mm (the fly starts
/// at the origin facing +x) and no roaming pillars; the score is the closest approach and
/// the turn toward the pillar's side, a direct check of the steering sign in closed loop.
pub fn t1(
    cfg: &Config,
    graph: Option<&Path>,
    policy: Policy,
    episodes: usize,
    decisions: usize,
    approach: Option<[f32; 2]>,
) -> Result<()> {
    let mut bc = cfg.body.clone().context("this config has no [body] section")?;
    if let Some([x, y]) = approach {
        bc.pillars = vec![[x, y, 1.5]];
        bc.roaming = 0;
    } else if bc.roaming == 0 {
        bc.roaming = 8;
    }
    let batch = cfg.run.batch.clamp(1, episodes);
    let mut env = BodyEnv::new(&bc, batch)?;
    let brain_parts = if policy == Policy::Brain {
        let c = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?;
        let eye = CompoundEye::new(&c, &cfg.eye)?;
        let readout = Readout::new(&c, cfg.readout.clone())?;
        let mut brain = Brain::new(&c, cfg.brain.clone(), batch);
        brain.lesion(&c.select(&cfg.graph.lesion_types, None));
        let params = Params::uniform(c.n_cell_types(), batch, &cfg.brain);
        Some((eye, readout, brain, params))
    } else {
        None
    };
    let mut parts = brain_parts;
    let full = |t: flyplay_brain::Turn| {
        if cfg.readout.proportional > 0.0 {
            t as f32 / flyplay_brain::FULL_TURN as f32
        } else {
            t as f32
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.run.seed);
    let (mut touched, mut walked, mut turning, mut signals) = (vec![], vec![], vec![], vec![]);
    let (mut closest, mut toward) = (vec![], vec![]);
    let mut signed: Vec<f64> = vec![];
    let t0 = Instant::now();
    let mut done = 0;
    while done < episodes {
        let n = batch.min(episodes - done);
        let seeds: Vec<u64> = (0..batch as u64).map(|b| cfg.run.seed + (done as u64 + b) % episodes as u64).collect();
        env.reset_each(&seeds);
        let start: Vec<_> = (0..batch).map(|b| env.state(b)).collect();
        if let Some((eye, readout, brain, params)) = &mut parts {
            brain.reset();
            readout.reset();
            // Warm up on the first view while standing still: activity climbs from zero,
            // unevenly left and right, and the change-based readout reads the climb as
            // steering. After 30 ticks the left side was still rising, which turned the
            // fly left about 45 degrees every 2 s; 100 ticks settle it.
            let bs = brain.batch();
            for b in 0..batch {
                eye.apply(env.eyes(b), &mut brain.ext, bs, b);
            }
            for _ in 0..WARMUP_TICKS {
                brain.tick(params);
                for b in 0..batch {
                    readout.turn(brain, b);
                }
            }
        }
        let mut path = vec![0.0f64; batch];
        let mut near = vec![f64::INFINITY; batch];
        let mut steer = vec![0.0f64; batch];
        let mut last: Vec<_> = start.clone();
        for _ in 0..decisions {
            let s: Vec<f32> = match &mut parts {
                Some((eye, readout, brain, params)) => {
                    let bs = brain.batch();
                    for b in 0..batch {
                        eye.apply(env.eyes(b), &mut brain.ext, bs, b);
                    }
                    brain.tick(params);
                    (0..batch)
                        .map(|b| {
                            signals.push(readout.signal(brain, b) as f64);
                            signed.push(readout.signal(brain, b) as f64);
                            full(readout.turn(brain, b))
                        })
                        .collect()
                }
                None if policy == Policy::Random => (0..batch).map(|_| rng.random_range(-1.0..1.0)).collect(),
                None => vec![0.0; batch],
            };
            let drives: Vec<[f32; 2]> = s.iter().map(|&s| bc.drives(s)).collect();
            env.step(&drives);
            for b in 0..batch {
                let e = env.state(b);
                path[b] += ((e.x - last[b].x).powi(2) + (e.y - last[b].y).powi(2)).sqrt() as f64;
                steer[b] += s[b].abs() as f64 / decisions as f64;
                if let Some([px, py]) = approach {
                    near[b] = near[b].min(((e.x - px).powi(2) + (e.y - py).powi(2)).sqrt() as f64);
                }
                last[b] = e;
            }
        }
        for b in 0..n {
            touched.push(env.touched(b) as f64);
            walked.push(path[b]);
            turning.push(steer[b]);
            if let Some([_, py]) = approach {
                closest.push(near[b]);
                // Positive: turned toward the pillar's side (heading grows to the left, +y).
                toward.push((turned(start[b].heading, env.state(b).heading) * py.signum()) as f64);
            }
        }
        done += n;
        eprint!("\r{done}/{episodes} episodes ({:.0} s)", t0.elapsed().as_secs_f32());
    }
    eprintln!();
    let (t, tci) = mean_ci(&touched);
    let (w, _) = mean_ci(&walked);
    let (st, _) = mean_ci(&turning);
    println!(
        "policy {policy:?}{}  episodes {episodes} × {decisions} decisions ({:.0} s of fly time)  \
         pillars touched {t:.2} ± {tci:.2}  walked {w:.0} mm  mean |steer| {st:.2}  ({:.0} s)",
        if bc.mirror { " (mirrored)" } else { "" },
        decisions as f32 * bc.decision,
        t0.elapsed().as_secs_f32()
    );
    if !closest.is_empty() {
        let (c, cci) = mean_ci(&closest);
        let (tw, twci) = mean_ci(&toward);
        println!(
            "  fixed pillar: closest approach {c:.2} ± {cci:.2} mm; turned toward its side {tw:+.1} ± {twci:.1} deg"
        );
    }
    if !signed.is_empty() {
        let n = signed.len() as f64;
        let mean = signed.iter().sum::<f64>() / n;
        let (pos, neg) = (signed.iter().filter(|&&x| x > 0.0).count(), signed.iter().filter(|&&x| x < 0.0).count());
        let mut v = signed.clone();
        v.sort_by(|a, b| a.total_cmp(b));
        let q = |f: f64| v[((n - 1.0) * f) as usize];
        println!(
            "  signed steering signal (+ = more left activity): mean {mean:+.6}, {pos} positive / {neg} negative,              percentiles 5/25/50/75/95: {:+.6} {:+.6} {:+.6} {:+.6} {:+.6}",
            q(0.05), q(0.25), q(0.5), q(0.75), q(0.95)
        );
    }
    if !signals.is_empty() {
        signals.iter_mut().for_each(|s| *s = s.abs());
        signals.sort_by(|a, b| a.total_cmp(b));
        let q = |p: f64| signals[((signals.len() - 1) as f64 * p) as usize];
        println!(
            "  |steering signal| percentiles 25/50/75/95: {:.6} {:.6} {:.6} {:.6} (threshold {}, full turn {} beyond)",
            q(0.25),
            q(0.5),
            q(0.75),
            q(0.95),
            cfg.readout.threshold,
            cfg.readout.proportional
        );
    }
    Ok(())
}
