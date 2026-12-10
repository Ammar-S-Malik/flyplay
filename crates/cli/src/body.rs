//! `flyplay body-speed`: drive simulated fly bodies with random drives and time them
//! (milestone 1 of the former body plan; parked, see docs/plan.md).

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
    bc.wall_sense |= cfg.obstacle.is_some();
    if bc.record.is_some() && policy == Policy::Brain {
        bc.panel = PANEL.iter().map(|s| s.to_string()).collect();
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
        let sides = Inputs::new(cfg, &c, batch);
        Some((eye, readout, brain, params, sides))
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
    let mut survived: Vec<f64> = vec![];
    let mut backed: Vec<f64> = vec![];
    let t0 = Instant::now();
    let mut done = 0;
    while done < episodes {
        let n = batch.min(episodes - done);
        let seeds: Vec<u64> = (0..batch as u64).map(|b| cfg.run.seed + (done as u64 + b) % episodes as u64).collect();
        env.reset_each(&seeds);
        let start: Vec<_> = (0..batch).map(|b| env.state(b)).collect();
        if let Some((eye, readout, brain, params, sides)) = &mut parts {
            brain.reset();
            readout.reset();
            // Warm up on the first view while standing still: activity climbs from zero,
            // unevenly left and right, and the change-based readout reads the climb as
            // steering. After 30 ticks the left side was still rising, which turned the
            // fly left about 45 degrees every 2 s; 100 ticks settle it.
            let bs = brain.batch();
            for b in 0..batch {
                eye.apply(env.eyes(b), &mut brain.ext, bs, b);
                sides.apply(cfg, &env.state(b), &mut brain.ext, bs, b);
            }
            for _ in 0..WARMUP_TICKS {
                brain.tick(params);
                for b in 0..batch {
                    readout.turn(brain, b);
                }
            }
            sides.settle(brain);
            if cfg.readout.baseline_ticks <= 0.0 {
                readout.calibrate(brain);
            }
        }
        let mut path = vec![0.0f64; batch];
        let mut near = vec![f64::INFINITY; batch];
        // A fly on its back is out: its score stops there (it can't right itself).
        let mut out_at: Vec<Option<(usize, u32)>> = vec![None; batch];
        let mut steer = vec![0.0f64; batch];
        let mut back = vec![0.0f32; batch];
        let mut last: Vec<_> = start.clone();
        for k in 0..decisions {
            let s: Vec<f32> = match &mut parts {
                Some((eye, readout, brain, params, sides)) => {
                    let bs = brain.batch();
                    for b in 0..batch {
                        eye.apply(env.eyes(b), &mut brain.ext, bs, b);
                        sides.apply(cfg, &env.state(b), &mut brain.ext, bs, b);
                    }
                    brain.tick(params);
                    for (b, v) in back.iter_mut().enumerate() {
                        *v = sides.backing(cfg, brain, b);
                    }
                    let mean = |ns: &[u32]| {
                        ns.iter().map(|&i| brain.rate(i as usize, 0)).sum::<f32>() / ns.len().max(1) as f32
                    };
                    let panel = [mean(&readout.left), mean(&readout.right), mean(&sides.mdn), mean(&sides.giant_fiber)];
                    env.panel(0, &panel);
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
            let drives: Vec<[f32; 2]> = s
                .iter()
                .enumerate()
                .map(|(b, &s)| {
                    if out_at[b].is_some() {
                        return [0.0, 0.0];
                    }
                    // Backing (MDN) blends both drives toward walking backward.
                    let [l, r] = bc.drives(s);
                    let to = cfg.backing.as_ref().map_or(0.0, |c| c.drive);
                    [l + (to - l) * back[b], r + (to - r) * back[b]]
                })
                .collect();
            env.step(&drives);
            for b in 0..batch {
                let e = env.state(b);
                if e.flipped && out_at[b].is_none() {
                    out_at[b] = Some((k + 1, env.touched(b)));
                }
                path[b] += ((e.x - last[b].x).powi(2) + (e.y - last[b].y).powi(2)).sqrt() as f64;
                steer[b] += s[b].abs() as f64 / decisions as f64;
                backed.push(back[b] as f64);
                if let Some([px, py]) = approach {
                    near[b] = near[b].min(((e.x - px).powi(2) + (e.y - py).powi(2)).sqrt() as f64);
                }
                last[b] = e;
            }
        }
        for b in 0..n {
            let (lasted, score) = out_at[b].unwrap_or((decisions, env.touched(b)));
            touched.push(score as f64);
            survived.push(lasted as f64 * bc.decision as f64);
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
    if cfg.backing.is_some() && !backed.is_empty() {
        let (bk, _) = mean_ci(&backed);
        let on = backed.iter().filter(|&&v| v > 0.0).count() as f64 / backed.len() as f64;
        println!("  backing (MDN): on in {:.1}% of decisions, mean amount {bk:.3}", 100.0 * on);
    }
    let flips = survived.iter().filter(|&&t| t < decisions as f64 * bc.decision as f64 - 1e-6).count();
    if bc.arena.is_some() || flips > 0 {
        let (sv, svci) = mean_ci(&survived);
        println!("  flipped over in {flips} of {} episodes; upright for {sv:.1} ± {svci:.1} s", survived.len());
    }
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

/// The no-training route's first check: drive the neurons of `types` on one side only (as a
/// target seen on that side would), and read the steering neurons' left-right difference.
/// Rows: each type alone, stimulated on the left, then on the right; the difference is
/// relative to the same brain with no stimulation.
pub fn target_probe(cfg: &Config, graph: Option<&Path>, types: &[String], amp: f32, ticks: usize) -> Result<()> {
    use flyplay_connectome::Side;
    let c = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?;
    let readout = Readout::new(&c, cfg.readout.clone())?;
    let params = Params::uniform(c.n_cell_types(), 3, &cfg.brain);
    println!(
        "steering difference (DNa01/02 mean rate, left − right) after driving one type on one side at {amp}; \
         relative to no drive (+ = more left activity, which steers left)"
    );
    println!(
        "{:>10} {:>6} {:>6}   {:>10} {:>10} {:>10} {:>10}",
        "type", "left", "right", "tick 2", "tick 5", "tick 10", "tick 20"
    );
    for t in types {
        let left = c.select(std::slice::from_ref(t), Some(Side::Left));
        let right = c.select(std::slice::from_ref(t), Some(Side::Right));
        if left.is_empty() && right.is_empty() {
            println!("{t:>10}: no neurons of this type");
            continue;
        }
        // Batch member 0: no drive; 1: left side driven; 2: right side driven.
        let mut brain = Brain::new(&c, cfg.brain.clone(), 3);
        for _ in 0..WARMUP_TICKS {
            brain.tick(&params);
        }
        for (b, ns) in [(1usize, &left), (2, &right)] {
            for &n in ns.iter() {
                brain.ext[n as usize * 3 + b] = amp;
            }
        }
        let mut row: Vec<(f32, f32)> = vec![];
        for k in 1..=ticks {
            brain.tick(&params);
            if [2, 5, 10, 20].contains(&k) {
                let base = readout.difference(&brain, 0);
                row.push((readout.difference(&brain, 1) - base, readout.difference(&brain, 2) - base));
            }
        }
        let cells: Vec<String> = row.iter().map(|(l, r)| format!("{l:+.5}/{r:+.5}")).collect();
        println!("{t:>10} {:>6} {:>6}   {}", left.len(), right.len(), cells.join(" "));
    }
    println!("(each cell: left drive / right drive. Ipsilateral steering toward the target: + / −)");
    Ok(())
}

/// The engineered inputs and the backing readout, by neuron.
struct Inputs {
    /// Target cell types on the left and right.
    target: Option<(Vec<u32>, Vec<u32>)>,
    /// Obstacle cell types, both sides.
    obstacle: Vec<u32>,
    /// Backing cell types (MDN), and their mean rate per brain at the end of the warm-up.
    backing: Vec<u32>,
    back_base: Vec<f32>,
    /// For the recording's brain panel.
    mdn: Vec<u32>,
    giant_fiber: Vec<u32>,
}

/// The brain panel's traces, in the order `t1` sends them.
const PANEL: [&str; 4] =
    ["steer left (DNa01/02 L)", "steer right (DNa01/02 R)", "back up (MDN)", "escape (giant fiber)"];

impl Inputs {
    fn new(cfg: &Config, c: &flyplay_connectome::Connectome, batch: usize) -> Inputs {
        use flyplay_connectome::Side;
        Inputs {
            target: cfg
                .target
                .as_ref()
                .map(|t| (c.select(&t.types, Some(Side::Left)), c.select(&t.types, Some(Side::Right)))),
            obstacle: cfg.obstacle.as_ref().map_or(vec![], |o| c.select(&o.types, None)),
            backing: cfg.backing.as_ref().map_or(vec![], |k| c.select(&k.types, None)),
            back_base: vec![0.0; batch],
            mdn: c.select(&["MDN".to_string()], None),
            giant_fiber: c.select(&["DNp01".to_string()], None),
        }
    }

    /// Set brain `b`'s engineered inputs from its fly's state.
    fn apply(&self, cfg: &Config, state: &flyplay_body::BodyState, ext: &mut [f32], batch: usize, b: usize) {
        if let (Some(t), Some((left, right))) = (&cfg.target, &self.target) {
            let [dl, dr] = t.drive(state.target_bearing, state.target_size);
            for &n in left {
                ext[n as usize * batch + b] = dl;
            }
            for &n in right {
                ext[n as usize * batch + b] = dr;
            }
        }
        if let Some(o) = &cfg.obstacle {
            let d = o.drive(state.wall_ahead);
            for &n in &self.obstacle {
                ext[n as usize * batch + b] = d;
            }
        }
    }

    fn mean(&self, brain: &Brain, b: usize) -> f32 {
        self.backing.iter().map(|&i| brain.rate(i as usize, b)).sum::<f32>() / self.backing.len().max(1) as f32
    }

    /// Record each brain's backing level at the end of the warm-up.
    fn settle(&mut self, brain: &Brain) {
        for b in 0..self.back_base.len() {
            self.back_base[b] = self.mean(brain, b);
        }
    }

    /// How much brain `b` backs up now, 0 to 1.
    fn backing(&self, cfg: &Config, brain: &Brain, b: usize) -> f32 {
        match &cfg.backing {
            Some(k) if !self.backing.is_empty() => k.amount(self.mean(brain, b) - self.back_base[b]),
            _ => 0.0,
        }
    }
}

/// For backing up and escape: drive each of `types` on both sides (an obstacle or looming
/// shape ahead) and read the mean rate of each of `read` (such as MDN for backing up and
/// DNp01, the giant fiber, for escape), relative to the same brain with no drive.
pub fn drive_probe(
    cfg: &Config,
    graph: Option<&Path>,
    types: &[String],
    read: &[String],
    amp: f32,
    ticks: usize,
) -> Result<()> {
    let c = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?;
    let params = Params::uniform(c.n_cell_types(), 2, &cfg.brain);
    let readers: Vec<(String, Vec<u32>)> =
        read.iter().map(|r| (r.clone(), c.select(std::slice::from_ref(r), None))).collect();
    for (r, ns) in &readers {
        if ns.is_empty() {
            println!("(no neurons of type {r})");
        }
    }
    println!(
        "mean rate of each read type after driving one type on both sides at {amp}, minus its rate \
         with no drive; in brackets, as a multiple of the no-drive rate"
    );
    println!("{:>8} {:>5}  {:>8}  tick 2 / 5 / 10 / 20", "driven", "cells", "read");
    for t in types {
        let driven = c.select(std::slice::from_ref(t), None);
        if driven.is_empty() {
            println!("{t:>8}: no neurons of this type");
            continue;
        }
        // Batch member 0: no drive; 1: driven.
        let mut brain = Brain::new(&c, cfg.brain.clone(), 2);
        for _ in 0..WARMUP_TICKS {
            brain.tick(&params);
        }
        for &n in &driven {
            brain.ext[n as usize * 2 + 1] = amp;
        }
        let mean = |brain: &Brain, ns: &[u32], b: usize| {
            ns.iter().map(|&i| brain.rate(i as usize, b)).sum::<f32>() / ns.len() as f32
        };
        let mut cells: Vec<Vec<String>> = vec![vec![]; readers.len()];
        for k in 1..=ticks {
            brain.tick(&params);
            if [2, 5, 10, 20].contains(&k) {
                for (j, (_, ns)) in readers.iter().enumerate().filter(|(_, (_, ns))| !ns.is_empty()) {
                    let (off, on) = (mean(&brain, ns, 0), mean(&brain, ns, 1));
                    cells[j].push(format!("{:+.5} ({:.2}x)", on - off, on / off.max(1e-9)));
                }
            }
        }
        for (j, (r, ns)) in readers.iter().enumerate().filter(|(_, (_, ns))| !ns.is_empty()) {
            println!("{t:>8} {:>5}  {r:>8} ({:>2})  {}", driven.len(), ns.len(), cells[j].join("  "));
        }
    }
    Ok(())
}
