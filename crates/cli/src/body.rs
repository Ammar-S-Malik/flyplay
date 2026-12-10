//! `flyplay body-speed`: drive simulated fly bodies with random drives and time them
//! (milestone 1 of docs/body-plan.md).

use std::time::Instant;

use std::path::Path;

use anyhow::Result;
use flyplay_body::{turned, BodyConfig, BodyEnv};
use flyplay_brain::{Brain, Params, Readout};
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
