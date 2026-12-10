//! `flyplay body-speed`: drive simulated fly bodies with random drives and time them
//! (milestone 1 of docs/body-plan.md).

use std::time::Instant;

use anyhow::Result;
use flyplay_body::{turned, BodyConfig, BodyEnv};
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
