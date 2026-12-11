//! Closed-loop play: game image → photoreceptors → connectome → steering → game.
//!
//! The game side is any [`Env`], so the same rollouts serve Snake and Doom.
//! Evolution strategies (Stage A) and dopamine learning (Stage B) build on
//! these rollouts in later milestones.

pub mod decode;
pub mod env;
pub mod es;

use flyplay_brain::{ActivityStats, Brain, Params, Readout, Turn};
use flyplay_vision::Retina;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub use env::{Env, GameSummary, Outcome, SnakeEnv};

/// Everything one batch of flies needs to play.
pub struct Agent {
    pub brain: Brain,
    pub params: Params,
    pub retina: Retina,
    pub readout: Readout,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpisodeStats {
    /// Layout (Snake) or scenario (Doom).
    pub layout: u32,
    pub food: u32,
    pub length: usize,
    pub ticks: u32,
    pub reward: f32,
    pub died: bool,
    /// Left and right turns taken; the rest of `ticks` went straight.
    pub left_turns: u32,
    pub right_turns: u32,
}

/// What brain 0 was doing on one tick, for checking activity and the readout.
#[derive(Clone, Copy, Debug)]
pub struct TickProbe {
    pub tick: u32,
    pub activity: ActivityStats,
    /// Mean rate of the steering neurons.
    pub steering_mean: f32,
    /// Left minus right steering rate.
    pub steering_diff: f32,
    /// The value the turn decision used (the difference minus its running baseline, if any).
    pub steering_signal: f32,
    pub turn: Turn,
}

pub fn turn_name(t: Turn) -> &'static str {
    match t.signum() {
        -1 => "Left",
        1 => "Right",
        _ => "Straight",
    }
}

/// Play one game per brain in the batch, until every game ends or `max_ticks`.
pub fn play_brain(
    agent: &mut Agent,
    env: &mut (impl Env + ?Sized),
    seed: u64,
    max_ticks: u32,
    probe: impl FnMut(&TickProbe),
) -> Vec<EpisodeStats> {
    run(agent, env, Start::From(seed), max_ticks, false, probe)
}

/// Like [`play_brain`], but game `b` starts on `seeds[b]`.
pub fn play_brain_seeds(
    agent: &mut Agent,
    env: &mut (impl Env + ?Sized),
    seeds: &[u64],
    max_ticks: u32,
    probe: impl FnMut(&TickProbe),
) -> Vec<EpisodeStats> {
    run(agent, env, Start::Each(seeds), max_ticks, false, probe)
}

/// Run for exactly `ticks` ticks, starting a new game whenever one ends but
/// never resetting the brain, so activity can be watched for as long as needed.
/// Returns every game played, finished or not.
pub fn probe_brain(
    agent: &mut Agent,
    env: &mut (impl Env + ?Sized),
    seed: u64,
    ticks: u32,
    probe: impl FnMut(&TickProbe),
) -> Vec<EpisodeStats> {
    run(agent, env, Start::From(seed), ticks, true, probe)
}

/// How the games of a run start: slot `b` on `seed + b`, or on given seeds.
enum Start<'a> {
    From(u64),
    Each(&'a [u64]),
}

fn run(
    agent: &mut Agent,
    env: &mut (impl Env + ?Sized),
    start: Start,
    max_ticks: u32,
    restart: bool,
    mut probe: impl FnMut(&TickProbe),
) -> Vec<EpisodeStats> {
    let bs = agent.brain.batch();
    assert_eq!(env.batch(), bs, "one game per brain");
    let seed = match start {
        Start::From(seed) => {
            env.reset_all(seed);
            seed
        }
        Start::Each(seeds) => {
            env.reset_each(seeds);
            seeds.iter().copied().max().unwrap_or(0)
        }
    };
    agent.brain.reset();
    agent.readout.reset();
    let mut img = vec![0.0; env.image_side().pow(2)];
    let mut turns: Vec<Turn> = vec![0; bs];
    let mut outcomes: Vec<Outcome> = Vec::with_capacity(bs);
    let mut track = vec![Track::default(); bs];
    let mut finished: Vec<EpisodeStats> = Vec::new();
    let mut next_seed = seed.wrapping_add(bs as u64);

    for tick in 0..max_ticks {
        if env.all_done() {
            break;
        }
        for b in 0..bs {
            if env.done(b) {
                img.fill(0.0);
            } else {
                env.render(b, &mut img);
            }
            agent.retina.apply(&img, &mut agent.brain.ext, bs, b);
        }
        // Stage B: the last decision's progress and punishment drive the dopamine neurons.
        if let Some(pl) = agent.brain.plastic.as_ref() {
            for b in 0..bs {
                let (metres, punished) = match outcomes.get(b) {
                    Some(o) if !env.done(b) => (o.reward, o.punished),
                    _ => (0.0, false),
                };
                pl.drive(&mut agent.brain.ext, b, metres, punished);
            }
        }
        agent.brain.tick(&agent.params);
        agent.brain.learn();
        let signal0 = agent.readout.signal(&agent.brain, 0);
        for (b, t) in turns.iter_mut().enumerate() {
            *t = agent.readout.turn(&agent.brain, b);
        }
        let steering: Vec<u32> = agent.readout.neurons().collect();
        probe(&TickProbe {
            tick,
            activity: agent.brain.stats(0),
            steering_mean: steering.iter().map(|&i| agent.brain.rate(i as usize, 0)).sum::<f32>()
                / steering.len() as f32,
            steering_diff: agent.readout.difference(&agent.brain, 0),
            steering_signal: signal0,
            turn: turns[0],
        });
        step_and_track(env, &turns, &mut outcomes, &mut track);
        if restart {
            for (b, t) in track.iter_mut().enumerate() {
                if env.done(b) {
                    finished.push(episode(env.summary(b), t));
                    env.reset(b, next_seed);
                    next_seed = next_seed.wrapping_add(1);
                    *t = Track::default();
                }
            }
        }
    }
    if restart {
        finished.extend((0..bs).filter(|&b| env.summary(b).ticks > 0).map(|b| episode(env.summary(b), &track[b])));
        return finished;
    }
    collect(env, &track)
}

/// Baseline: the same games played with uniformly random turns.
pub fn play_random(env: &mut (impl Env + ?Sized), seed: u64, max_ticks: u32) -> Vec<EpisodeStats> {
    let n = env.batch();
    env.reset_all(seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA11CE);
    let mut outcomes = Vec::with_capacity(n);
    let mut track = vec![Track::default(); n];
    let mut turns: Vec<Turn> = vec![0; n];
    for _ in 0..max_ticks {
        if env.all_done() {
            break;
        }
        turns.iter_mut().for_each(|t| *t = rng.random_range(0..3usize) as Turn - 1);
        step_and_track(env, &turns, &mut outcomes, &mut track);
    }
    collect(env, &track)
}

/// Baseline: the same games played with one turn every tick (always left, straight or right).
pub fn play_fixed(env: &mut (impl Env + ?Sized), seed: u64, max_ticks: u32, turn: Turn) -> Vec<EpisodeStats> {
    let n = env.batch();
    env.reset_all(seed);
    let mut outcomes = Vec::with_capacity(n);
    let mut track = vec![Track::default(); n];
    let turns: Vec<Turn> = vec![turn; n];
    for _ in 0..max_ticks {
        if env.all_done() {
            break;
        }
        step_and_track(env, &turns, &mut outcomes, &mut track);
    }
    collect(env, &track)
}

/// What happened in one game so far, beyond what the game itself records.
#[derive(Clone, Copy, Debug, Default)]
struct Track {
    died: bool,
    left: u32,
    right: u32,
}

/// Step every game and record deaths and turns, counting only games that were still running.
fn step_and_track(env: &mut (impl Env + ?Sized), turns: &[Turn], outcomes: &mut Vec<Outcome>, track: &mut [Track]) {
    let live: Vec<bool> = (0..env.batch()).map(|b| !env.done(b)).collect();
    env.step(turns, outcomes);
    for (((t, o), &turn), live) in track.iter_mut().zip(outcomes.iter()).zip(turns).zip(live) {
        if live {
            t.died |= o.died;
            t.left += (turn < 0) as u32;
            t.right += (turn > 0) as u32;
        }
    }
}

fn episode(s: GameSummary, t: &Track) -> EpisodeStats {
    EpisodeStats {
        layout: s.level,
        food: s.food,
        length: s.length,
        ticks: s.ticks,
        reward: s.reward,
        died: t.died,
        left_turns: t.left,
        right_turns: t.right,
    }
}

fn collect(env: &(impl Env + ?Sized), track: &[Track]) -> Vec<EpisodeStats> {
    (0..env.batch()).map(|b| episode(env.summary(b), &track[b])).collect()
}

/// Has activity levelled off? Compares the mean rate at the end of the probe
/// with `window` ticks earlier, and checks it is neither dead nor saturated.
pub fn settled(probes: &[TickProbe], window: usize) -> Result<(), String> {
    if probes.len() <= window {
        return Err(format!("only {} ticks; need more than {window}", probes.len()));
    }
    let last = probes[probes.len() - 1].activity;
    let before = probes[probes.len() - 1 - window].activity;
    let drift = (last.mean - before.mean).abs() / last.mean.max(1e-6);
    if last.active < 0.001 {
        Err(format!("activity died out ({:.3}% active)", 100.0 * last.active))
    } else if last.saturated > 0.5 {
        Err(format!("{:.1}% of neurons saturated", 100.0 * last.saturated))
    } else if drift > 0.05 {
        Err(format!("mean rate still changing {:.1}% over the last {window} ticks", 100.0 * drift))
    } else {
        Ok(())
    }
}

/// Mean and 95% confidence half-width (normal approximation).
pub fn mean_ci(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    if n == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let m = xs.iter().sum::<f64>() / n;
    if n < 2.0 {
        return (m, f64::NAN);
    }
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, 1.96 * (var / n).sqrt())
}

pub fn summarize(eps: &[EpisodeStats]) -> String {
    let f = |g: fn(&EpisodeStats) -> f64| mean_ci(&eps.iter().map(g).collect::<Vec<_>>());
    let (food, food_ci) = f(|e| e.food as f64);
    let (ticks, ticks_ci) = f(|e| e.ticks as f64);
    let best = eps.iter().map(|e| e.length).max().unwrap_or(0);
    let deaths = eps.iter().filter(|e| e.died).count();
    let all_ticks = eps.iter().map(|e| e.ticks).sum::<u32>().max(1) as f64;
    let left = 100.0 * eps.iter().map(|e| e.left_turns).sum::<u32>() as f64 / all_ticks;
    let right = 100.0 * eps.iter().map(|e| e.right_turns).sum::<u32>() as f64 / all_ticks;
    format!(
        "games {}  food/game {food:.2} ± {food_ci:.2}  ticks {ticks:.1} ± {ticks_ci:.1}  best length {best}  died {deaths}/{}  turns L {left:.0}% S {:.0}% R {right:.0}%",
        eps.len(),
        eps.len(),
        100.0 - left - right
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use flyplay_brain::{BrainConfig, ReadoutConfig};
    use flyplay_connectome::synth::{synthetic, SynthOptions};
    use flyplay_snake::{GameConfig, View};
    use flyplay_vision::VisionConfig;

    #[test]
    fn random_play_ends_and_is_reproducible() {
        let mut env = SnakeEnv::new(GameConfig::default(), View::default(), vec![0, 1], 16);
        let a = play_random(&mut env, 3, 2000);
        assert_eq!(a, play_random(&mut env, 3, 2000));
        assert!(a.iter().all(|e| e.ticks > 0));
        assert!(a.iter().any(|e| e.died));
        assert!(summarize(&a).starts_with("games 16"));
    }

    #[test]
    fn brain_plays_and_signal_reaches_steering() {
        let c = synthetic(&SynthOptions { neurons: 6000, fan_in: 10, seed: 0 });
        let bcfg = BrainConfig::default();
        let mut agent = Agent {
            brain: Brain::new(&c, bcfg.clone(), 4),
            params: Params::uniform(c.n_cell_types(), 4, &bcfg),
            retina: Retina::new(&c, &VisionConfig::default(), 32).unwrap(),
            readout: Readout::new(&c, ReadoutConfig::default()).unwrap(),
        };
        let mut max_steer = 0.0f32;
        let mut env = SnakeEnv::new(GameConfig::default(), View::default(), vec![0], 4);
        let eps = play_brain(&mut agent, &mut env, 7, 50, |p| {
            max_steer = max_steer.max(p.steering_mean);
        });
        assert_eq!(eps.len(), 4);
        assert!(eps.iter().all(|e| e.ticks > 0));
        assert!(max_steer > 0.0, "no activity reached the steering neurons");
    }

    #[test]
    fn probe_runs_full_length_across_games() {
        let c = synthetic(&SynthOptions { neurons: 3000, fan_in: 10, seed: 0 });
        let bcfg = BrainConfig::default();
        let mut agent = Agent {
            brain: Brain::new(&c, bcfg.clone(), 1),
            params: Params::uniform(c.n_cell_types(), 1, &bcfg),
            retina: Retina::new(&c, &VisionConfig::default(), 32).unwrap(),
            readout: Readout::new(&c, ReadoutConfig::default()).unwrap(),
        };
        let mut probes = vec![];
        let short = GameConfig { timeout_base: 5, timeout_per_length: 0, ..GameConfig::default() };
        let mut env = SnakeEnv::new(short, View::default(), vec![0], 1);
        let eps = probe_brain(&mut agent, &mut env, 1, 60, |p| probes.push(*p));
        assert_eq!(probes.len(), 60);
        assert_eq!(eps.iter().map(|e| e.ticks).sum::<u32>(), 60);
        assert!(eps.len() > 1, "games time out after 5 ticks without food, so several must be played");
    }

    #[test]
    fn settled_detects_drift_death_and_saturation() {
        let p = |mean, active, saturated| TickProbe {
            tick: 0,
            activity: ActivityStats { mean, active, saturated },
            steering_mean: 0.0,
            steering_diff: 0.0,
            steering_signal: 0.0,
            turn: 0,
        };
        let flat: Vec<_> = (0..20).map(|_| p(0.1, 0.4, 0.0)).collect();
        assert!(settled(&flat, 10).is_ok());
        let rising: Vec<_> = (0..20).map(|t| p(0.01 * t as f32, 0.4, 0.0)).collect();
        assert!(settled(&rising, 10).unwrap_err().contains("still changing"));
        assert!(settled(&[p(0.0, 0.0, 0.0); 20], 10).unwrap_err().contains("died out"));
        assert!(settled(&[p(0.9, 1.0, 0.9); 20], 10).unwrap_err().contains("saturated"));
        assert!(settled(&flat[..5], 10).is_err());
    }

    #[test]
    fn ci_of_constant_is_zero() {
        assert_eq!(mean_ci(&[2.0, 2.0, 2.0]), (2.0, 0.0));
    }
}
