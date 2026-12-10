//! Closed-loop play: game image → photoreceptors → connectome → steering → game.
//!
//! Evolution strategies (Stage A) and dopamine learning (Stage B) build on
//! these rollouts in later milestones.

pub mod decode;

use flyplay_brain::{ActivityStats, Brain, Params, Readout};
use flyplay_snake::{Action, Batch, GameConfig, StepResult, View};
use flyplay_vision::Retina;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Everything one batch of flies needs to play.
pub struct Agent {
    pub brain: Brain,
    pub params: Params,
    pub retina: Retina,
    pub readout: Readout,
    pub view: View,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpisodeStats {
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
    pub action: Action,
}

fn turn_to_action(t: i8) -> Action {
    match t {
        -1 => Action::Left,
        1 => Action::Right,
        _ => Action::Straight,
    }
}

/// Play one game per brain in the batch, until every game ends or `max_ticks`.
pub fn play_brain(
    agent: &mut Agent,
    cfg: &GameConfig,
    layouts: &[u32],
    seed: u64,
    max_ticks: u32,
    probe: impl FnMut(&TickProbe),
) -> Vec<EpisodeStats> {
    run(agent, cfg, layouts, seed, max_ticks, false, probe)
}

/// Run for exactly `ticks` ticks, starting a new game whenever one ends but
/// never resetting the brain, so activity can be watched for as long as needed.
/// Returns every game played, finished or not.
pub fn probe_brain(
    agent: &mut Agent,
    cfg: &GameConfig,
    layouts: &[u32],
    seed: u64,
    ticks: u32,
    probe: impl FnMut(&TickProbe),
) -> Vec<EpisodeStats> {
    run(agent, cfg, layouts, seed, ticks, true, probe)
}

fn run(
    agent: &mut Agent,
    cfg: &GameConfig,
    layouts: &[u32],
    seed: u64,
    max_ticks: u32,
    restart: bool,
    mut probe: impl FnMut(&TickProbe),
) -> Vec<EpisodeStats> {
    let bs = agent.brain.batch();
    let mut games = Batch::new(cfg, bs, layouts, seed);
    agent.brain.reset();
    agent.readout.reset();
    let mut img = vec![0.0; agent.view.pixels()];
    let mut actions = vec![Action::Straight; bs];
    let mut results: Vec<StepResult> = Vec::with_capacity(bs);
    let mut track = vec![Track::default(); bs];
    let mut finished: Vec<EpisodeStats> = Vec::new();
    let mut next_seed = seed.wrapping_add(bs as u64);

    for tick in 0..max_ticks {
        if games.all_done() {
            break;
        }
        for (b, g) in games.games.iter().enumerate() {
            if g.done {
                img.fill(0.0);
            } else {
                agent.view.render(g, &mut img);
            }
            agent.retina.apply(&img, &mut agent.brain.ext, bs, b);
        }
        agent.brain.tick(&agent.params);
        let signal0 = agent.readout.signal(&agent.brain, 0);
        for (b, a) in actions.iter_mut().enumerate() {
            *a = turn_to_action(agent.readout.turn(&agent.brain, b));
        }
        let steering: Vec<u32> = agent.readout.neurons().collect();
        probe(&TickProbe {
            tick,
            activity: agent.brain.stats(0),
            steering_mean: steering.iter().map(|&i| agent.brain.rate(i as usize, 0)).sum::<f32>()
                / steering.len() as f32,
            steering_diff: agent.readout.difference(&agent.brain, 0),
            steering_signal: signal0,
            action: actions[0],
        });
        step_and_track(&mut games, &actions, &mut results, &mut track);
        if restart {
            for (b, t) in track.iter_mut().enumerate() {
                if games.games[b].done {
                    finished.push(episode(&games.games[b], t));
                    games.reset(b, next_seed);
                    next_seed = next_seed.wrapping_add(1);
                    *t = Track::default();
                }
            }
        }
    }
    if restart {
        finished.extend(games.games.iter().zip(&track).filter(|(g, _)| g.ticks > 0).map(|(g, t)| episode(g, t)));
        return finished;
    }
    collect(&games, &track)
}

/// Baseline: the same games played with uniformly random actions.
pub fn play_random(cfg: &GameConfig, layouts: &[u32], n: usize, seed: u64, max_ticks: u32) -> Vec<EpisodeStats> {
    let mut games = Batch::new(cfg, n, layouts, seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA11CE);
    let mut results = Vec::with_capacity(n);
    let mut track = vec![Track::default(); n];
    let mut actions = vec![Action::Straight; n];
    for _ in 0..max_ticks {
        if games.all_done() {
            break;
        }
        actions.iter_mut().for_each(|a| *a = Action::ALL[rng.random_range(0..3)]);
        step_and_track(&mut games, &actions, &mut results, &mut track);
    }
    collect(&games, &track)
}

/// What happened in one game so far, beyond what the game itself records.
#[derive(Clone, Copy, Debug, Default)]
struct Track {
    died: bool,
    left: u32,
    right: u32,
}

/// Step every game and record deaths and turns, counting only games that were still running.
fn step_and_track(games: &mut Batch, actions: &[Action], results: &mut Vec<StepResult>, track: &mut [Track]) {
    let live: Vec<bool> = games.games.iter().map(|g| !g.done).collect();
    games.step(actions, results);
    for (((t, r), a), live) in track.iter_mut().zip(results.iter()).zip(actions).zip(live) {
        if live {
            t.died |= r.died;
            t.left += (*a == Action::Left) as u32;
            t.right += (*a == Action::Right) as u32;
        }
    }
}

fn episode(g: &flyplay_snake::Game, t: &Track) -> EpisodeStats {
    EpisodeStats {
        layout: g.layout,
        food: g.food_eaten,
        length: g.len(),
        ticks: g.ticks,
        reward: g.total_reward,
        died: t.died,
        left_turns: t.left,
        right_turns: t.right,
    }
}

fn collect(games: &Batch, track: &[Track]) -> Vec<EpisodeStats> {
    games.games.iter().zip(track).map(|(g, t)| episode(g, t)).collect()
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
    use flyplay_vision::VisionConfig;

    #[test]
    fn random_play_ends_and_is_reproducible() {
        let cfg = GameConfig::default();
        let a = play_random(&cfg, &[0, 1], 16, 3, 2000);
        assert_eq!(a, play_random(&cfg, &[0, 1], 16, 3, 2000));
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
            view: View::default(),
        };
        let mut max_steer = 0.0f32;
        let eps = play_brain(&mut agent, &GameConfig::default(), &[0], 7, 50, |p| {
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
            view: View::default(),
        };
        let mut probes = vec![];
        let short = GameConfig { timeout_base: 5, timeout_per_length: 0, ..GameConfig::default() };
        let eps = probe_brain(&mut agent, &short, &[0], 1, 60, |p| probes.push(*p));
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
            action: Action::Straight,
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
