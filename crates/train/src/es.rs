//! Stage A: evolution strategies over per-cell-type gains, plasticity off.
//!
//! The search is over `θ = ln(gain)` for every cell type. Each generation draws
//! `population / 2` noise directions and plays each one both ways (`θ + σε` and
//! `θ − σε`). All members of a generation play the same episodes, so the
//! comparison between them is not swamped by the luck of the map. Fitness is
//! turned into centred ranks, and Adam moves `θ` along the estimated gradient.
//!
//! The population is one batch of brains sharing the weight matrix: they differ
//! only in their gain vectors, which the brain applies per member.

use std::fmt::Write as _;
use std::path::Path;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

use crate::{play_brain, play_brain_seeds, Agent, Env, EpisodeStats};

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EsConfig {
    /// Noise scale in log-gain: 0.1 tries gains about 10% up or down per cell type.
    pub sigma: f32,
    /// Adam step size, in log-gain.
    pub lr: f32,
    /// Episodes each member plays per generation (all members play the same ones).
    pub episodes: u32,
    /// Decisions per training episode; short to keep generations quick.
    pub max_ticks: u32,
    /// If above `max_ticks`, the training episode cap grows linearly to this over
    /// `ramp_generations`, so later generations practise surviving whole episodes.
    pub max_ticks_final: u32,
    pub ramp_generations: u32,
    /// Fitness is medkits plus this times decisions survived. The default only breaks
    /// ties; about 0.04 counts 25 decisions alive (what one medkit buys) as one medkit.
    pub survival_weight: f32,
    /// Validate the current centre every this many generations.
    pub validate_every: u32,
    /// Validation episodes: seeds 0, 1, 2, ..., the same episodes as the baselines.
    pub validate_episodes: usize,
    /// Seeds the noise and the training episodes, which start at `TRAIN_SEEDS + seed × 100,000`,
    /// away from validation.
    pub seed: u64,
}

impl EsConfig {
    /// The training episode cap in generation `gen` (counted from 1).
    pub fn cap(&self, gen: u32) -> u32 {
        if self.max_ticks_final <= self.max_ticks || self.ramp_generations == 0 {
            return self.max_ticks;
        }
        let f = (gen.saturating_sub(1) as f32 / self.ramp_generations as f32).min(1.0);
        self.max_ticks + ((self.max_ticks_final - self.max_ticks) as f32 * f).round() as u32
    }
}

impl Default for EsConfig {
    fn default() -> Self {
        EsConfig {
            sigma: 0.1,
            lr: 0.02,
            episodes: 2,
            max_ticks: 200,
            max_ticks_final: 0,
            ramp_generations: 0,
            survival_weight: 1e-3,
            validate_every: 5,
            validate_episodes: 32,
            seed: 0,
        }
    }
}

/// Training episodes use seeds from here up; validation uses seeds from 0.
pub const TRAIN_SEEDS: u64 = 1_000_000;

/// One generation's noise: `pairs` directions of `n` values each.
pub struct Noise {
    pub eps: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, Debug)]
pub struct GenStats {
    pub generation: u32,
    /// Mean medkits (or food) per episode over the population.
    pub mean_food: f64,
    /// Best member's mean medkits per episode.
    pub best_food: f64,
    pub mean_ticks: f64,
    /// Size of this generation's change to θ (root mean square, log-gain).
    pub step_rms: f32,
}

pub struct Es {
    pub cfg: EsConfig,
    /// ln(gain) per cell type.
    pub theta: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Es {
    pub fn new(theta: Vec<f32>, cfg: EsConfig) -> Es {
        let n = theta.len();
        Es { cfg, theta, m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }

    pub fn uniform(n_types: usize, gain: f32, cfg: EsConfig) -> Es {
        Es::new(vec![gain.ln(); n_types], cfg)
    }

    pub fn gains(&self) -> Vec<f32> {
        self.theta.iter().map(|t| t.exp()).collect()
    }

    /// Draw `pairs` standard normal directions for generation `gen`.
    pub fn ask(&self, gen: u32, pairs: usize) -> Noise {
        let mut rng = ChaCha8Rng::seed_from_u64(self.cfg.seed.wrapping_mul(0x9E37_79B9).wrapping_add(gen as u64));
        let eps = (0..pairs).map(|_| (0..self.theta.len()).map(|_| normal(&mut rng)).collect()).collect();
        Noise { eps }
    }

    /// Member `2k` tries `θ + σε_k`, member `2k + 1` tries `θ − σε_k`.
    pub fn member_theta(&self, noise: &Noise, member: usize, out: &mut [f32]) {
        let (k, sign) = (member / 2, if member.is_multiple_of(2) { 1.0 } else { -1.0 });
        for ((o, &t), &e) in out.iter_mut().zip(&self.theta).zip(&noise.eps[k]) {
            *o = t + sign * self.cfg.sigma * e;
        }
    }

    /// Update θ from the members' fitness (higher is better), in member order.
    /// Returns the root mean square of the step.
    pub fn tell(&mut self, noise: &Noise, fitness: &[f64]) -> f32 {
        assert_eq!(fitness.len(), 2 * noise.eps.len());
        let ranks = centred_ranks(fitness);
        let pairs = noise.eps.len() as f32;
        let mut grad = vec![0.0f32; self.theta.len()];
        for (k, eps) in noise.eps.iter().enumerate() {
            let w = (ranks[2 * k] - ranks[2 * k + 1]) as f32;
            for (g, &e) in grad.iter_mut().zip(eps) {
                *g += w * e;
            }
        }
        // Adam, ascending.
        let (b1, b2, tiny) = (0.9f32, 0.999f32, 1e-8f32);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        let mut sq = 0.0f64;
        for i in 0..self.theta.len() {
            let g = grad[i] / (pairs * self.cfg.sigma);
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let step = self.cfg.lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + tiny);
            self.theta[i] += step;
            sq += (step as f64).powi(2);
        }
        (sq / self.theta.len().max(1) as f64).sqrt() as f32
    }

    /// Play one generation and update θ.
    pub fn generation(&mut self, agent: &mut Agent, env: &mut (impl Env + ?Sized), gen: u32) -> GenStats {
        let pop = agent.brain.batch();
        assert!(pop >= 2 && pop.is_multiple_of(2), "population (the batch) must be even, got {pop}");
        assert_eq!(agent.params.n_types, self.theta.len());
        let noise = self.ask(gen, pop / 2);
        let mut th = vec![0.0; self.theta.len()];
        for b in 0..pop {
            self.member_theta(&noise, b, &mut th);
            for (t, &x) in th.iter().enumerate() {
                let i = agent.params.idx(t, b);
                agent.params.gain[i] = x.exp();
            }
        }
        let (mut food, mut fitness, mut ticks) = (vec![0.0f64; pop], vec![0.0f64; pop], 0.0f64);
        for e in 0..self.cfg.episodes {
            let seed = TRAIN_SEEDS + self.cfg.seed * 100_000 + gen as u64 * self.cfg.episodes as u64 + e as u64;
            let eps = play_brain_seeds(agent, env, &vec![seed; pop], self.cfg.cap(gen), |_| {});
            for (b, s) in eps.iter().enumerate() {
                food[b] += s.food as f64;
                fitness[b] += s.food as f64 + self.cfg.survival_weight as f64 * s.ticks as f64;
                ticks += s.ticks as f64;
            }
        }
        let n = self.cfg.episodes.max(1) as f64;
        let step_rms = self.tell(&noise, &fitness);
        GenStats {
            generation: gen,
            mean_food: food.iter().sum::<f64>() / (pop as f64 * n),
            best_food: food.iter().cloned().fold(0.0, f64::max) / n,
            mean_ticks: ticks / (pop as f64 * n),
            step_rms,
        }
    }
}

/// Play `episodes` games with every brain set to `gains`, on seeds 0, 1, 2, ...
/// (the baseline episodes when the batch divides them evenly).
pub fn evaluate(
    agent: &mut Agent,
    env: &mut (impl Env + ?Sized),
    gains: &[f32],
    episodes: usize,
    max_ticks: u32,
) -> Vec<EpisodeStats> {
    let bs = agent.brain.batch();
    for (t, &g) in gains.iter().enumerate() {
        for b in 0..bs {
            let i = agent.params.idx(t, b);
            agent.params.gain[i] = g;
        }
    }
    let mut all = Vec::with_capacity(episodes);
    for k in 0..episodes.div_ceil(bs) {
        all.extend(play_brain(agent, env, (k * bs) as u64, max_ticks, |_| {}));
    }
    all.truncate(episodes);
    all
}

/// Ranks scaled to [−0.5, 0.5]; ties share their mean rank.
pub fn centred_ranks(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let mean = (i + j) as f64 / 2.0;
        for &k in &idx[i..=j] {
            r[k] = mean / (n - 1) as f64 - 0.5;
        }
        i = j + 1;
    }
    r
}

fn normal(rng: &mut impl Rng) -> f32 {
    // Box–Muller.
    let u1: f32 = rng.random::<f32>().max(f32::MIN_POSITIVE);
    let u2: f32 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Write gains as `cell type <tab> gain` lines.
pub fn save_gains(path: &Path, types: &[String], gains: &[f32]) -> std::io::Result<()> {
    let mut s = String::new();
    for (t, g) in types.iter().zip(gains) {
        let _ = writeln!(s, "{t}\t{g}");
    }
    std::fs::write(path, s)
}

/// Read gains written by [`save_gains`], in the order of `types`; types missing from the file keep `default`.
pub fn load_gains(path: &Path, types: &[String], default: f32) -> std::io::Result<Vec<f32>> {
    let text = std::fs::read_to_string(path)?;
    let map: std::collections::HashMap<&str, f32> = text
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .filter_map(|(t, g)| g.trim().parse().ok().map(|g| (t, g)))
        .collect();
    Ok(types.iter().map(|t| map.get(t.as_str()).copied().unwrap_or(default)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn episode_cap_grows_to_its_final_value() {
        let c = EsConfig { max_ticks: 200, max_ticks_final: 500, ramp_generations: 10, ..EsConfig::default() };
        assert_eq!((c.cap(1), c.cap(6), c.cap(11), c.cap(50)), (200, 350, 500, 500));
        assert_eq!(EsConfig::default().cap(30), 200);
    }

    #[test]
    fn ranks_are_centred_and_share_ties() {
        assert_eq!(centred_ranks(&[3.0, 1.0, 2.0]), vec![0.5, -0.5, 0.0]);
        assert_eq!(centred_ranks(&[1.0, 1.0, 5.0]), vec![-0.25, -0.25, 0.5]);
    }

    #[test]
    fn members_come_in_mirrored_pairs() {
        let es = Es::uniform(5, 2.0, EsConfig::default());
        let noise = es.ask(0, 2);
        let (mut a, mut b) = (vec![0.0; 5], vec![0.0; 5]);
        es.member_theta(&noise, 2, &mut a);
        es.member_theta(&noise, 3, &mut b);
        for i in 0..5 {
            assert!((a[i] + b[i] - 2.0 * es.theta[i]).abs() < 1e-6);
        }
        assert_eq!(es.ask(7, 2).eps, es.ask(7, 2).eps, "noise must be reproducible");
        assert_ne!(es.ask(7, 2).eps, es.ask(8, 2).eps);
    }

    #[test]
    fn climbs_a_simple_hill() {
        // Fitness peaks at θ = target; ES should get most of the way there.
        let target: Vec<f32> = (0..20).map(|i| (i as f32 / 10.0) - 1.0).collect();
        let mut es = Es::new(vec![0.0; 20], EsConfig { lr: 0.05, ..EsConfig::default() });
        let dist = |th: &[f32]| th.iter().zip(&target).map(|(a, b)| (a - b).powi(2)).sum::<f32>();
        let start = dist(&es.theta);
        let mut th = vec![0.0; 20];
        for gen in 0..300 {
            let noise = es.ask(gen, 8);
            let fitness: Vec<f64> = (0..16)
                .map(|m| {
                    es.member_theta(&noise, m, &mut th);
                    -dist(&th) as f64
                })
                .collect();
            es.tell(&noise, &fitness);
        }
        assert!(dist(&es.theta) < 0.05 * start, "distance {} from start {start}", dist(&es.theta));
    }

    #[test]
    fn a_generation_plays_and_is_reproducible() {
        use crate::SnakeEnv;
        use flyplay_brain::{Brain, BrainConfig, Params, Readout, ReadoutConfig};
        use flyplay_connectome::synth::{synthetic, SynthOptions};
        use flyplay_snake::{GameConfig, View};
        use flyplay_vision::{Retina, VisionConfig};

        let c = synthetic(&SynthOptions { neurons: 3000, fan_in: 10, seed: 0 });
        let run = || {
            let bcfg = BrainConfig::default();
            let mut agent = Agent {
                brain: Brain::new(&c, bcfg.clone(), 4),
                params: Params::uniform(c.n_cell_types(), 4, &bcfg),
                retina: Retina::new(&c, &VisionConfig::default(), 32).unwrap(),
                readout: Readout::new(&c, ReadoutConfig { threshold: 0.0, ..ReadoutConfig::default() }).unwrap(),
            };
            let mut env = SnakeEnv::new(GameConfig::default(), View::default(), vec![0], 4);
            let mut es = Es::uniform(c.n_cell_types(), 1.0, EsConfig { max_ticks: 60, ..EsConfig::default() });
            let s = es.generation(&mut agent, &mut env, 0);
            // Members 0 and 1 are a mirrored pair around θ = 0, so their log-gains cancel.
            let (g0, g1) = (agent.params.gain[agent.params.idx(5, 0)], agent.params.gain[agent.params.idx(5, 1)]);
            assert!((g0.ln() + g1.ln()).abs() < 1e-5 && g0 != g1, "members 0 and 1 get mirrored gains");
            (s.mean_ticks, es.theta)
        };
        let (ticks, theta) = run();
        assert!(ticks > 0.0);
        // This small synthetic brain never steers, so every member scores the same and θ may not move;
        // the point here is that a generation runs and replays exactly.
        assert_eq!(theta, run().1, "same seed, same generation");
    }

    #[test]
    fn gains_round_trip_through_a_file() {
        let dir = std::env::temp_dir().join(format!("flyplay-es-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("gains.tsv");
        let types: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
        save_gains(&p, &types[..2], &[1.5, 0.25]).unwrap();
        assert_eq!(load_gains(&p, &types, 4.0).unwrap(), vec![1.5, 0.25, 4.0]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
