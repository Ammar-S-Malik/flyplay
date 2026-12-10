//! Turn descending-neuron activity into a game action.
//!
//! Which descending neurons count as steering neurons comes from the config,
//! so the choice can be checked and changed. The defaults (DNa01, DNa02) are
//! descending neurons whose left–right activity difference tracks turning in
//! walking flies (Rayshubskiy et al., 2020; Yang et al., 2024).

use flyplay_connectome::{Connectome, Side};
use serde::{Deserialize, Serialize};

use crate::Brain;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReadoutConfig {
    pub steering_types: Vec<String>,
    /// Mean-rate difference (left minus right) needed to turn rather than go straight.
    pub threshold: f32,
    /// If true, more activity on the left-side neurons means turn left.
    pub ipsilateral: bool,
    /// Respond to changes rather than levels: subtract a running average of
    /// the left-minus-right difference with this time constant, in game ticks.
    /// `0` turns it off and reads the raw difference.
    pub baseline_ticks: f32,
}

impl Default for ReadoutConfig {
    fn default() -> Self {
        ReadoutConfig {
            steering_types: vec!["DNa01".into(), "DNa02".into()],
            threshold: 0.01,
            ipsilateral: true,
            baseline_ticks: 0.0,
        }
    }
}

/// `-1` turn left, `0` straight, `1` turn right.
pub type Turn = i8;

pub struct Readout {
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub cfg: ReadoutConfig,
    /// Running average of the difference, per brain in the batch.
    baseline: Vec<f32>,
}

impl Readout {
    pub fn new(c: &Connectome, cfg: ReadoutConfig) -> anyhow::Result<Readout> {
        let left = c.select(&cfg.steering_types, Some(Side::Left));
        let right = c.select(&cfg.steering_types, Some(Side::Right));
        anyhow::ensure!(
            !left.is_empty() && !right.is_empty(),
            "steering types {:?} have {} left and {} right neurons; need both sides",
            cfg.steering_types,
            left.len(),
            right.len()
        );
        Ok(Readout { left, right, cfg, baseline: Vec::new() })
    }

    /// Left mean rate minus right mean rate, for brain `b`.
    pub fn difference(&self, brain: &Brain, b: usize) -> f32 {
        let mean = |ns: &[u32]| ns.iter().map(|&i| brain.rate(i as usize, b)).sum::<f32>() / ns.len() as f32;
        mean(&self.left) - mean(&self.right)
    }

    /// The value the turn decision uses: the difference, minus its running
    /// average when `baseline_ticks > 0`.
    pub fn signal(&self, brain: &Brain, b: usize) -> f32 {
        self.difference(brain, b) - self.baseline.get(b).copied().unwrap_or(0.0)
    }

    /// Forget the running averages, e.g. when the brains are reset.
    pub fn reset(&mut self) {
        self.baseline.fill(0.0);
    }

    /// Decide brain `b`'s turn for this game tick. Call once per tick per
    /// brain: it also moves the running average toward the current difference.
    pub fn turn(&mut self, brain: &Brain, b: usize) -> Turn {
        let raw = self.difference(brain, b);
        let mut d = raw;
        if self.cfg.baseline_ticks > 0.0 {
            if self.baseline.len() <= b {
                self.baseline.resize(b + 1, 0.0);
            }
            d -= self.baseline[b];
            self.baseline[b] += (raw - self.baseline[b]) / self.cfg.baseline_ticks.max(1.0);
        }
        if !self.cfg.ipsilateral {
            d = -d;
        }
        if d > self.cfg.threshold {
            -1
        } else if d < -self.cfg.threshold {
            1
        } else {
            0
        }
    }

    /// Every neuron the readout looks at.
    pub fn neurons(&self) -> impl Iterator<Item = u32> + '_ {
        self.left.iter().chain(&self.right).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BrainConfig, Params};
    use flyplay_connectome::synth::{synthetic, SynthOptions};

    #[test]
    fn reads_left_right_difference() {
        let c = synthetic(&SynthOptions { neurons: 4000, fan_in: 0, seed: 1 });
        let mut ro = Readout::new(&c, ReadoutConfig::default()).unwrap();
        let mut brain = Brain::new(&c, BrainConfig { tau: 1.0, ..Default::default() }, 3);
        let p = Params::uniform(c.n_cell_types(), 3, &brain.cfg);
        let bs = brain.batch();
        // Brain 0: drive left steering neurons. Brain 1: right. Brain 2: nothing.
        for &i in &ro.left {
            brain.ext[i as usize * bs] = 0.5;
        }
        for &i in &ro.right {
            brain.ext[i as usize * bs + 1] = 0.5;
        }
        brain.step(&p);
        assert_eq!(ro.turn(&brain, 0), -1);
        assert_eq!(ro.turn(&brain, 1), 1);
        assert_eq!(ro.turn(&brain, 2), 0);
    }

    #[test]
    fn baseline_turns_on_changes_not_levels() {
        let c = synthetic(&SynthOptions { neurons: 4000, fan_in: 0, seed: 1 });
        let cfg = ReadoutConfig { baseline_ticks: 3.0, ..Default::default() };
        let mut ro = Readout::new(&c, cfg).unwrap();
        let mut brain = Brain::new(&c, BrainConfig { tau: 1.0, ..Default::default() }, 1);
        let p = Params::uniform(c.n_cell_types(), 1, &brain.cfg);
        let drive = |brain: &mut Brain, ns: &[u32], v: f32| ns.iter().for_each(|&i| brain.ext[i as usize] = v);

        // A steady left bias: turns left at first, then the baseline absorbs it.
        drive(&mut brain, &ro.left, 0.3);
        brain.step(&p);
        assert_eq!(ro.turn(&brain, 0), -1);
        let mut later = vec![];
        for _ in 0..30 {
            later.push(ro.turn(&brain, 0));
        }
        assert!(later[20..].iter().all(|&t| t == 0), "{later:?}");

        // Now the right side rises on top of the bias: a right turn, though left is still higher.
        drive(&mut brain, &ro.right, 0.2);
        brain.step(&p);
        assert!(ro.difference(&brain, 0) > 0.0);
        assert_eq!(ro.turn(&brain, 0), 1);

        ro.reset();
        assert_eq!(ro.signal(&brain, 0), ro.difference(&brain, 0));
    }

    #[test]
    fn missing_side_is_an_error() {
        let c = synthetic(&SynthOptions { neurons: 2000, fan_in: 0, seed: 1 });
        let cfg = ReadoutConfig { steering_types: vec!["local_inh".into()], ..Default::default() };
        assert!(Readout::new(&c, cfg).is_err());
    }
}
