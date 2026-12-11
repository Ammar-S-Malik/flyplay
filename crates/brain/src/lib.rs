//! Leaky rate-model simulation of a whole connectome, for a batch of brains.
//!
//! Every brain in a batch shares one weight matrix and differs only in its
//! per-cell-type parameters (gain, threshold, time constant). Gains are
//! applied to each neuron's output before the matrix product, so one pass
//! over the matrix serves the whole batch: a sparse matrix times a dense
//! `neurons × batch` matrix.
//!
//! Per step, for neuron `i` in brain `b`:
//!
//! ```text
//! x_j   = mask_j · gain[type_j, b] · r_j            (output of each neuron)
//! u_i   = Σ_j W_ij x_j + ext_i                      (synaptic + external input)
//! r_i  += (dt / tau[type_i, b]) · (clamp(u_i − threshold[type_i, b], 0, r_max) − r_i)
//! ```
//!
//! State is laid out neuron-major (`r[i * batch + b]`), so the batch values
//! for one neuron sit together and the inner loop is a short dense vector.

mod plastic;
mod readout;

use std::sync::Arc;

use flyplay_connectome::{Connectome, Csr};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Rates below this are set to zero. A rate decaying toward zero otherwise turns into a
/// denormal float, which x86 CPUs handle many times more slowly: in real play this made
/// a tick 2.5–4× slower than on a fresh brain. Nothing this small affects behaviour.
pub const RATE_FLOOR: f32 = 1e-30;

pub use plastic::{Plastic, PlasticStats, PlasticityConfig};
pub use readout::{Readout, ReadoutConfig, Turn, FULL_TURN};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BrainConfig {
    /// Simulation steps per game tick, so activity has time to spread.
    pub steps_per_tick: usize,
    pub dt: f32,
    /// Activity ceiling. Rates are clipped to `[0, r_max]`.
    pub r_max: f32,
    /// Divide each neuron's input weights by their total absolute size,
    /// so a neuron with 5,000 inputs is not driven 1,000× harder than one with 5.
    pub normalize_input: bool,
    /// Multiplies every weight after normalisation.
    pub weight_scale: f32,
    /// Starting values for every cell type.
    pub gain: f32,
    pub threshold: f32,
    pub tau: f32,
}

impl Default for BrainConfig {
    fn default() -> Self {
        BrainConfig {
            steps_per_tick: 10,
            dt: 1.0,
            r_max: 1.0,
            normalize_input: true,
            weight_scale: 1.0,
            gain: 1.0,
            threshold: 0.0,
            tau: 5.0,
        }
    }
}

/// Weights ready for simulation: scaled, optionally normalised per neuron.
pub fn prepare_weights(csr: &Csr, cfg: &BrainConfig) -> Csr {
    let mut out = csr.clone();
    for i in 0..out.n_rows() {
        let (a, b) = (out.row_ptr[i] as usize, out.row_ptr[i + 1] as usize);
        let row = &mut out.w[a..b];
        let scale = if cfg.normalize_input {
            let total: f32 = row.iter().map(|w| w.abs()).sum();
            if total > 0.0 {
                cfg.weight_scale / total
            } else {
                0.0
            }
        } else {
            cfg.weight_scale
        };
        row.iter_mut().for_each(|w| *w *= scale);
    }
    out
}

/// Per-cell-type parameters for every brain in a batch, stored `[type * batch + b]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub n_types: usize,
    pub batch: usize,
    pub gain: Vec<f32>,
    pub threshold: Vec<f32>,
    pub tau: Vec<f32>,
}

impl Params {
    pub fn uniform(n_types: usize, batch: usize, cfg: &BrainConfig) -> Params {
        let k = n_types * batch;
        Params { n_types, batch, gain: vec![cfg.gain; k], threshold: vec![cfg.threshold; k], tau: vec![cfg.tau; k] }
    }

    pub fn idx(&self, cell_type: usize, b: usize) -> usize {
        cell_type * self.batch + b
    }
}

/// Activity summary for one brain, used to check that activity neither dies nor saturates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ActivityStats {
    pub mean: f32,
    /// Share of neurons above 1% of `r_max`.
    pub active: f32,
    /// Share of neurons above 99% of `r_max`.
    pub saturated: f32,
}

pub struct Brain {
    w: Arc<Csr>,
    cell_type: Arc<Vec<u32>>,
    n_types: usize,
    pub cfg: BrainConfig,
    batch: usize,
    /// Rates, `[neuron * batch + b]`.
    r: Vec<f32>,
    /// Gained outputs, same layout.
    x: Vec<f32>,
    /// External input current, same layout. Cleared by the caller each tick.
    pub ext: Vec<f32>,
    /// 1 for live neurons, 0 for lesioned ones.
    mask: Vec<f32>,
    /// Stage B: learned changes to Kenyon cell → MBON synapses, if learning is on.
    pub plastic: Option<Plastic>,
}

impl Brain {
    pub fn new(c: &Connectome, cfg: BrainConfig, batch: usize) -> Brain {
        let w = Arc::new(prepare_weights(&c.csr, &cfg));
        Brain::with_weights(w, Arc::new(c.neurons.cell_type.clone()), c.n_cell_types(), cfg, batch)
    }

    /// Share already-prepared weights between brains, e.g. across threads.
    pub fn with_weights(
        w: Arc<Csr>,
        cell_type: Arc<Vec<u32>>,
        n_types: usize,
        cfg: BrainConfig,
        batch: usize,
    ) -> Brain {
        let n = w.n_rows();
        assert_eq!(cell_type.len(), n);
        assert!(batch > 0);
        Brain {
            w,
            cell_type,
            n_types,
            cfg,
            batch,
            r: vec![0.0; n * batch],
            x: vec![0.0; n * batch],
            ext: vec![0.0; n * batch],
            mask: vec![1.0; n],
            plastic: None,
        }
    }

    /// Turn on Stage B plasticity (Kenyon cell → MBON), starting from no learned change.
    pub fn enable_plasticity(&mut self, type_names: &[String], cfg: PlasticityConfig) {
        self.plastic = Some(Plastic::new(&self.w, &self.cell_type, type_names, cfg, self.batch));
    }

    /// One Stage B learning update from the current rates (call once per tick).
    pub fn learn(&mut self) {
        if let Some(p) = self.plastic.as_mut() {
            p.learn(&self.r);
        }
    }

    pub fn n_neurons(&self) -> usize {
        self.mask.len()
    }

    pub fn n_types(&self) -> usize {
        self.n_types
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn weights(&self) -> &Arc<Csr> {
        &self.w
    }

    pub fn rate(&self, neuron: usize, b: usize) -> f32 {
        self.r[neuron * self.batch + b]
    }

    pub fn rates(&self) -> &[f32] {
        &self.r
    }

    /// Silence neurons for a lesion experiment. They neither fire nor pass input on.
    pub fn lesion(&mut self, neurons: &[u32]) {
        for &i in neurons {
            self.mask[i as usize] = 0.0;
            self.r[i as usize * self.batch..(i as usize + 1) * self.batch].fill(0.0);
        }
    }

    /// Reset all activity to zero (between games), keeping lesions and anything learned.
    pub fn reset(&mut self) {
        self.r.fill(0.0);
        self.ext.fill(0.0);
        if let Some(p) = self.plastic.as_mut() {
            p.reset_traces();
        }
    }

    /// Reset one brain of the batch.
    pub fn reset_member(&mut self, b: usize) {
        let bs = self.batch;
        self.r.iter_mut().skip(b).step_by(bs).for_each(|v| *v = 0.0);
    }

    pub fn step(&mut self, p: &Params) {
        let bs = self.batch;
        assert_eq!((p.batch, p.n_types), (bs, self.n_types), "params shape does not match brain");
        let ct = &*self.cell_type;
        let mask = &self.mask;

        self.x.par_chunks_mut(bs).zip(self.r.par_chunks(bs)).enumerate().with_min_len(1024).for_each(|(j, (x, r))| {
            let t = ct[j] as usize * bs;
            let g = &p.gain[t..t + bs];
            let m = mask[j];
            for b in 0..bs {
                x[b] = m * g[b] * r[b];
            }
        });

        let (w, x, plastic) = (&*self.w, &self.x, self.plastic.as_ref());
        let (dt, r_max) = (self.cfg.dt, self.cfg.r_max);
        self.r.par_chunks_mut(bs).zip(self.ext.par_chunks(bs)).enumerate().with_min_len(256).for_each(|(i, (r, e))| {
            let (cols, ws) = w.row(i);
            let t = ct[i] as usize * bs;
            let m = mask[i];
            const LANES: usize = 16;
            for b0 in (0..bs).step_by(LANES) {
                let lanes = LANES.min(bs - b0);
                let mut acc = [0.0f32; LANES];
                for (&c, &wv) in cols.iter().zip(ws) {
                    let xs = &x[c as usize * bs + b0..c as usize * bs + b0 + lanes];
                    for l in 0..lanes {
                        acc[l] += wv * xs[l];
                    }
                }
                if let Some(pl) = plastic {
                    pl.add_row(i, x, b0, lanes, &mut acc);
                }
                for (l, &a) in acc.iter().enumerate().take(lanes) {
                    let b = b0 + l;
                    let target = (a + e[b] - p.threshold[t + b]).clamp(0.0, r_max);
                    let alpha = (dt / p.tau[t + b]).min(1.0);
                    let v = m * (r[b] + alpha * (target - r[b]));
                    r[b] = if v < RATE_FLOOR { 0.0 } else { v };
                }
            }
        });
    }

    /// Run `steps_per_tick` steps with the current external input.
    pub fn tick(&mut self, p: &Params) {
        for _ in 0..self.cfg.steps_per_tick {
            self.step(p);
        }
    }

    pub fn stats(&self, b: usize) -> ActivityStats {
        let n = self.n_neurons();
        let (lo, hi) = (0.01 * self.cfg.r_max, 0.99 * self.cfg.r_max);
        let (mut sum, mut active, mut sat) = (0.0f64, 0usize, 0usize);
        for i in 0..n {
            let v = self.r[i * self.batch + b];
            sum += v as f64;
            active += (v > lo) as usize;
            sat += (v > hi) as usize;
        }
        ActivityStats {
            mean: (sum / n as f64) as f32,
            active: active as f32 / n as f32,
            saturated: sat as f32 / n as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flyplay_connectome::{Neurons, Nt, Side};

    /// A chain 0 -> 1 -> 2 -> 3, plus 4 inhibiting 3.
    fn chain() -> Connectome {
        let n = 5;
        Connectome {
            neurons: Neurons {
                root_id: (0..n as i64).collect(),
                cell_type: vec![0, 1, 1, 1, 2],
                super_class: vec![0; n],
                side: vec![Side::Unknown; n],
                nt: vec![Nt::Ach, Nt::Ach, Nt::Ach, Nt::Ach, Nt::Gaba],
            },
            cell_types: vec!["in".into(), "relay".into(), "inh".into()],
            super_classes: vec!["x".into()],
            csr: Csr::from_triples(n, vec![(1, 0, 10.0), (2, 1, 10.0), (3, 2, 10.0), (3, 4, -10.0)]),
            provenance: String::new(),
        }
    }

    #[test]
    fn normalisation_makes_rows_sum_to_scale() {
        let w = prepare_weights(&chain().csr, &BrainConfig { weight_scale: 2.0, ..Default::default() });
        let (_, row3) = w.row(3);
        assert_eq!(row3, &[1.0, -1.0]);
        assert_eq!(w.row(1).1, &[2.0]);
    }

    #[test]
    fn quiet_without_input() {
        let c = chain();
        let mut brain = Brain::new(&c, BrainConfig::default(), 2);
        let p = Params::uniform(3, 2, &brain.cfg);
        brain.tick(&p);
        assert!(brain.rates().iter().all(|&r| r == 0.0));
    }

    #[test]
    fn decaying_rates_reach_exact_zero() {
        let c = chain();
        let mut brain = Brain::new(&c, BrainConfig { tau: 2.0, ..Default::default() }, 1);
        let p = Params::uniform(3, 1, &brain.cfg);
        brain.ext[0] = 1.0;
        brain.step(&p);
        brain.ext[0] = 0.0;
        for _ in 0..200 {
            brain.step(&p);
        }
        // Halving each step, 0.5 would be a denormal after about 126 steps without the floor.
        assert!(brain.rates().iter().all(|&r| r == 0.0 || r.is_normal()));
        assert_eq!(brain.rate(0, 0), 0.0);
    }

    #[test]
    fn input_travels_down_the_chain_and_inhibition_works() {
        let c = chain();
        let mut brain = Brain::new(&c, BrainConfig { tau: 1.0, ..Default::default() }, 1);
        let p = Params::uniform(3, 1, &brain.cfg);
        brain.ext[0] = 0.5;
        brain.step(&p);
        assert_eq!(brain.rate(0, 0), 0.5);
        assert_eq!(brain.rate(1, 0), 0.0); // one step per synapse
        for _ in 0..3 {
            brain.step(&p);
        }
        assert_eq!(brain.rate(3, 0), 0.25); // half its input weight from 2, which carries 0.5
        brain.ext[4] = 1.0;
        for _ in 0..3 {
            brain.step(&p);
        }
        assert_eq!(brain.rate(3, 0), 0.0);
    }

    #[test]
    fn batch_members_are_independent() {
        let c = chain();
        let cfg = BrainConfig::default();
        let mut one = Brain::new(&c, cfg.clone(), 1);
        let mut many = Brain::new(&c, cfg.clone(), 20);
        let p1 = Params::uniform(3, 1, &cfg);
        let mut pm = Params::uniform(3, 20, &cfg);
        for b in 0..20 {
            let i = pm.idx(0, b);
            pm.gain[i] = if b == 17 { 1.0 } else { 0.1 * b as f32 };
        }
        one.ext[0] = 0.8;
        many.ext[..20].fill(0.8);
        for _ in 0..30 {
            one.step(&p1);
            many.step(&pm);
        }
        // Member 17 has the same params as the single brain (crosses a 16-lane chunk).
        for i in 0..5 {
            assert_eq!(many.rate(i, 17), one.rate(i, 0));
        }
        assert_eq!(many.rate(1, 0), 0.0); // zero gain on the input neuron blocks the chain
        assert!(many.rate(1, 5) < many.rate(1, 9));
    }

    /// Kenyon cell 0 and dopamine neuron 2 both drive MBON 1; neuron 3 is unrelated.
    fn mushroom_body() -> Connectome {
        let n = 4;
        Connectome {
            neurons: Neurons {
                root_id: (0..n as i64).collect(),
                cell_type: vec![0, 1, 2, 3],
                super_class: vec![0; n],
                side: vec![Side::Unknown; n],
                nt: vec![Nt::Ach, Nt::Ach, Nt::Da, Nt::Ach],
            },
            cell_types: vec!["KCg".into(), "MBON01".into(), "PAM01".into(), "other".into()],
            super_classes: vec!["x".into()],
            csr: Csr::from_triples(n, vec![(1, 0, 10.0), (1, 2, 2.0), (3, 0, 5.0)]),
            provenance: String::new(),
        }
    }

    fn mb_brain(lr: f32, batch: usize) -> Brain {
        let c = mushroom_body();
        let mut b = Brain::new(&c, BrainConfig { tau: 1.0, ..Default::default() }, batch);
        b.enable_plasticity(
            &c.cell_types,
            PlasticityConfig { lr, recover: 0.0, baseline_ticks: 0.0, ..Default::default() },
        );
        b
    }

    #[test]
    fn plasticity_finds_the_mushroom_body() {
        let b = mb_brain(0.1, 1);
        let p = b.plastic.as_ref().unwrap();
        assert_eq!((p.n_kcs(), p.n_mbons(), p.n_edges()), (1, 1, 1));
        assert_eq!(p.reward_neurons, vec![2]);
    }

    #[test]
    fn dopamine_with_kenyon_activity_depresses_only_that_brain() {
        let mut b = mb_brain(0.5, 2);
        let p = Params::uniform(4, 2, &b.cfg);
        // Both brains see the Kenyon cell active; only brain 0 gets dopamine.
        for _ in 0..40 {
            b.ext[0] = 1.0; // neuron 0, brain 0
            b.ext[1] = 1.0; // neuron 0, brain 1
            let pl = b.plastic.as_ref().unwrap();
            let mut ext = std::mem::take(&mut b.ext);
            pl.drive(&mut ext, 0, 10.0, false);
            pl.drive(&mut ext, 1, 0.0, false);
            b.ext = ext;
            b.tick(&p);
            b.learn();
        }
        let s0 = b.plastic.as_ref().unwrap().stats(b.rates(), 0);
        let s1 = b.plastic.as_ref().unwrap().stats(b.rates(), 1);
        assert!(s0.depression < -0.5, "brain 0 depressed: {s0:?}");
        assert_eq!(s1.depression, 0.0, "brain 1 untouched: {s1:?}");
        assert!(s0.depression >= -1.0);
        // Same Kenyon input, weaker synapse: brain 0's MBON gets less from the Kenyon cell.
        b.ext.fill(0.0);
        b.ext[0] = 1.0;
        b.ext[1] = 1.0;
        b.tick(&p);
        assert!(b.rate(1, 0) < b.rate(1, 1));
        // Unrelated neuron 3 is not plastic.
        assert_eq!(b.rate(3, 0), b.rate(3, 1));
    }

    #[test]
    fn steady_dopamine_teaches_less_than_raw_dopamine() {
        let c = mushroom_body();
        let run = |baseline_ticks: f32| {
            let mut b = Brain::new(&c, BrainConfig { tau: 1.0, ..Default::default() }, 1);
            b.enable_plasticity(
                &c.cell_types,
                PlasticityConfig { lr: 0.05, recover: 0.0, baseline_ticks, ..Default::default() },
            );
            let p = Params::uniform(4, 1, &b.cfg);
            for _ in 0..200 {
                b.ext[0] = 1.0;
                b.ext[2] = 0.5; // the dopamine neuron, steady
                b.tick(&p);
                b.learn();
            }
            b.plastic.as_ref().unwrap().stats(b.rates(), 0).depression
        };
        let (raw, phasic) = (run(0.0), run(50.0));
        assert!(raw < -0.5, "raw {raw}");
        assert!(phasic > raw / 4.0, "phasic {phasic} vs raw {raw}");
    }

    #[test]
    fn frozen_matches_no_plasticity_and_learning_survives_reset() {
        let c = mushroom_body();
        let mut plain = Brain::new(&c, BrainConfig { tau: 1.0, ..Default::default() }, 1);
        let mut frozen = mb_brain(0.0, 1);
        let p = Params::uniform(4, 1, &plain.cfg);
        for _ in 0..20 {
            plain.ext[0] = 1.0;
            plain.ext[2] = 1.0;
            frozen.ext[0] = 1.0;
            frozen.ext[2] = 1.0;
            plain.tick(&p);
            frozen.tick(&p);
            frozen.learn();
        }
        assert_eq!(plain.rates(), frozen.rates());

        let mut learner = mb_brain(0.5, 1);
        for _ in 0..20 {
            learner.ext[0] = 1.0;
            learner.ext[2] = 1.0;
            learner.tick(&p);
            learner.learn();
        }
        let before = learner.plastic.as_ref().unwrap().stats(learner.rates(), 0).depression;
        assert!(before < 0.0);
        learner.reset();
        let after = learner.plastic.as_ref().unwrap().stats(learner.rates(), 0);
        assert_eq!(after.depression, before);
        assert_eq!(after.kc_trace, 0.0);
    }

    #[test]
    fn lesion_silences() {
        let c = chain();
        let mut brain = Brain::new(&c, BrainConfig::default(), 1);
        let p = Params::uniform(3, 1, &brain.cfg);
        brain.lesion(&[1]);
        brain.ext[0] = 1.0;
        for _ in 0..50 {
            brain.step(&p);
        }
        assert!(brain.rate(0, 0) > 0.9);
        assert_eq!(brain.rate(1, 0), 0.0);
        assert_eq!(brain.rate(3, 0), 0.0);
        let s = brain.stats(0);
        assert_eq!(s.active, 0.2);
    }
}
