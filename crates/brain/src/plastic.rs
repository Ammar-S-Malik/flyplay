//! Stage B: dopamine-gated plasticity of Kenyon cell → MBON synapses, per brain in a batch.
//!
//! The batch shares one weight matrix, so learning is a per-brain change `dw` kept only for
//! the plastic connections (Kenyon cell → MBON, positive weight). Each MBON's dopamine level
//! is read from the connectome: the summed activity of the reward (PAM) and punishment (PPL1)
//! dopamine neurons that connect to it, weighted by those connections. The rule, per brain:
//!
//! ```text
//! trace_k += (r_k − trace_k) / trace_ticks                   (once per tick)
//! base_m  += (DA_m − base_m) / baseline_ticks                 (the dopamine level it is used to)
//! dw_km   += −lr · max(DA_m − base_m, 0) · trace_k · w_km − recover · dw_km
//! dw_km    = clamp(dw_km, −w_km, 0)                          (weaken to zero, never flip)
//! ```
//!
//! Written from the published biology (dopamine paired with Kenyon cell activity depresses
//! the Kenyon cell → MBON synapse) and the three-factor idea credited to SuperFly64.

use flyplay_connectome::Csr;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlasticityConfig {
    /// Learning rate. 0 freezes the synapses (the frozen condition keeps everything else).
    pub lr: f32,
    /// Time constant of the Kenyon cell eligibility trace, in ticks.
    pub trace_ticks: f32,
    /// Share of the change undone per tick, so synapses recover when not depressed.
    pub recover: f32,
    /// Learning follows dopamine above its running average over this many ticks (phasic, not
    /// tonic). 0 uses the raw level.
    pub baseline_ticks: f32,
    /// If set, the threshold of every Kenyon cell type, so that only a few fire at once as in the
    /// fly (where feedback inhibition from APL keeps them sparse). An engineered setting.
    pub kc_threshold: Option<f32>,
    /// Cell-type name prefixes.
    pub kc_prefix: String,
    pub mbon_prefix: String,
    pub reward_prefix: String,
    pub punish_prefix: String,
    /// Input current to every reward dopamine neuron per metre of new progress in a decision...
    pub reward_current: f32,
    /// ...capped at this.
    pub reward_max: f32,
    /// Input current to every punishment dopamine neuron while punished (off road).
    pub punish_current: f32,
}

impl Default for PlasticityConfig {
    fn default() -> Self {
        PlasticityConfig {
            lr: 0.05,
            trace_ticks: 5.0,
            recover: 0.001,
            baseline_ticks: 50.0,
            kc_threshold: None,
            kc_prefix: "KC".into(),
            mbon_prefix: "MBON".into(),
            reward_prefix: "PAM".into(),
            punish_prefix: "PPL1".into(),
            reward_current: 0.2,
            reward_max: 0.5,
            punish_current: 0.5,
        }
    }
}

/// Plastic state for a batch. Rows are postsynaptic neurons, as in the weight matrix.
pub struct Plastic {
    pub cfg: PlasticityConfig,
    batch: usize,
    /// Per neuron, the range of its plastic input edges: `row_start[i]..row_start[i + 1]`.
    row_start: Vec<u32>,
    /// Per plastic edge: presynaptic Kenyon cell, its trace slot, and the original weight.
    edge_col: Vec<u32>,
    edge_slot: Vec<u32>,
    edge_w: Vec<f32>,
    /// MBONs with plastic inputs, and per MBON the dopamine neurons that drive it (with |w|).
    mbons: Vec<u32>,
    dan_start: Vec<u32>,
    dan_col: Vec<u32>,
    dan_w: Vec<f32>,
    /// Kenyon cells, one trace slot each.
    kcs: Vec<u32>,
    /// `[edge * batch + b]`.
    dw: Vec<f32>,
    /// `[slot * batch + b]`.
    trace: Vec<f32>,
    /// Running dopamine level per MBON, `[mbon * batch + b]`; NaN until first seen.
    base: Vec<f32>,
    pub reward_neurons: Vec<u32>,
    pub punish_neurons: Vec<u32>,
}

/// Summary of one brain's plastic state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlasticStats {
    /// Mean Kenyon cell trace.
    pub kc_trace: f32,
    /// Mean dopamine level over MBONs.
    pub dopamine: f32,
    /// Mean of `dw / w` over plastic edges: 0 untouched, −1 all silenced.
    pub depression: f32,
    /// Share of Kenyon cells above 10% of the maximum rate right now.
    pub kc_active: f32,
}

impl Plastic {
    /// `w` must be the prepared (normalised) weights the brain uses.
    pub fn new(w: &Csr, cell_type: &[u32], type_names: &[String], cfg: PlasticityConfig, batch: usize) -> Plastic {
        let n = w.n_rows();
        let is = |i: usize, prefix: &str| type_names[cell_type[i] as usize].starts_with(prefix);
        let kcs: Vec<u32> = (0..n as u32).filter(|&i| is(i as usize, &cfg.kc_prefix)).collect();
        let mut slot = vec![u32::MAX; n];
        for (s, &k) in kcs.iter().enumerate() {
            slot[k as usize] = s as u32;
        }
        let dan = |j: usize| is(j, &cfg.reward_prefix) || is(j, &cfg.punish_prefix);
        let (mut row_start, mut edge_col, mut edge_slot, mut edge_w) = (vec![0u32], vec![], vec![], vec![]);
        let (mut mbons, mut dan_start, mut dan_col, mut dan_w) = (vec![], vec![0u32], vec![], vec![]);
        for i in 0..n {
            if is(i, &cfg.mbon_prefix) {
                let (cols, ws) = w.row(i);
                let before = edge_col.len();
                for (&c, &wv) in cols.iter().zip(ws) {
                    if slot[c as usize] != u32::MAX && wv > 0.0 {
                        edge_col.push(c);
                        edge_slot.push(slot[c as usize]);
                        edge_w.push(wv);
                    } else if dan(c as usize) {
                        dan_col.push(c);
                        dan_w.push(wv.abs());
                    }
                }
                if edge_col.len() > before {
                    mbons.push(i as u32);
                    dan_start.push(dan_col.len() as u32);
                } else {
                    dan_col.truncate(*dan_start.last().unwrap() as usize);
                    dan_w.truncate(dan_col.len());
                }
            }
            row_start.push(edge_col.len() as u32);
        }
        let reward_neurons = (0..n as u32).filter(|&i| is(i as usize, &cfg.reward_prefix)).collect();
        let punish_neurons = (0..n as u32).filter(|&i| is(i as usize, &cfg.punish_prefix)).collect();
        let (n_edges, n_kc, n_mbon) = (edge_col.len(), kcs.len(), mbons.len());
        Plastic {
            cfg,
            batch,
            row_start,
            edge_col,
            edge_slot,
            edge_w,
            mbons,
            dan_start,
            dan_col,
            dan_w,
            kcs,
            dw: vec![0.0; n_edges * batch],
            trace: vec![0.0; n_kc * batch],
            base: vec![f32::NAN; n_mbon * batch],
            reward_neurons,
            punish_neurons,
        }
    }

    pub fn n_edges(&self) -> usize {
        self.edge_col.len()
    }

    pub fn n_mbons(&self) -> usize {
        self.mbons.len()
    }

    pub fn n_kcs(&self) -> usize {
        self.kcs.len()
    }

    /// Extra input to neuron `i` from its learned changes, added to `acc` for lanes `b0..b0+lanes`.
    #[inline]
    pub(crate) fn add_row(&self, i: usize, x: &[f32], b0: usize, lanes: usize, acc: &mut [f32]) {
        let bs = self.batch;
        let (a, z) = (self.row_start[i] as usize, self.row_start[i + 1] as usize);
        for e in a..z {
            let c = self.edge_col[e] as usize;
            let d = &self.dw[e * bs + b0..e * bs + b0 + lanes];
            let xs = &x[c * bs + b0..c * bs + b0 + lanes];
            for l in 0..lanes {
                acc[l] += d[l] * xs[l];
            }
        }
    }

    /// One learning update, from the rates after a tick.
    pub fn learn(&mut self, r: &[f32]) {
        let bs = self.batch;
        let k = 1.0 / self.cfg.trace_ticks.max(1.0);
        for (s, &n) in self.kcs.iter().enumerate() {
            for b in 0..bs {
                let t = &mut self.trace[s * bs + b];
                *t += (r[n as usize * bs + b] - *t) * k;
            }
        }
        let (lr, rec) = (self.cfg.lr, self.cfg.recover);
        let kb = if self.cfg.baseline_ticks > 0.0 { 1.0 / self.cfg.baseline_ticks.max(1.0) } else { 0.0 };
        let mut da = vec![0.0f32; bs];
        for (mi, &m) in self.mbons.iter().enumerate() {
            da.fill(0.0);
            for d in self.dan_start[mi] as usize..self.dan_start[mi + 1] as usize {
                let c = self.dan_col[d] as usize;
                for b in 0..bs {
                    da[b] += self.dan_w[d] * r[c * bs + b];
                }
            }
            // Phasic dopamine: above the level this MBON is used to.
            for b in 0..bs {
                let base = &mut self.base[mi * bs + b];
                if base.is_nan() {
                    *base = da[b];
                }
                let level = da[b];
                da[b] = if kb > 0.0 { (level - *base).max(0.0) } else { level };
                *base += (level - *base) * kb;
            }
            if lr == 0.0 {
                continue;
            }
            for e in self.row_start[m as usize] as usize..self.row_start[m as usize + 1] as usize {
                let (w, s) = (self.edge_w[e], self.edge_slot[e] as usize);
                for b in 0..bs {
                    let v = &mut self.dw[e * bs + b];
                    *v = (*v - lr * da[b] * self.trace[s * bs + b] * w - rec * *v).clamp(-w, 0.0);
                }
            }
        }
    }

    /// Set the dopamine neurons' input current for brain `b` from its last decision.
    pub fn drive(&self, ext: &mut [f32], b: usize, metres: f32, punished: bool) {
        let bs = self.batch;
        let reward = (self.cfg.reward_current * metres.max(0.0)).min(self.cfg.reward_max);
        for &n in &self.reward_neurons {
            ext[n as usize * bs + b] = reward;
        }
        let punish = if punished { self.cfg.punish_current } else { 0.0 };
        for &n in &self.punish_neurons {
            ext[n as usize * bs + b] = punish;
        }
    }

    /// Forget the recent Kenyon cell activity (between episodes); learned changes stay.
    pub fn reset_traces(&mut self) {
        self.trace.fill(0.0);
    }

    /// Forget everything learned (between sessions).
    pub fn reset_learning(&mut self) {
        self.dw.fill(0.0);
        self.trace.fill(0.0);
        self.base.fill(f32::NAN);
    }

    /// Kenyon cells, for setting their threshold.
    pub fn kc_neurons(&self) -> &[u32] {
        &self.kcs
    }

    pub fn stats(&self, r: &[f32], b: usize) -> PlasticStats {
        let bs = self.batch;
        let n_kc = self.kcs.len().max(1) as f32;
        let kc_trace = (0..self.kcs.len()).map(|s| self.trace[s * bs + b]).sum::<f32>() / n_kc;
        let mut da_sum = 0.0;
        for mi in 0..self.mbons.len() {
            for d in self.dan_start[mi] as usize..self.dan_start[mi + 1] as usize {
                da_sum += self.dan_w[d] * r[self.dan_col[d] as usize * bs + b];
            }
        }
        let n_e = self.edge_w.len().max(1) as f32;
        let depression = self.edge_w.iter().enumerate().map(|(e, &w)| self.dw[e * bs + b] / w).sum::<f32>() / n_e;
        let kc_active = self.kcs.iter().filter(|&&k| r[k as usize * bs + b] > 0.1).count() as f32 / n_kc;
        PlasticStats { kc_trace, dopamine: da_sum / self.mbons.len().max(1) as f32, depression, kc_active }
    }
}
