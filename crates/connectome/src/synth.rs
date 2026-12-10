//! Small synthetic connectomes for tests and smoke runs before the real
//! data is downloaded. They use the same cell-type names the configs
//! expect (photoreceptors, Kenyon cells, MBONs, dopamine neurons,
//! steering descending neurons), so the whole pipeline can run end to end.
//!
//! Wiring is random, plus a weak lateralised feed-forward path from each
//! eye to the same-side steering neurons, so a test can check that signals
//! travel through the graph. **Nothing measured on a synthetic graph says
//! anything about the fly.**

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{Connectome, Csr, Interner, Neurons, Nt, Side};

#[derive(Clone, Debug)]
pub struct SynthOptions {
    pub neurons: usize,
    /// Average random inputs per neuron.
    pub fan_in: usize,
    pub seed: u64,
}

impl Default for SynthOptions {
    fn default() -> Self {
        SynthOptions { neurons: 20_000, fan_in: 20, seed: 0 }
    }
}

/// (cell type, super class, share of neurons, transmitter, bilateral)
const GROUPS: &[(&str, &str, f32, Nt, bool)] = &[
    ("R7", "optic", 0.04, Nt::Ach, true),
    ("R8", "optic", 0.04, Nt::Ach, true),
    ("Mi1", "optic", 0.10, Nt::Ach, true),
    ("Tm3", "optic", 0.08, Nt::Ach, true),
    ("Mi9", "optic", 0.06, Nt::Glut, true),
    ("LC", "visual_projection", 0.06, Nt::Ach, true),
    ("KC", "central", 0.12, Nt::Ach, true),
    ("MBON", "central", 0.01, Nt::Glut, true),
    ("PAM", "central", 0.01, Nt::Da, true),
    ("PPL1", "central", 0.005, Nt::Da, true),
    ("EPG", "central", 0.01, Nt::Ach, true),
    ("PFL3", "central", 0.01, Nt::Ach, true),
    ("DNa01", "descending", 0.0005, Nt::Ach, true),
    ("DNa02", "descending", 0.0005, Nt::Ach, true),
    ("local_inh", "central", 0.10, Nt::Gaba, false),
    ("other", "central", 0.0, Nt::Ach, false), // takes the remainder
];

pub fn synthetic(opts: &SynthOptions) -> Connectome {
    let mut rng = ChaCha8Rng::seed_from_u64(opts.seed);
    let n = opts.neurons.max(GROUPS.len() * 4);
    let mut types = Interner::default();
    let mut supers = Interner::default();
    let mut nb = Neurons::default();
    let mut group_of: Vec<usize> = Vec::with_capacity(n);

    for (g, &(name, sup, share, nt, bilateral)) in GROUPS.iter().enumerate() {
        let count = if name == "other" { n - nb.len() } else { ((share * n as f32) as usize).max(2) };
        let (t, s) = (types.get(name), supers.get(sup) as u16);
        for k in 0..count {
            nb.root_id.push(nb.len() as i64 + 1);
            nb.cell_type.push(t);
            nb.super_class.push(s);
            nb.nt.push(nt);
            nb.side.push(if bilateral { [Side::Left, Side::Right][k % 2] } else { Side::Center });
            group_of.push(g);
        }
    }

    let of = |name: &str, side: Side, group_of: &[usize], nb: &Neurons| -> Vec<u32> {
        let g = GROUPS.iter().position(|x| x.0 == name).unwrap();
        (0..nb.len() as u32).filter(|&i| group_of[i as usize] == g && nb.side[i as usize] == side).collect()
    };

    let mut t: Vec<(u32, u32, f32)> = Vec::with_capacity(n * opts.fan_in);
    for post in 0..n as u32 {
        for _ in 0..opts.fan_in {
            let pre = rng.random_range(0..n as u32);
            if pre != post {
                let syn = rng.random_range(5..40) as f32;
                t.push((post, pre, syn * nb.nt[pre as usize].sign(1.0)));
            }
        }
    }
    // Lateralised feed-forward path: eye -> Mi1 -> LC -> PFL3 -> DNa02, per side.
    let chain = ["R7", "Mi1", "LC", "PFL3", "DNa02"];
    for side in [Side::Left, Side::Right] {
        for pair in chain.windows(2) {
            let pres = of(pair[0], side, &group_of, &nb);
            let posts = of(pair[1], side, &group_of, &nb);
            for &post in &posts {
                for _ in 0..8 {
                    let pre = pres[rng.random_range(0..pres.len())];
                    t.push((post, pre, 30.0));
                }
            }
        }
    }

    let c = Connectome {
        neurons: nb,
        cell_types: types.names,
        super_classes: supers.names,
        csr: Csr::from_triples(n, t),
        provenance: format!("source=synthetic neurons={n} fan_in={} seed={}", opts.fan_in, opts.seed),
    };
    debug_assert!(c.validate().is_ok());
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_is_valid_and_reproducible() {
        let o = SynthOptions { neurons: 3000, fan_in: 10, seed: 4 };
        let c = synthetic(&o);
        c.validate().unwrap();
        assert_eq!(c.n_neurons(), 3000);
        assert_eq!(c.select(&["DNa02".into()], Some(Side::Left)).len(), 1);
        assert!(!c.select(&["R7".into(), "R8".into()], Some(Side::Right)).is_empty());
        assert_eq!(synthetic(&o), c);
    }
}
