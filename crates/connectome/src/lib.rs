//! The connectome as a signed, weighted sparse graph.
//!
//! Rows of the CSR matrix are **postsynaptic** neurons, so one sparse
//! matrix-vector product `W · r` gives every neuron's synaptic input.
//! Weights are signed synapse counts: positive for excitatory presynaptic
//! neurons, negative for inhibitory ones.
//!
//! The same [`Connectome`] type holds the real FlyWire graph, the control
//! graphs built from it and small synthetic graphs for tests, so every
//! condition runs through the same code.

pub mod controls;
pub mod flywire;
mod io;
pub mod synth;

use std::collections::HashMap;

pub use io::{load, save};

/// Which hemisphere a neuron's soma sits in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Side {
    Unknown = 0,
    Left = 1,
    Right = 2,
    Center = 3,
}

impl Side {
    pub fn from_u8(v: u8) -> Side {
        match v {
            1 => Side::Left,
            2 => Side::Right,
            3 => Side::Center,
            _ => Side::Unknown,
        }
    }

    pub fn parse(s: &str) -> Side {
        match s.trim().to_ascii_lowercase().as_str() {
            "left" | "l" => Side::Left,
            "right" | "r" => Side::Right,
            "center" | "centre" | "c" => Side::Center,
            _ => Side::Unknown,
        }
    }
}

/// Predicted neurotransmitter of a neuron, which fixes the sign of its outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Nt {
    Unknown = 0,
    Ach = 1,
    Gaba = 2,
    Glut = 3,
    Da = 4,
    Ser = 5,
    Oct = 6,
}

impl Nt {
    pub fn from_u8(v: u8) -> Nt {
        match v {
            1 => Nt::Ach,
            2 => Nt::Gaba,
            3 => Nt::Glut,
            4 => Nt::Da,
            5 => Nt::Ser,
            6 => Nt::Oct,
            _ => Nt::Unknown,
        }
    }

    pub fn parse(s: &str) -> Nt {
        match s.trim().to_ascii_uppercase().as_str() {
            "ACH" | "ACETYLCHOLINE" => Nt::Ach,
            "GABA" => Nt::Gaba,
            "GLUT" | "GLU" | "GLUTAMATE" => Nt::Glut,
            "DA" | "DOPAMINE" => Nt::Da,
            "SER" | "5HT" | "SEROTONIN" => Nt::Ser,
            "OCT" | "OA" | "OCTOPAMINE" => Nt::Oct,
            _ => Nt::Unknown,
        }
    }

    /// Sign of this neuron's synapses. Acetylcholine excites; GABA and
    /// glutamate inhibit (the design treats fly glutamate as inhibitory).
    /// Monoamines and unknowns get `modulatory`, which the importer records.
    pub fn sign(self, modulatory: f32) -> f32 {
        match self {
            Nt::Ach => 1.0,
            Nt::Gaba | Nt::Glut => -1.0,
            Nt::Da | Nt::Ser | Nt::Oct | Nt::Unknown => modulatory,
        }
    }
}

/// Compressed sparse rows: row `i` lists the presynaptic partners of neuron `i`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Csr {
    pub row_ptr: Vec<u64>,
    pub col: Vec<u32>,
    pub w: Vec<f32>,
}

impl Csr {
    pub fn n_rows(&self) -> usize {
        self.row_ptr.len().saturating_sub(1)
    }

    pub fn nnz(&self) -> usize {
        self.col.len()
    }

    pub fn row(&self, i: usize) -> (&[u32], &[f32]) {
        let a = self.row_ptr[i] as usize;
        let b = self.row_ptr[i + 1] as usize;
        (&self.col[a..b], &self.w[a..b])
    }

    /// Build from `(post, pre, weight)` triples. Duplicate pairs are summed,
    /// so callers can pass one triple per neuropil and get one edge per pair.
    pub fn from_triples(n: usize, mut t: Vec<(u32, u32, f32)>) -> Csr {
        t.sort_unstable_by_key(|&(post, pre, _)| ((post as u64) << 32) | pre as u64);
        let mut row_ptr = vec![0u64; n + 1];
        let mut col = Vec::with_capacity(t.len());
        let mut w: Vec<f32> = Vec::with_capacity(t.len());
        let mut last: Option<(u32, u32)> = None;
        for (post, pre, wt) in t {
            if last == Some((post, pre)) {
                *w.last_mut().unwrap() += wt;
                continue;
            }
            last = Some((post, pre));
            row_ptr[post as usize + 1] += 1;
            col.push(pre);
            w.push(wt);
        }
        for i in 0..n {
            row_ptr[i + 1] += row_ptr[i];
        }
        Csr { row_ptr, col, w }
    }

    /// All edges as `(post, pre, weight)`.
    pub fn triples(&self) -> Vec<(u32, u32, f32)> {
        let mut out = Vec::with_capacity(self.nnz());
        for i in 0..self.n_rows() {
            let (c, w) = self.row(i);
            out.extend(c.iter().zip(w).map(|(&p, &x)| (i as u32, p, x)));
        }
        out
    }
}

/// Per-neuron annotations, all indexed by the neuron's row in the graph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Neurons {
    pub root_id: Vec<i64>,
    /// Index into [`Connectome::cell_types`].
    pub cell_type: Vec<u32>,
    /// Index into [`Connectome::super_classes`].
    pub super_class: Vec<u16>,
    pub side: Vec<Side>,
    pub nt: Vec<Nt>,
}

impl Neurons {
    pub fn len(&self) -> usize {
        self.root_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.root_id.is_empty()
    }
}

/// A whole graph plus where it came from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Connectome {
    pub neurons: Neurons,
    pub cell_types: Vec<String>,
    pub super_classes: Vec<String>,
    pub csr: Csr,
    /// Free-form provenance, e.g. `source=flywire min_syn=5 modulatory_sign=1`.
    pub provenance: String,
}

impl Connectome {
    pub fn n_neurons(&self) -> usize {
        self.neurons.len()
    }

    pub fn n_cell_types(&self) -> usize {
        self.cell_types.len()
    }

    pub fn cell_type_index(&self) -> HashMap<&str, u32> {
        self.cell_types.iter().enumerate().map(|(i, s)| (s.as_str(), i as u32)).collect()
    }

    /// Neurons whose cell type is in `types` and whose side is `side`
    /// (`None` matches any side), sorted by root id so the order is stable.
    pub fn select(&self, types: &[String], side: Option<Side>) -> Vec<u32> {
        let idx = self.cell_type_index();
        let wanted: Vec<u32> = types.iter().filter_map(|t| idx.get(t.as_str()).copied()).collect();
        let mut out: Vec<u32> = (0..self.n_neurons() as u32)
            .filter(|&i| {
                let i = i as usize;
                wanted.contains(&self.neurons.cell_type[i]) && side.is_none_or(|s| self.neurons.side[i] == s)
            })
            .collect();
        out.sort_by_key(|&i| self.neurons.root_id[i as usize]);
        out
    }

    /// Checks that every index and length agrees. Run after loading or building.
    pub fn validate(&self) -> anyhow::Result<()> {
        let n = self.n_neurons();
        let nb = &self.neurons;
        anyhow::ensure!(
            nb.cell_type.len() == n && nb.super_class.len() == n && nb.side.len() == n && nb.nt.len() == n,
            "neuron annotation lengths disagree"
        );
        anyhow::ensure!(
            self.csr.row_ptr.len() == n + 1,
            "row_ptr has {} entries for {n} neurons",
            self.csr.row_ptr.len()
        );
        anyhow::ensure!(self.csr.col.len() == self.csr.w.len(), "col and w lengths differ");
        anyhow::ensure!(*self.csr.row_ptr.last().unwrap() as usize == self.csr.nnz(), "row_ptr end != nnz");
        anyhow::ensure!(self.csr.row_ptr.windows(2).all(|w| w[0] <= w[1]), "row_ptr not monotone");
        anyhow::ensure!(self.csr.col.iter().all(|&c| (c as usize) < n), "column index out of range");
        anyhow::ensure!(nb.cell_type.iter().all(|&t| (t as usize) < self.cell_types.len()), "cell type out of range");
        anyhow::ensure!(
            nb.super_class.iter().all(|&t| (t as usize) < self.super_classes.len()),
            "super class out of range"
        );
        Ok(())
    }

    /// Edge-count and sign summary, used by `flyplay stats`.
    pub fn summary(&self) -> String {
        let pos = self.csr.w.iter().filter(|&&w| w > 0.0).count();
        let neg = self.csr.w.iter().filter(|&&w| w < 0.0).count();
        let syn: f64 = self.csr.w.iter().map(|w| w.abs() as f64).sum();
        format!(
            "neurons {}\ncell types {}\nedges {} ({} excitatory, {} inhibitory, {} zero)\nsynapses in kept edges {:.0}\nprovenance: {}",
            self.n_neurons(),
            self.n_cell_types(),
            self.csr.nnz(),
            pos,
            neg,
            self.csr.nnz() - pos - neg,
            syn,
            self.provenance
        )
    }
}

/// Interns strings into a dense index, used while building a connectome.
#[derive(Default)]
pub(crate) struct Interner {
    pub names: Vec<String>,
    map: HashMap<String, u32>,
}

impl Interner {
    pub fn get(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.map.get(s) {
            return i;
        }
        let i = self.names.len() as u32;
        self.names.push(s.to_string());
        self.map.insert(s.to_string(), i);
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csr_merges_duplicates_and_sorts() {
        let csr = Csr::from_triples(3, vec![(2, 0, 1.0), (0, 1, 2.0), (2, 0, 3.0), (2, 1, -1.0)]);
        assert_eq!(csr.row_ptr, vec![0, 1, 1, 3]);
        assert_eq!(csr.col, vec![1, 0, 1]);
        assert_eq!(csr.w, vec![2.0, 4.0, -1.0]);
        assert_eq!(Csr::from_triples(3, csr.triples()), csr);
    }
}
