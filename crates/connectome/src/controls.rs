//! Control graphs: same neurons, same annotations, rewired edges.
//!
//! Both controls keep every edge's presynaptic neuron and weight, and deal
//! the postsynaptic ends back out at random. That keeps every neuron's
//! in-degree, out-degree and outgoing sign (so the excitatory/inhibitory
//! ratio too):
//!
//! - [`degree_matched_random`] deals across the whole graph.
//! - [`cell_type_shuffle`] deals only within each (pre type, post type)
//!   block, so the coarse type-to-type wiring stays and the fine
//!   neuron-to-neuron wiring is scrambled.
//!
//! Dealing can create self-loops and repeated pairs, which the real graph
//! never has. A repair pass swaps those targets with other edges in the same
//! block until none are left (or reports how many remain).

use std::collections::HashMap;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{Connectome, Csr};

pub fn degree_matched_random(c: &Connectome, seed: u64) -> Connectome {
    rewire(c, seed, "degree_matched_random", |_, _| 0)
}

pub fn cell_type_shuffle(c: &Connectome, seed: u64) -> Connectome {
    let t = &c.neurons.cell_type;
    let n_types = c.n_cell_types() as u64;
    rewire(c, seed, "cell_type_shuffle", |pre, post| t[pre as usize] as u64 * n_types + t[post as usize] as u64)
}

fn rewire(c: &Connectome, seed: u64, kind: &str, block_of: impl Fn(u32, u32) -> u64) -> Connectome {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edges = c.csr.triples(); // (post, pre, w)

    // Group edge indices by block, then deal posts within each block.
    let mut blocks: HashMap<u64, Vec<usize>> = HashMap::new();
    for (e, &(post, pre, _)) in edges.iter().enumerate() {
        blocks.entry(block_of(pre, post)).or_default().push(e);
    }
    let mut blocks: Vec<Vec<usize>> = blocks.into_values().collect();
    blocks.sort_unstable_by_key(|b| b[0]); // HashMap order is random; keep runs reproducible.
    for b in &blocks {
        let mut posts: Vec<u32> = b.iter().map(|&e| edges[e].0).collect();
        posts.shuffle(&mut rng);
        for (&e, p) in b.iter().zip(posts) {
            edges[e].0 = p;
        }
    }

    let unresolved = repair(&mut edges, &blocks, &mut rng);
    let n = c.n_neurons();
    let mut out = c.clone();
    out.csr = Csr::from_triples(n, edges);
    out.provenance = format!("{} | control={kind} seed={seed} unresolved_collisions={unresolved}", c.provenance);
    out
}

fn key(pre: u32, post: u32) -> u64 {
    ((pre as u64) << 32) | post as u64
}

/// Swap targets until no self-loops or repeated pairs remain. Returns how many
/// bad edges could not be fixed (they get merged when the CSR is built).
fn repair(edges: &mut [(u32, u32, f32)], blocks: &[Vec<usize>], rng: &mut ChaCha8Rng) -> usize {
    let mut count: HashMap<u64, u32> = HashMap::with_capacity(edges.len());
    for &(post, pre, _) in edges.iter() {
        *count.entry(key(pre, post)).or_default() += 1;
    }
    let is_bad = |count: &HashMap<u64, u32>, (post, pre): (u32, u32)| post == pre || count[&key(pre, post)] > 1;

    let mut unresolved = 0;
    for b in blocks {
        if b.len() < 2 {
            unresolved += b.iter().filter(|&&e| edges[e].0 == edges[e].1).count();
            continue;
        }
        for &e in b {
            let mut tries = 0;
            while is_bad(&count, (edges[e].0, edges[e].1)) {
                tries += 1;
                if tries > 200 {
                    unresolved += 1;
                    break;
                }
                let f = b[rng.random_range(0..b.len())];
                if f == e {
                    continue;
                }
                let (pe, ae, _) = edges[e];
                let (pf, af, _) = edges[f];
                // After the swap: ae -> pf and af -> pe.
                if pf == ae || pe == af || pe == pf {
                    continue;
                }
                if count.get(&key(ae, pf)).is_some_and(|&k| k > 0) || count.get(&key(af, pe)).is_some_and(|&k| k > 0) {
                    continue;
                }
                *count.get_mut(&key(ae, pe)).unwrap() -= 1;
                *count.get_mut(&key(af, pf)).unwrap() -= 1;
                *count.entry(key(ae, pf)).or_default() += 1;
                *count.entry(key(af, pe)).or_default() += 1;
                edges[e].0 = pf;
                edges[f].0 = pe;
            }
        }
    }
    unresolved
}

/// In- and out-degree of every neuron, for checks and reports.
pub fn degrees(csr: &Csr) -> (Vec<u32>, Vec<u32>) {
    let n = csr.n_rows();
    let in_deg = (0..n).map(|i| (csr.row_ptr[i + 1] - csr.row_ptr[i]) as u32).collect();
    let mut out_deg = vec![0u32; n];
    for &c in &csr.col {
        out_deg[c as usize] += 1;
    }
    (in_deg, out_deg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Neurons, Nt, Side};

    fn toy(n: usize, seed: u64) -> Connectome {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut t = Vec::new();
        for post in 0..n as u32 {
            for _ in 0..6 {
                let pre = rng.random_range(0..n as u32);
                if pre != post {
                    t.push((post, pre, if pre % 3 == 0 { -5.0 } else { 5.0 }));
                }
            }
        }
        Connectome {
            neurons: Neurons {
                root_id: (0..n as i64).collect(),
                cell_type: (0..n as u32).map(|i| i % 4).collect(),
                super_class: vec![0; n],
                side: vec![Side::Unknown; n],
                nt: vec![Nt::Ach; n],
            },
            cell_types: (0..4).map(|i| format!("T{i}")).collect(),
            super_classes: vec!["x".into()],
            csr: Csr::from_triples(n, t),
            provenance: "toy".into(),
        }
    }

    fn type_blocks(c: &Connectome) -> HashMap<(u32, u32), usize> {
        let t = &c.neurons.cell_type;
        let mut m = HashMap::new();
        for (post, pre, _) in c.csr.triples() {
            *m.entry((t[pre as usize], t[post as usize])).or_default() += 1;
        }
        m
    }

    #[test]
    fn random_keeps_degrees_and_signs() {
        let c = toy(400, 1);
        let r = degree_matched_random(&c, 7);
        assert!(r.provenance.contains("unresolved_collisions=0"), "{}", r.provenance);
        assert_eq!(degrees(&r.csr), degrees(&c.csr));
        let neg = |c: &Connectome| c.csr.w.iter().filter(|&&w| w < 0.0).count();
        assert_eq!(neg(&r), neg(&c));
        assert_ne!(r.csr, c.csr);
        assert!(r.csr.triples().iter().all(|&(post, pre, _)| post != pre));
        // Same seed, same graph.
        assert_eq!(degree_matched_random(&c, 7).csr, r.csr);
    }

    #[test]
    fn type_shuffle_keeps_type_blocks() {
        let c = toy(400, 2);
        let s = cell_type_shuffle(&c, 3);
        assert!(s.provenance.contains("unresolved_collisions=0"), "{}", s.provenance);
        assert_eq!(degrees(&s.csr), degrees(&c.csr));
        assert_eq!(type_blocks(&s), type_blocks(&c));
        assert_ne!(s.csr, c.csr);
    }
}
