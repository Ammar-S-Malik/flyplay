//! `diagnose`: where does the visual signal go on its way to the steering neurons?
//!
//! 1. Path length: synaptic hops from the photoreceptors to each neuron.
//! 2. Fixed images, held for many ticks, one per brain in a batch: blank,
//!    food ahead-left, food ahead-right, food straight ahead, and a real first
//!    game frame. Shows whether activity settles under constant input, and
//!    whether left and right images push the steering neurons apart.
//! 3. Signal by hop distance: mean rate of neurons at each distance.
//! 4. The steering neurons' inputs: which cell types drive them, and how hard.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::Result;
use flyplay_connectome::Connectome;
use flyplay_snake::{Game, View};

use crate::config::Config;
use crate::play::build_agent;

const NAMES: [&str; 5] = ["blank", "food left", "food right", "food ahead", "game frame"];

pub fn diagnose(cfg: &Config, graph: Option<&Path>, ticks: u32) -> Result<()> {
    let c = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?;
    let mut agent = build_agent(cfg, NAMES.len(), graph)?;
    let sources: Vec<u32> = agent.retina.taps.iter().map(|&(n, _)| n).collect();
    let hops = hop_distance(&c, &sources, false);
    let hops_exc = hop_distance(&c, &sources, true);
    let steering: Vec<u32> = agent.readout.neurons().collect();
    let n_left = agent.readout.left.len();

    println!("== 1. Path length from photoreceptors");
    for &s in &steering {
        println!(
            "  {:<8} {:<6} hops {:>3} (excitatory-only path: {})",
            c.cell_types[c.neurons.cell_type[s as usize] as usize],
            format!("{:?}", c.neurons.side[s as usize]),
            fmt_hops(hops[s as usize]),
            fmt_hops(hops_exc[s as usize])
        );
    }
    let max_hop = hops.iter().filter(|&&h| h != u32::MAX).max().copied().unwrap_or(0);
    let unreachable = hops.iter().filter(|&&h| h == u32::MAX).count();
    println!("  furthest reachable neuron: {max_hop} hops; unreachable: {unreachable}");

    // Fixed images, one per brain.
    let view = &agent.view;
    let images = [vec![view.empty; view.pixels()], patch(view, 2, -2), patch(view, 2, 2), patch(view, 3, 0), {
        let mut img = vec![0.0; view.pixels()];
        view.render(&Game::new(cfg.game.clone(), cfg.run.layouts[0], cfg.run.seed), &mut img);
        img
    }];
    let bs = agent.brain.batch();
    agent.brain.reset();
    for (b, img) in images.iter().enumerate() {
        agent.retina.apply(img, &mut agent.brain.ext, bs, b);
    }
    println!("\n== 2. Fixed images held for {ticks} ticks (steering: mean rate left / right)");
    print!("{:>5}", "tick");
    for name in NAMES {
        print!(" | {:^27}", name);
    }
    println!();
    let mut means: Vec<Vec<f32>> = vec![vec![]; bs];
    for t in 0..ticks {
        agent.brain.tick(&agent.params);
        let show = t < 5 || (t + 1) % 5 == 0;
        if show {
            print!("{t:>5}");
        }
        for (b, m) in means.iter_mut().enumerate() {
            let s = agent.brain.stats(b);
            m.push(s.mean);
            let l = mean_rate(&agent, &steering[..n_left], b);
            let r = mean_rate(&agent, &steering[n_left..], b);
            if show {
                print!(" | m {:.4} {:>3.0}% {:.5}/{:.5}", s.mean, 100.0 * s.active, l, r);
            }
        }
        if show {
            println!();
        }
    }
    println!("\n  drift in mean rate over the last 10 ticks (constant input):");
    for (b, m) in means.iter().enumerate() {
        let k = m.len();
        if k > 10 {
            let d = (m[k - 1] - m[k - 11]).abs() / m[k - 1].max(1e-6);
            let swing = m[k - 10..].iter().cloned().fold(f32::MIN, f32::max)
                - m[k - 10..].iter().cloned().fold(f32::MAX, f32::min);
            println!("    {:<11} {:>6.2}%  (range over last 10 ticks {:.5})", NAMES[b], 100.0 * d, swing);
        }
    }
    let diff = |b: usize| agent.readout.difference(&agent.brain, b);
    println!(
        "\n  steering L-R at the end: food left {:+.6}, food right {:+.6}, blank {:+.6}",
        diff(1),
        diff(2),
        diff(0)
    );
    println!(
        "  left-minus-right response (food left − food right): {:+.6}; turn threshold {}",
        diff(1) - diff(2),
        agent.readout.cfg.threshold
    );

    println!("\n== 3. Mean rate by hop distance (game frame, end of run)");
    let b = 4;
    println!("  {:>4} {:>8} {:>10} {:>8}", "hops", "neurons", "mean rate", "active");
    for h in 0..=max_hop {
        let ns: Vec<usize> = (0..c.n_neurons()).filter(|&i| hops[i] == h).collect();
        let rates: Vec<f32> = ns.iter().map(|&i| agent.brain.rate(i, b)).collect();
        let mean = rates.iter().sum::<f32>() / ns.len().max(1) as f32;
        let active = rates.iter().filter(|&&r| r > 0.01 * cfg.brain.r_max).count() as f32 / ns.len().max(1) as f32;
        println!("  {h:>4} {:>8} {mean:>10.5} {:>7.1}%", ns.len(), 100.0 * active);
    }

    println!("\n== 4. Steering neurons' inputs (game frame, end of run)");
    let w = agent.brain.weights().clone();
    for &s in &steering {
        let (cols, ws) = w.row(s as usize);
        let (mut exc, mut inh) = (0.0f32, 0.0f32);
        let mut contrib: Vec<(u32, f32, f32)> = cols
            .iter()
            .zip(ws)
            .map(|(&p, &wv)| {
                let r = agent.brain.rate(p as usize, b);
                let x = wv * r; // gain is 1 for every type in the untrained brain
                if x > 0.0 {
                    exc += x;
                } else {
                    inh += x;
                }
                (p, wv, r)
            })
            .collect();
        let active_inputs = contrib.iter().filter(|c| c.2 > 0.01 * cfg.brain.r_max).count();
        println!(
            "  {} {:?}: {} inputs ({} active), drive +{:.5} / {:.5}, rate {:.6}",
            c.cell_types[c.neurons.cell_type[s as usize] as usize],
            c.neurons.side[s as usize],
            cols.len(),
            active_inputs,
            exc,
            inh,
            agent.brain.rate(s as usize, b)
        );
        contrib.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        for &(p, wv, r) in contrib.iter().take(6) {
            println!(
                "      {:<14} {:<6} weight {:+.3} rate {:.5} hops {}",
                c.cell_types[c.neurons.cell_type[p as usize] as usize],
                format!("{:?}", c.neurons.side[p as usize]),
                wv,
                r,
                fmt_hops(hops[p as usize])
            );
        }
    }
    Ok(())
}

fn mean_rate(agent: &flyplay_train::Agent, ns: &[u32], b: usize) -> f32 {
    ns.iter().map(|&i| agent.brain.rate(i as usize, b)).sum::<f32>() / ns.len().max(1) as f32
}

/// A blank view with food at `(forward, right)` cells from the head.
fn patch(view: &View, fwd: i32, right: i32) -> Vec<f32> {
    let mut img = vec![view.empty; view.pixels()];
    for py in 0..view.size {
        for px in 0..view.size {
            if view.cell_offset(px, py) == (fwd, right) {
                img[py * view.size + px] = view.food;
            }
        }
    }
    img
}

/// Fewest synapses from any source to each neuron (`u32::MAX` if unreachable).
/// With `excitatory_only`, only positive edges count as a path.
fn hop_distance(c: &Connectome, sources: &[u32], excitatory_only: bool) -> Vec<u32> {
    let n = c.n_neurons();
    // Forward adjacency (pre -> posts) from the post-major CSR.
    let mut out_ptr = vec![0usize; n + 1];
    for (&p, &w) in c.csr.col.iter().zip(&c.csr.w) {
        if !excitatory_only || w > 0.0 {
            out_ptr[p as usize + 1] += 1;
        }
    }
    for i in 0..n {
        out_ptr[i + 1] += out_ptr[i];
    }
    let mut fill = out_ptr.clone();
    let mut out = vec![0u32; out_ptr[n]];
    for post in 0..n {
        let (cols, ws) = c.csr.row(post);
        for (&p, &w) in cols.iter().zip(ws) {
            if !excitatory_only || w > 0.0 {
                out[fill[p as usize]] = post as u32;
                fill[p as usize] += 1;
            }
        }
    }
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    for &s in sources {
        if dist[s as usize] != 0 {
            dist[s as usize] = 0;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        let d = dist[u as usize] + 1;
        for &v in &out[out_ptr[u as usize]..out_ptr[u as usize + 1]] {
            if dist[v as usize] == u32::MAX {
                dist[v as usize] = d;
                q.push_back(v);
            }
        }
    }
    dist
}

fn fmt_hops(h: u32) -> String {
    if h == u32::MAX {
        "none".into()
    } else {
        h.to_string()
    }
}
