//! `drive`: the frozen brain drives SuperTuxKart through a trained linear readout over a
//! population of neurons (plan milestone 6), and saves what DAgger needs: at every decision the
//! population's rates and the scripted expert's action for the same state.
//!
//! The readout comes from `python/stk/fit_readout.py`: `FLYRD001`, u32 neurons, u32 outputs (3),
//! u32 neuron indices, then f32 mean and scale per feature (each neuron's rate, then its change
//! since the last decision), f32 weights `[output][feature]` and f32 bias per output. Outputs are
//! steer (clamped to −1..1), accelerator (0..1) and brake (on above 0.5).
//!
//! Output folder: `features.bin` (as `flyplay features`), `labels.bin` (`FLYLAB01`, u32
//! episodes, u32 decisions, u32 fields, then f32 `[episode][decision][field]`: expert steer,
//! expert accelerator, expert brake, speed, live, metres so far, applied steer, applied
//! accelerator, applied brake) and `episodes.csv` (seed, track, metres, decisions).

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use flyplay_stk::{Controls, StkEnv};
use flyplay_train::env::{Env, Outcome};

use crate::config::Config;
use crate::play::build_agent;

pub struct LinearReadout {
    pub neurons: Vec<u32>,
    mean: Vec<f32>,
    scale: Vec<f32>,
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl LinearReadout {
    pub fn load(path: &Path) -> Result<LinearReadout> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(b.len() >= 16 && &b[..8] == b"FLYRD001", "{} is not a FLYRD001 readout", path.display());
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let (n, k) = (u(8) as usize, u(12) as usize);
        ensure!(k == 3, "readout has {k} outputs, expected 3");
        let f = 2 * n;
        let need = 16 + 4 * (n + 2 * f + k * f + k);
        ensure!(b.len() == need, "{} has {} bytes, expected {need}", path.display(), b.len());
        let neurons = (0..n).map(|i| u(16 + 4 * i)).collect();
        let mut o = 16 + 4 * n;
        let mut take = |m: usize| {
            let v: Vec<f32> =
                (0..m).map(|i| f32::from_le_bytes(b[o + 4 * i..o + 4 * i + 4].try_into().unwrap())).collect();
            o += 4 * m;
            v
        };
        let (mean, scale, w, bias) = (take(f), take(f), take(k * f), take(k));
        Ok(LinearReadout { neurons, mean, scale, w, bias })
    }

    /// Controls from features (`rates` then `changes`, one per neuron).
    pub fn controls(&self, feat: &[f32]) -> Controls {
        let f = feat.len();
        let mut out = self.bias.clone();
        for (j, &x) in feat.iter().enumerate() {
            let z = (x - self.mean[j]) * self.scale[j];
            if z != 0.0 {
                for (k, o) in out.iter_mut().enumerate() {
                    *o += self.w[k * f + j] * z;
                }
            }
        }
        Controls { steer: out[0].clamp(-1.0, 1.0), accel: out[1].clamp(0.0, 1.0), brake: out[2] > 0.5 }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn drive(
    cfg: &Config,
    graph: Option<&Path>,
    readout: &Path,
    first_seed: u64,
    episodes: usize,
    decisions: usize,
    mix: f32,
    held_out: bool,
    blind: bool,
    record: Option<&Path>,
    out: &Path,
) -> Result<()> {
    let ro = LinearReadout::load(readout)?;
    let mut stk = cfg.stk.clone().context("config has no [stk] section")?;
    if held_out {
        ensure!(!stk.held_out.is_empty(), "[stk] held_out is empty");
        stk.tracks = stk.held_out.clone();
    }
    stk.expert = true;
    stk.mix = mix;
    stk.record = record.map(Path::to_path_buf);
    let bs = cfg.run.batch.max(1);
    let mut agent = build_agent(cfg, bs, graph)?;
    let mut env = StkEnv::new(&stk, bs)?;
    let n = ro.neurons.len();
    let px = env.image_side().pow(2);
    let fields = 9;
    let mut feats = vec![0.0f32; episodes * decisions * n];
    let mut labels = vec![0.0f32; episodes * decisions * fields];
    let mut csv = String::from("seed,track,metres,decisions\n");
    let mut img = vec![0.0f32; px];
    let mut prev = vec![0.0f32; bs * n];
    let mut feat = vec![0.0f32; 2 * n];
    let mut controls = vec![Controls::default(); bs];
    let mut outcomes: Vec<Outcome> = Vec::new();
    let t0 = Instant::now();
    for first in (0..episodes).step_by(bs) {
        let lanes = bs.min(episodes - first);
        let seeds: Vec<u64> = (0..bs as u64).map(|b| first_seed + first as u64 + b).collect();
        env.reset_each(&seeds);
        agent.brain.reset();
        prev.fill(0.0);
        let mut metres = vec![0.0f32; bs];
        for t in 0..decisions {
            if env.all_done() {
                break;
            }
            for b in 0..bs {
                if env.done(b) || blind {
                    img.fill(0.0);
                } else {
                    env.render(b, &mut img);
                }
                agent.retina.apply(&img, &mut agent.brain.ext, bs, b);
            }
            agent.brain.tick(&agent.params);
            for b in 0..bs {
                for (k, &i) in ro.neurons.iter().enumerate() {
                    let r = agent.brain.rate(i as usize, b);
                    feat[k] = r;
                    feat[n + k] = if t == 0 { 0.0 } else { r - prev[b * n + k] };
                    prev[b * n + k] = r;
                }
                controls[b] = ro.controls(&feat);
                if b < lanes {
                    let e = first + b;
                    feats[(e * decisions + t) * n..(e * decisions + t + 1) * n].copy_from_slice(&feat[..n]);
                    let l = env.label(b);
                    let c = controls[b];
                    let row = [
                        l.steer,
                        l.accel,
                        l.brake as u8 as f32,
                        l.speed,
                        (!env.done(b)) as u8 as f32,
                        metres[b],
                        c.steer,
                        c.accel,
                        c.brake as u8 as f32,
                    ];
                    labels[(e * decisions + t) * fields..(e * decisions + t + 1) * fields].copy_from_slice(&row);
                }
            }
            env.step_controls(&controls, &mut outcomes);
            for (b, o) in outcomes.iter().enumerate() {
                metres[b] += o.reward;
            }
        }
        for b in 0..lanes {
            let s = env.summary(b);
            let track = &stk.tracks[(seeds[b] % stk.tracks.len() as u64) as usize];
            csv += &format!("{},{track},{:.1},{}\n", seeds[b], s.reward, s.ticks);
        }
        let done = first + lanes;
        eprintln!("  episodes {done}/{episodes} ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("episodes.csv"), &csv)?;
    let write = |name: &str, magic: &[u8], dims: [usize; 3], data: &[f32]| -> Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(name))?);
        f.write_all(magic)?;
        for v in dims {
            f.write_all(&(v as u32).to_le_bytes())?;
        }
        for v in data {
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    };
    write("features.bin", b"FLYFEAT1", [episodes, decisions, n], &feats)?;
    write("labels.bin", b"FLYLAB01", [episodes, decisions, fields], &labels)?;
    let rows: Vec<f64> = csv.lines().skip(1).filter_map(|l| l.split(',').nth(2)?.parse().ok()).collect();
    let (m, ci) = flyplay_train::mean_ci(&rows);
    println!(
        "drive: {episodes} episodes, mix {mix}: {m:.1} ± {ci:.1} m per episode ({:.1} min)",
        t0.elapsed().as_secs_f64() / 60.0
    );
    Ok(())
}
