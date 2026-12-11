//! `features`: run the frozen brain over recorded driving (`python/stk/record.py`) and save the
//! activity of one population of neurons (by default all descending neurons) at every decision,
//! for fitting and probing a readout offline (plan milestone 5).
//!
//! Episodes run in lockstep, one per brain in the batch, each frame applied to the eyes and the
//! brain ticked once per decision, exactly as `play` does it. The brain is reset between batches.
//!
//! Output folder: `features.bin` (`FLYFEAT1`, u32 episodes, u32 decisions, u32 neurons, then
//! f32 rates `[episode][decision][neuron]`) and `neurons.csv` (index, root id, cell type, side).

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};

use crate::config::Config;
use crate::play::build_agent;

pub struct Recording {
    pub episodes: usize,
    pub decisions: usize,
    pub side: usize,
    pub frames: Vec<u8>,
}

pub fn load_recording(path: &Path) -> Result<Recording> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(bytes.len() >= 20 && &bytes[..8] == b"FLYREC01", "{} is not a FLYREC01 file", path.display());
    let u = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
    let (episodes, decisions, side) = (u(8), u(12), u(16));
    ensure!(bytes.len() == 20 + episodes * decisions * side * side, "{} has the wrong length", path.display());
    Ok(Recording { episodes, decisions, side, frames: bytes[20..].to_vec() })
}

pub fn features(cfg: &Config, graph: Option<&Path>, frames: &Path, population: &str, out: &Path) -> Result<()> {
    let rec = load_recording(frames)?;
    let want = crate::play::image_side(cfg);
    ensure!(rec.side == want, "frames are {0}x{0} but the config's image is {1}x{1}", rec.side, want);
    let c = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?;
    let sc = c.super_classes.iter().position(|s| s == population);
    let neurons: Vec<u32> =
        (0..c.n_neurons() as u32).filter(|&i| sc == Some(c.neurons.super_class[i as usize] as usize)).collect();
    ensure!(!neurons.is_empty(), "graph has no neurons of super class {population:?}");
    std::fs::create_dir_all(out)?;
    let mut csv = String::from("index,root_id,cell_type,side\n");
    for &i in &neurons {
        let i = i as usize;
        csv += &format!(
            "{i},{},{},{}\n",
            c.neurons.root_id[i],
            c.cell_types[c.neurons.cell_type[i] as usize],
            format!("{:?}", c.neurons.side[i])
        );
    }
    std::fs::write(out.join("neurons.csv"), csv)?;
    drop(c);

    let bs = cfg.run.batch.max(1);
    let mut agent = build_agent(cfg, bs, graph)?;
    let px = rec.side * rec.side;
    let mut img = vec![0.0f32; px];
    let mut data = vec![0.0f32; rec.episodes * rec.decisions * neurons.len()];
    let t0 = Instant::now();
    for first in (0..rec.episodes).step_by(bs) {
        let lanes = bs.min(rec.episodes - first);
        agent.brain.reset();
        for t in 0..rec.decisions {
            for b in 0..bs {
                if b < lanes {
                    let f = ((first + b) * rec.decisions + t) * px;
                    for (v, &p) in img.iter_mut().zip(&rec.frames[f..f + px]) {
                        *v = p as f32 / 255.0;
                    }
                } else {
                    img.fill(0.0);
                }
                agent.retina.apply(&img, &mut agent.brain.ext, bs, b);
            }
            agent.brain.tick(&agent.params);
            for b in 0..lanes {
                let o = ((first + b) * rec.decisions + t) * neurons.len();
                for (k, &i) in neurons.iter().enumerate() {
                    data[o + k] = agent.brain.rate(i as usize, b);
                }
            }
        }
        eprintln!(
            "  episodes {}-{} of {} ({:.0} decisions/s)",
            first,
            first + lanes - 1,
            rec.episodes,
            ((first + lanes) * rec.decisions) as f64 / t0.elapsed().as_secs_f64()
        );
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("features.bin"))?);
    f.write_all(b"FLYFEAT1")?;
    for v in [rec.episodes, rec.decisions, neurons.len()] {
        f.write_all(&(v as u32).to_le_bytes())?;
    }
    for v in &data {
        f.write_all(&v.to_le_bytes())?;
    }
    eprintln!(
        "{} neurons x {} decisions -> {} ({:.1} min)",
        neurons.len(),
        rec.episodes * rec.decisions,
        out.display(),
        t0.elapsed().as_secs_f64() / 60.0
    );
    Ok(())
}
