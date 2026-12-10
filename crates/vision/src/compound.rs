//! Vision v2: the body's compound eyes drive FlyWire photoreceptors column by column.
//!
//! FlyGym gives each eye 721 ommatidia on a hex lattice, each read as one intensity
//! (from its pale or yellow channel). FlyWire's column map (`column_assignment.csv.gz`
//! from Codex) places each optic lobe's R7 and R8 photoreceptors in about 680 eye
//! columns with hex coordinates. Each ommatidium drives the R7 and R8 of the column
//! nearest to it, once both lattices are put in the same frame (anterior, dorsal)
//! and scaled to the same spread.
//!
//! **Assumption to check:** the orientation of FlyWire's column coordinates. Codex
//! gives no anatomical axes, so `y` is taken as dorsal–ventral (the eye's long axis,
//! as in FlyGym's lattice) and the signs come from [`EyeConfig`]. Each eye still
//! drives its own optic lobe whatever the signs, so left against right is safe; what
//! the signs decide is which part of each eye looks forward.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use flyplay_connectome::{Connectome, Side};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EyeConfig {
    /// FlyWire's column map (Codex, `column_assignment.csv.gz`).
    pub columns: PathBuf,
    /// FlyGym's ommatidia lattice, written by `python/body/export_ommatidia.py`.
    pub ommatidia: PathBuf,
    /// Photoreceptor types each ommatidium drives in its column.
    pub types: Vec<String>,
    /// Input current for an ommatidium of brightness 1.
    pub input_scale: f32,
    /// FlyWire column `x` grows toward the front of the eye (else toward the back).
    pub x_anterior: bool,
    /// FlyWire column `y` grows toward the top of the eye (else toward the bottom).
    pub y_dorsal: bool,
    /// In FlyGym's left-eye image, columns grow toward the back of the eye (the right eye
    /// is its mirror image). Measured with a pillar dead ahead: it lights the left eye's
    /// highest columns and the right eye's lowest, so this is false.
    pub image_col_posterior_left: bool,
}

impl Default for EyeConfig {
    fn default() -> Self {
        EyeConfig {
            columns: "data/flywire/column_assignment.csv.gz".into(),
            ommatidia: "python/body/ommatidia.csv".into(),
            types: vec!["R7".into(), "R8".into()],
            input_scale: 1.0,
            x_anterior: true,
            y_dorsal: true,
            image_col_posterior_left: false,
        }
    }
}

/// One FlyWire eye column: its hex coordinates and photoreceptor root ids.
#[derive(Clone, Debug, Default)]
pub struct Column {
    pub x: f32,
    pub y: f32,
    pub roots: Vec<i64>,
}

/// Read Codex's column map: `root_id,hemisphere,type,column_id,x,y,p,q`. Returns, per
/// hemisphere (left, right), the columns that hold at least one neuron of `types`.
pub fn read_columns(path: &Path, types: &[String]) -> Result<[Vec<Column>; 2]> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader: Box<dyn Read> = if path.extension().is_some_and(|e| e == "gz") {
        Box::new(flate2::read::GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut rdr = csv::Reader::from_reader(reader);
    let head = rdr.headers()?.clone();
    let col = |name: &str| {
        head.iter().position(|h| h == name).with_context(|| format!("no `{name}` column in {}", path.display()))
    };
    let (ri, hi, ti, ci, xi, yi) =
        (col("root_id")?, col("hemisphere")?, col("type")?, col("column_id")?, col("x")?, col("y")?);
    let mut by: [HashMap<u32, Column>; 2] = Default::default();
    for rec in rdr.records() {
        let rec = rec?;
        if !types.iter().any(|t| t == &rec[ti]) {
            continue;
        }
        let h = match &rec[hi] {
            "left" => 0,
            "right" => 1,
            other => anyhow::bail!("unknown hemisphere {other:?} in {}", path.display()),
        };
        let c = by[h].entry(rec[ci].parse()?).or_insert_with(|| Column {
            x: rec[xi].parse().unwrap_or(0.0),
            y: rec[yi].parse().unwrap_or(0.0),
            roots: vec![],
        });
        c.roots.push(rec[ri].parse()?);
    }
    let sorted = |m: &HashMap<u32, Column>| {
        let mut v: Vec<(u32, Column)> = m.iter().map(|(&k, c)| (k, c.clone())).collect();
        v.sort_by_key(|(k, _)| *k);
        v.into_iter().map(|(_, c)| c).collect::<Vec<_>>()
    };
    Ok([sorted(&by[0]), sorted(&by[1])])
}

/// Read FlyGym's lattice: `ommatidium,row,col,pale`; returns each ommatidium's image centre.
pub fn read_ommatidia(path: &Path) -> Result<Vec<(f32, f32)>> {
    let mut rdr = csv::Reader::from_path(path).with_context(|| format!("opening {}", path.display()))?;
    let mut out = vec![];
    for (i, rec) in rdr.records().enumerate() {
        let rec = rec?;
        ensure!(rec[0].parse::<usize>()? == i, "ommatidia out of order in {}", path.display());
        out.push((rec[1].parse()?, rec[2].parse()?));
    }
    Ok(out)
}

/// Centre each axis and scale it to unit spread.
fn standardise(p: &mut [(f32, f32)]) {
    let n = p.len() as f32;
    for axis in 0..2 {
        let get = |q: &(f32, f32)| if axis == 0 { q.0 } else { q.1 };
        let mean = p.iter().map(get).sum::<f32>() / n;
        let sd = (p.iter().map(|q| (get(q) - mean).powi(2)).sum::<f32>() / n).sqrt().max(1e-6);
        for q in p.iter_mut() {
            let v = if axis == 0 { &mut q.0 } else { &mut q.1 };
            *v = (*v - mean) / sd;
        }
    }
}

/// Which ommatidium of which eye drives each photoreceptor.
pub struct CompoundEye {
    /// `(neuron, eye, ommatidium)`; eye 0 is the left eye.
    pub taps: Vec<(u32, u8, u16)>,
    pub per_eye: usize,
    pub scale: f32,
    /// Per eye: columns used, columns available, and mean distance from an
    /// ommatidium to its column in standardised units.
    pub report: [(usize, usize, f32); 2],
}

impl CompoundEye {
    pub fn new(c: &Connectome, cfg: &EyeConfig) -> Result<CompoundEye> {
        let columns = read_columns(&cfg.columns, &cfg.types)?;
        let omm = read_ommatidia(&cfg.ommatidia)?;
        let index: HashMap<i64, u32> = c.neurons.root_id.iter().enumerate().map(|(i, &r)| (r, i as u32)).collect();
        let mut taps = vec![];
        let mut report = [(0, 0, 0.0); 2];
        for (eye, side) in [(0usize, Side::Left), (1, Side::Right)] {
            let cols = &columns[eye];
            ensure!(!cols.is_empty(), "no {side:?} columns with {:?} in {}", cfg.types, cfg.columns.display());
            // Both lattices in (anterior, dorsal) coordinates.
            let sx = if cfg.x_anterior { 1.0 } else { -1.0 };
            let sy = if cfg.y_dorsal { 1.0 } else { -1.0 };
            let mut fw: Vec<(f32, f32)> = cols.iter().map(|k| (sx * k.x, sy * k.y)).collect();
            // FlyGym: image rows grow downward; the right eye's image is the left's mirror.
            let back = if cfg.image_col_posterior_left == (eye == 0) { -1.0 } else { 1.0 };
            let mut fg: Vec<(f32, f32)> = omm.iter().map(|&(r, col)| (back * col, -r)).collect();
            standardise(&mut fw);
            standardise(&mut fg);
            let mut used = vec![false; cols.len()];
            let mut dist = 0.0;
            for (o, p) in fg.iter().enumerate() {
                let (k, d) = fw
                    .iter()
                    .map(|q| (q.0 - p.0).powi(2) + (q.1 - p.1).powi(2))
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                used[k] = true;
                dist += d.sqrt() / fg.len() as f32;
                for r in &cols[k].roots {
                    // Photoreceptors on the wrong side or missing from this graph are skipped.
                    if let Some(&n) = index.get(r) {
                        if c.neurons.side[n as usize] == side {
                            taps.push((n, eye as u8, o as u16));
                        }
                    }
                }
            }
            report[eye] = (used.iter().filter(|&&u| u).count(), cols.len(), dist);
        }
        ensure!(!taps.is_empty(), "no photoreceptor in the column map is in this graph");
        Ok(CompoundEye { taps, per_eye: omm.len(), scale: cfg.input_scale, report })
    }

    /// Set brain `b`'s input current from both eyes' readings: eye × ommatidium ×
    /// channel (2), 0–255, as `flyplay_body::BodyEnv::eyes` gives them. Only one channel
    /// of each ommatidium is lit (its pale or yellow type), so the two are summed.
    pub fn apply(&self, eyes: &[u8], ext: &mut [f32], batch: usize, b: usize) {
        debug_assert_eq!(eyes.len(), 2 * self.per_eye * 2);
        for &(n, eye, o) in &self.taps {
            let i = (eye as usize * self.per_eye + o as usize) * 2;
            ext[n as usize * batch + b] = self.scale * (eyes[i] as f32 + eyes[i + 1] as f32) / 255.0;
        }
    }

    /// Photoreceptor neurons this eye drives.
    pub fn neurons(&self) -> usize {
        let mut n: Vec<u32> = self.taps.iter().map(|t| t.0).collect();
        n.sort_unstable();
        n.dedup();
        n.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flyplay_connectome::synth::{synthetic, SynthOptions};

    /// A hand-made map: three columns per eye along the anterior axis, and three
    /// ommatidia in FlyGym's image frame. Each ommatidium must reach the column at the
    /// same place, and each eye only its own side's photoreceptors.
    #[test]
    fn ommatidia_reach_the_matching_column() {
        let c = synthetic(&SynthOptions { neurons: 30_000, fan_in: 0, seed: 0 });
        let r7 = c.select(&["R7".to_string()], None);
        let side = |n: u32| c.neurons.side[n as usize];
        let left: Vec<u32> = r7.iter().copied().filter(|&n| side(n) == Side::Left).take(3).collect();
        let right: Vec<u32> = r7.iter().copied().filter(|&n| side(n) == Side::Right).take(3).collect();
        let dir = std::env::temp_dir().join(format!("flyplay-eye-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut csv = String::from("root_id,hemisphere,type,column_id,x,y,p,q\n");
        for (h, ns) in [("left", &left), ("right", &right)] {
            for (k, &n) in ns.iter().enumerate() {
                // Column x = -1, 0, 1 (x grows toward the front); the middle one sits lower, like
                // the middle ommatidium (image row 1).
                csv += &format!(
                    "{},{h},R7,{k},{},{},0,0\n",
                    c.neurons.root_id[n as usize],
                    k as i32 - 1,
                    -((k % 2) as i32)
                );
            }
        }
        std::fs::write(dir.join("cols.csv"), csv).unwrap();
        // Image columns grow toward the front in the left eye (FlyGym's layout).
        std::fs::write(dir.join("omm.csv"), "ommatidium,row,col,pale\n0,0,10,0\n1,1,20,1\n2,0,30,0\n").unwrap();
        let cfg = EyeConfig {
            columns: dir.join("cols.csv"),
            ommatidia: dir.join("omm.csv"),
            types: vec!["R7".into()],
            ..Default::default()
        };
        let eye = CompoundEye::new(&c, &cfg).unwrap();
        for &(n, e, o) in &eye.taps {
            let (ns, mirrored) = if e == 0 { (&left, false) } else { (&right, true) };
            // Left eye: ommatidium 2 is the frontmost, as is column 2; the right eye's image is mirrored.
            let k = if mirrored { 2 - o as usize } else { o as usize };
            assert_eq!(n, ns[k], "eye {e} ommatidium {o}");
        }
        assert_eq!(eye.taps.len(), 6);
        let mut eyes = vec![0u8; 2 * 3 * 2];
        eyes[(2) * 2] = 255; // left eye, ommatidium 2, yellow channel
        let mut ext = vec![0.0; c.n_neurons()];
        eye.apply(&eyes, &mut ext, 1, 0);
        assert_eq!(ext[left[2] as usize], 1.0);
        assert_eq!(ext[left[0] as usize], 0.0);
        std::fs::remove_dir_all(dir).ok();
    }
}
