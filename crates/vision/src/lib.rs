//! Vision v1: the game image drives photoreceptors directly.
//!
//! The egocentric image is split down the middle; the left half goes to the
//! left eye's photoreceptors and the right half to the right eye's. Each
//! photoreceptor samples one pixel and gets that pixel's brightness as input
//! current.
//!
//! **Known gap:** v1 has no real retinotopy. FlyWire neurons carry no eye
//! position, so photoreceptors are laid over their half of the image in
//! root-id order. Neighbouring pixels therefore do not reach neighbouring
//! columns. A column map (or the flyvis port, v2) fixes this; until then the
//! brain still sees left versus right, brightness and how much of each half
//! is lit, but not fine shape.
//!
//! **Column view** (`columns` set): the image is laid over each eye's columns
//! instead, so neighbouring pixels reach neighbouring columns. Each eye's columns
//! (FlyWire's column map, plus R1-6 placed by `python/stk/r16_columns.py`) are
//! stretched over its half of the image, front of the eye at the image's centre line
//! and top of the eye at the top. The frame can be colour: R7 then reads the blue
//! channel, R8 the green, R1-6 the brightness. The fit of the eye's field onto a
//! narrow camera view, and the colour split, are engineered choices.
//!
//! **Look-ahead cue** (`cue` set): the frame's last bytes carry the bearings of points ahead on
//! the track's centre line, each as a ring of Gaussian-tuned bins (`python/stk/game.py`,
//! `cue_code`), the way SuperFly64 gives its fly the bearing to a coin ahead. Each bearing drives
//! its own visual projection cell types: bins left of straight ahead drive the left hemisphere's
//! cells, bins to the right the right's, each bin an equal share of that side's cells in root-id
//! order. This is track geometry the fly could never see, so it is an engineered input, not vision.

pub mod compound;

use std::path::PathBuf;

use flyplay_connectome::{Connectome, Side};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionConfig {
    /// Cell types that receive the image.
    pub input_types: Vec<String>,
    /// Input current for a pixel of brightness 1.
    pub input_scale: f32,
    /// Column maps (`root_id,hemisphere,type,column_id,x,y`): set to use the column view.
    pub columns: Vec<PathBuf>,
    /// The frame for the column view: width, height and channels (1 grey, 3 colour).
    pub image: [usize; 3],
    /// With a colour frame: R7 reads blue, R8 green, other types brightness. Else all brightness.
    pub colour: bool,
    /// Column `x` grows toward the front of the eye; column `y` toward the top (unchecked, as in
    /// the compound eye).
    pub x_anterior: bool,
    pub y_dorsal: bool,
    /// The look-ahead cue in the frame's tail (column view only).
    pub cue: Option<CueConfig>,
    /// Feed the cue only, not the image: the control for how much the image adds.
    pub blank_image: bool,
    /// A taps file (`root_id,byte`): each listed neuron's input is that byte of the frame. For
    /// inputs computed outside, such as a trained optic lobe's cells (python/stk/fv_bridge.py).
    /// Overrides `input_types` and `columns`.
    pub taps: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CueConfig {
    /// Bins per bearing (even: half each side).
    pub bins: usize,
    /// Per bearing (near, then far), the cell types it drives.
    pub types: Vec<Vec<String>>,
    /// Input current for a bin firing at 1.
    pub scale: f32,
}

impl Default for CueConfig {
    fn default() -> Self {
        CueConfig { bins: 8, types: vec![vec!["LC10a".into()], vec!["LC10d".into()]], scale: 1.0 }
    }
}

impl CueConfig {
    /// Bytes the cue takes at the end of the frame.
    pub fn len(&self) -> usize {
        self.bins * self.types.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for VisionConfig {
    fn default() -> Self {
        VisionConfig {
            input_types: vec!["R7".into(), "R8".into(), "R1-6".into()],
            input_scale: 1.0,
            columns: vec![],
            image: [0, 0, 0],
            colour: false,
            x_anterior: true,
            y_dorsal: true,
            cue: None,
            blank_image: false,
            taps: None,
        }
    }
}

const LUMA: [f32; 3] = [0.299, 0.587, 0.114];

pub struct Retina {
    /// `(neuron, pixel)`: the neuron's input is that pixel's brightness. In a colour column
    /// view, `pixel` is the index of the pixel's first channel.
    pub taps: Vec<(u32, u32)>,
    /// Per tap, the weight of each channel (empty: one grey value per pixel).
    pub mix: Vec<[f32; 3]>,
    /// The frame is `size * size` values.
    pub size: usize,
    pub scale: f32,
    /// `(neuron, byte)`: the look-ahead cue's taps, reading the frame's tail.
    pub cue_taps: Vec<(u32, u32)>,
    pub cue_scale: f32,
}

impl Retina {
    pub fn new(c: &Connectome, cfg: &VisionConfig, size: usize) -> anyhow::Result<Retina> {
        let mut r = Self::image(c, cfg, size)?;
        if cfg.blank_image {
            r.taps.clear();
            r.mix.clear();
        }
        if let Some(cue) = &cfg.cue {
            anyhow::ensure!(!cfg.columns.is_empty(), "vision.cue needs the column view (vision.columns)");
            anyhow::ensure!(cue.bins >= 2 && cue.bins % 2 == 0, "vision.cue.bins must be even and at least 2");
            let start = size * size - cue.len();
            let half = cue.bins / 2;
            for (j, types) in cue.types.iter().enumerate() {
                for (k0, side) in [(0, Side::Left), (half, Side::Right)] {
                    let neurons = c.select(types, Some(side));
                    anyhow::ensure!(!neurons.is_empty(), "no {side:?} neurons of cue types {types:?}");
                    for (i, &n) in neurons.iter().enumerate() {
                        let k = k0 + i * half / neurons.len();
                        r.cue_taps.push((n, (start + j * cue.bins + k) as u32));
                    }
                }
            }
            let mut seen = std::collections::HashSet::new();
            anyhow::ensure!(
                r.cue_taps.iter().all(|t| seen.insert(t.0)),
                "vision.cue.types: each bearing needs its own cell types (a cell can carry one bearing)"
            );
            r.cue_scale = cue.scale;
        }
        Ok(r)
    }

    fn image(c: &Connectome, cfg: &VisionConfig, size: usize) -> anyhow::Result<Retina> {
        if let Some(path) = &cfg.taps {
            return Self::taps_file(c, path, cfg.input_scale, size);
        }
        if !cfg.columns.is_empty() {
            return Self::columns(c, cfg, size);
        }
        let half = size / 2;
        let mut taps = Vec::new();
        for (side, x0) in [(Side::Left, 0), (Side::Right, half)] {
            let neurons = c.select(&cfg.input_types, Some(side));
            anyhow::ensure!(
                !neurons.is_empty(),
                "no {side:?} neurons of input types {:?}; check the vision config",
                cfg.input_types
            );
            let pixels: Vec<u32> =
                (0..size).flat_map(|y| (x0..x0 + half).map(move |x| (y * size + x) as u32)).collect();
            // Spread neurons evenly over the pixels: every pixel is covered when
            // there are more neurons than pixels, and pixels are evenly skipped when fewer.
            for (k, &n) in neurons.iter().enumerate() {
                taps.push((n, pixels[k * pixels.len() / neurons.len()]));
            }
        }
        Ok(Retina { taps, mix: vec![], size, scale: cfg.input_scale, cue_taps: vec![], cue_scale: 0.0 })
    }

    /// Taps read from a `root_id,byte` CSV; neurons not in this graph are skipped.
    fn taps_file(c: &Connectome, path: &std::path::Path, scale: f32, size: usize) -> anyhow::Result<Retina> {
        use anyhow::Context;
        let index: std::collections::HashMap<i64, u32> =
            c.neurons.root_id.iter().enumerate().map(|(i, &r)| (r, i as u32)).collect();
        let mut rdr = csv::Reader::from_path(path).with_context(|| format!("opening {}", path.display()))?;
        let mut taps = vec![];
        for rec in rdr.records() {
            let rec = rec?;
            let root: i64 = rec[0].parse()?;
            let byte: u32 = rec[1].parse()?;
            anyhow::ensure!(
                (byte as usize) < size * size,
                "byte {byte} is past the {size}x{size} frame in {}",
                path.display()
            );
            if let Some(&n) = index.get(&root) {
                taps.push((n, byte));
            }
        }
        anyhow::ensure!(!taps.is_empty(), "no neuron of {} is in this graph", path.display());
        Ok(Retina { taps, mix: vec![], size, scale, cue_taps: vec![], cue_scale: 0.0 })
    }

    /// The column view: each photoreceptor reads the pixel at its column's place in its eye's
    /// half of the frame.
    fn columns(c: &Connectome, cfg: &VisionConfig, size: usize) -> anyhow::Result<Retina> {
        let [w, h, ch] = cfg.image;
        let cue = cfg.cue.as_ref().map_or(0, CueConfig::len);
        let fits = if cue == 0 { w * h * ch == size * size } else { w * h * ch + cue <= size * size };
        anyhow::ensure!(
            w >= 2 && h >= 1 && (ch == 1 || ch == 3) && fits,
            "vision.image {:?} must be width, height and 1 or 3 channels filling the {size}x{size} frame \
             (with a cue: leaving its {cue} bytes free at the end)",
            cfg.image
        );
        let index: std::collections::HashMap<i64, u32> =
            c.neurons.root_id.iter().enumerate().map(|(i, &r)| (r, i as u32)).collect();
        // Per eye: (type, column x, column y, roots).
        let mut eyes: [Vec<(String, f32, f32, Vec<i64>)>; 2] = Default::default();
        for path in &cfg.columns {
            for t in &cfg.input_types {
                let cols = compound::read_columns(path, std::slice::from_ref(t))?;
                for (e, list) in cols.into_iter().enumerate() {
                    for k in list {
                        eyes[e].push((t.clone(), k.x, k.y, k.roots));
                    }
                }
            }
        }
        let sx = if cfg.x_anterior { 1.0 } else { -1.0 };
        let sy = if cfg.y_dorsal { 1.0 } else { -1.0 };
        let half = w / 2;
        let (mut taps, mut mix) = (vec![], vec![]);
        for (e, side) in [(0usize, Side::Left), (1, Side::Right)] {
            let cols = &eyes[e];
            anyhow::ensure!(!cols.is_empty(), "no {side:?} columns for {:?}", cfg.input_types);
            let range = |f: &dyn Fn(&(String, f32, f32, Vec<i64>)) -> f32| {
                let lo = cols.iter().map(f).fold(f32::INFINITY, f32::min);
                let hi = cols.iter().map(f).fold(f32::NEG_INFINITY, f32::max);
                (lo, (hi - lo).max(1e-6))
            };
            let (a0, ar) = range(&|k| sx * k.1);
            let (d0, dr) = range(&|k| sy * k.2);
            for (t, x, y, roots) in cols {
                let u = (sx * x - a0) / ar; // 0 at the back of the eye, 1 at the front
                let v = (sy * y - d0) / dr; // 0 at the bottom, 1 at the top
                let col = (u * (half - 1) as f32).round() as usize;
                let px = if e == 0 { col } else { w - 1 - col };
                let py = ((1.0 - v) * (h - 1) as f32).round() as usize;
                let base = ((py * w + px) * ch) as u32;
                let weights = match (ch, cfg.colour, t.as_str()) {
                    (1, _, _) => [1.0, 0.0, 0.0],
                    (_, true, "R7") => [0.0, 0.0, 1.0],
                    (_, true, "R8") => [0.0, 1.0, 0.0],
                    _ => LUMA,
                };
                for r in roots {
                    if let Some(&n) = index.get(r) {
                        if c.neurons.side[n as usize] == side {
                            taps.push((n, base));
                            mix.push(weights);
                        }
                    }
                }
            }
        }
        anyhow::ensure!(!taps.is_empty(), "no photoreceptor of the column maps is in this graph");
        Ok(Retina { taps, mix, size, scale: cfg.input_scale, cue_taps: vec![], cue_scale: 0.0 })
    }

    /// Set the input current of brain `b` from one image (`size * size`, row-major).
    /// `ext` uses the brain's `[neuron * batch + b]` layout.
    pub fn apply(&self, image: &[f32], ext: &mut [f32], batch: usize, b: usize) {
        debug_assert_eq!(image.len(), self.size * self.size);
        for &(n, p) in &self.cue_taps {
            ext[n as usize * batch + b] = self.cue_scale * image[p as usize];
        }
        if self.mix.is_empty() {
            for &(n, p) in &self.taps {
                ext[n as usize * batch + b] = self.scale * image[p as usize];
            }
            return;
        }
        for (&(n, p), m) in self.taps.iter().zip(&self.mix) {
            let p = p as usize;
            let mut v = m[0] * image[p];
            if m[1] != 0.0 || m[2] != 0.0 {
                v += m[1] * image[p + 1] + m[2] * image[p + 2];
            }
            ext[n as usize * batch + b] = self.scale * v;
        }
    }

    /// Pixels no photoreceptor looks at (non-zero when there are fewer neurons than pixels).
    /// In a colour column view, counts channel values, so it is only a rough guide there.
    pub fn uncovered_pixels(&self) -> usize {
        let mut seen = vec![false; self.size * self.size];
        for &(_, p) in &self.taps {
            seen[p as usize] = true;
        }
        seen.iter().filter(|&&s| !s).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flyplay_connectome::synth::{synthetic, SynthOptions};

    #[test]
    fn each_eye_sees_its_own_half() {
        let c = synthetic(&SynthOptions { neurons: 30_000, fan_in: 0, seed: 0 });
        let cfg = VisionConfig::default(); // R1-6 is absent in the synthetic graph; that's fine
        let r = Retina::new(&c, &cfg, 32).unwrap();
        // 2,400 R7+R8 neurons over 1,024 pixels: everything is covered.
        assert_eq!(r.uncovered_pixels(), 0);
        for &(n, p) in &r.taps {
            let x = p as usize % 32;
            match c.neurons.side[n as usize] {
                Side::Left => assert!(x < 16),
                Side::Right => assert!(x >= 16),
                s => panic!("photoreceptor with side {s:?}"),
            }
        }
        let mut img = vec![0.0; 32 * 32];
        img[5 * 32 + 3] = 1.0; // a lit pixel on the left
        let mut ext = vec![0.0; c.n_neurons() * 2];
        r.apply(&img, &mut ext, 2, 1);
        let lit: Vec<usize> = (0..c.n_neurons()).filter(|&i| ext[i * 2 + 1] > 0.0).collect();
        assert!(!lit.is_empty());
        assert!(lit.iter().all(|&i| c.neurons.side[i] == Side::Left));
        assert!((0..c.n_neurons()).all(|i| ext[i * 2] == 0.0)); // brain 0 untouched
    }

    /// Column view: three R7 columns per eye along the front-back axis. The front column must
    /// land next to the image's centre line, the back one at its outer edge, each eye in its
    /// own half, and in colour R7 reads the blue channel.
    #[test]
    fn column_view_puts_the_front_of_each_eye_at_the_centre() {
        let c = synthetic(&SynthOptions { neurons: 30_000, fan_in: 0, seed: 0 });
        let r7 = c.select(&["R7".to_string()], None);
        let pick =
            |s: Side| r7.iter().copied().filter(|&n| c.neurons.side[n as usize] == s).take(3).collect::<Vec<_>>();
        let (left, right) = (pick(Side::Left), pick(Side::Right));
        let dir = std::env::temp_dir().join(format!("flyplay-colview-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut csv = String::from("root_id,hemisphere,type,column_id,x,y\n");
        for (h, ns) in [("left", &left), ("right", &right)] {
            for (k, &n) in ns.iter().enumerate() {
                // x = 0, 1, 2 toward the front; y = 0, 1, 0.
                csv += &format!("{},{h},R7,{k},{k},{}\n", c.neurons.root_id[n as usize], k % 2);
            }
        }
        let path = dir.join("cols.csv");
        std::fs::write(&path, csv).unwrap();
        let cfg = VisionConfig {
            input_types: vec!["R7".into()],
            columns: vec![path],
            image: [8, 4, 3],
            colour: true,
            ..Default::default()
        };
        // 8 x 4 x 3 = 96 values do not fill a 9 x 9 frame.
        assert!(Retina::new(&c, &cfg, 9).is_err());
        // 8 x 6 x 3 = 144 = 12 x 12.
        let cfg = VisionConfig { image: [8, 6, 3], ..cfg };
        let r = Retina::new(&c, &cfg, 12).unwrap();
        let at = |n: u32| {
            let i = r.taps.iter().position(|t| t.0 == n).unwrap();
            let p = r.taps[i].1 as usize / 3;
            (p % 8, p / 8, r.mix[i])
        };
        assert_eq!(at(left[0]).0, 0); // back of the left eye: outer left edge
        assert_eq!(at(left[2]).0, 3); // front: just left of the centre line
        assert_eq!(at(right[2]).0, 4); // front of the right eye: just right of it
        assert_eq!(at(right[0]).0, 7);
        assert_eq!(at(left[1]).1, 0); // the higher column is at the top
        assert_eq!(at(left[0]).1, 5);
        assert_eq!(at(left[0]).2, [0.0, 0.0, 1.0]);
        let mut img = vec![0.0; 144];
        let p = r.taps[r.taps.iter().position(|t| t.0 == left[2]).unwrap()].1 as usize;
        img[p + 2] = 1.0; // blue at the left eye's front column
        img[p + 1] = 0.5; // green there is not read by R7
        let mut ext = vec![0.0; c.n_neurons()];
        r.apply(&img, &mut ext, 1, 0);
        assert_eq!(ext[left[2] as usize], 1.0);
        assert_eq!(ext.iter().filter(|&&v| v != 0.0).count(), 1);
        std::fs::remove_dir_all(dir).ok();
    }

    /// Look-ahead cue: two bearings of two bins in the last four bytes of a 6 x 6 frame behind an
    /// 8 x 4 grey column view. Left-side cells read each bearing's left bin, right-side cells its
    /// right bin, and `blank_image` leaves only the cue.
    #[test]
    fn cue_reads_the_frame_tail_by_side() {
        let c = synthetic(&SynthOptions { neurons: 30_000, fan_in: 0, seed: 0 });
        let r7 = c.select(&["R7".to_string()], None);
        let dir = std::env::temp_dir().join(format!("flyplay-cue-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut csv = String::from("root_id,hemisphere,type,column_id,x,y\n");
        for (k, &n) in r7.iter().take(40).enumerate() {
            let h = if c.neurons.side[n as usize] == Side::Left { "left" } else { "right" };
            csv += &format!("{},{h},R7,{k},{},{}\n", c.neurons.root_id[n as usize], k % 4, k % 3);
        }
        let path = dir.join("cols.csv");
        std::fs::write(&path, csv).unwrap();
        let cue = CueConfig { bins: 2, types: vec![vec!["R8".into()], vec!["LC".into()]], scale: 0.5 };
        let cfg = VisionConfig {
            input_types: vec!["R7".into()],
            columns: vec![path],
            image: [8, 4, 1],
            cue: Some(cue.clone()),
            ..Default::default()
        };
        // 32 image values + 4 cue bytes = 36 = 6 x 6; a 5 x 5 frame has no room.
        assert!(Retina::new(&c, &cfg, 5).is_err());
        let r = Retina::new(&c, &cfg, 6).unwrap();
        assert!(!r.taps.is_empty());
        assert!(r.taps.iter().all(|&(_, p)| p < 32), "the image never reads the cue bytes");
        let r8 = c.select(&["R8".to_string()], None);
        let lc = c.select(&["LC".to_string()], None);
        assert_eq!(r.cue_taps.len(), r8.len() + lc.len());
        for &(n, p) in &r.cue_taps {
            let left = c.neurons.side[n as usize] == Side::Left;
            let near = r8.contains(&n);
            let want = 32 + 2 * (!near as u32) + (!left as u32);
            assert_eq!(p, want, "neuron {n}");
        }
        let mut img = vec![0.0; 36];
        img[33] = 1.0; // near bearing, right bin
        let mut ext = vec![0.0; c.n_neurons()];
        r.apply(&img, &mut ext, 1, 0);
        let lit: Vec<usize> = (0..c.n_neurons()).filter(|&i| ext[i] > 0.0).collect();
        assert!(!lit.is_empty() && lit.iter().all(|&i| c.neurons.side[i] == Side::Right && ext[i] == 0.5));
        let blank = Retina::new(&c, &VisionConfig { blank_image: true, ..cfg.clone() }, 6).unwrap();
        assert!(blank.taps.is_empty() && blank.cue_taps.len() == r.cue_taps.len());
        // A cell can't carry both bearings.
        let same = CueConfig { types: vec![vec!["R8".into()], vec!["R8".into()]], ..cue.clone() };
        assert!(Retina::new(&c, &VisionConfig { cue: Some(same), ..cfg.clone() }, 6).is_err());
        // The cue needs the column view.
        let square = VisionConfig { cue: Some(cue), ..Default::default() };
        assert!(Retina::new(&c, &square, 32).is_err());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn missing_input_types_is_an_error() {
        let c = synthetic(&SynthOptions { neurons: 2000, fan_in: 0, seed: 0 });
        let cfg = VisionConfig { input_types: vec!["nope".into()], ..Default::default() };
        assert!(Retina::new(&c, &cfg, 32).is_err());
    }
}
