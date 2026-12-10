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

pub mod compound;

use flyplay_connectome::{Connectome, Side};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionConfig {
    /// Cell types that receive the image.
    pub input_types: Vec<String>,
    /// Input current for a pixel of brightness 1.
    pub input_scale: f32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        VisionConfig { input_types: vec!["R7".into(), "R8".into(), "R1-6".into()], input_scale: 1.0 }
    }
}

pub struct Retina {
    /// `(neuron, pixel)`: the neuron's input is that pixel's brightness.
    pub taps: Vec<(u32, u32)>,
    pub size: usize,
    pub scale: f32,
}

impl Retina {
    pub fn new(c: &Connectome, cfg: &VisionConfig, size: usize) -> anyhow::Result<Retina> {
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
        Ok(Retina { taps, size, scale: cfg.input_scale })
    }

    /// Set the input current of brain `b` from one image (`size * size`, row-major).
    /// `ext` uses the brain's `[neuron * batch + b]` layout.
    pub fn apply(&self, image: &[f32], ext: &mut [f32], batch: usize, b: usize) {
        debug_assert_eq!(image.len(), self.size * self.size);
        for &(n, p) in &self.taps {
            ext[n as usize * batch + b] = self.scale * image[p as usize];
        }
    }

    /// Pixels no photoreceptor looks at (non-zero when there are fewer neurons than pixels).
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

    #[test]
    fn missing_input_types_is_an_error() {
        let c = synthetic(&SynthOptions { neurons: 2000, fan_in: 0, seed: 0 });
        let cfg = VisionConfig { input_types: vec!["nope".into()], ..Default::default() };
        assert!(Retina::new(&c, &cfg, 32).is_err());
    }
}
