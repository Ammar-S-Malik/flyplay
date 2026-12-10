//! One TOML file per experiment condition. Every section is optional and
//! falls back to the defaults in its crate.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use flyplay_body::BodyConfig;
use flyplay_brain::{BrainConfig, ReadoutConfig};
use flyplay_doom::DoomConfig;
use flyplay_snake::{GameConfig, View, TRAIN_LAYOUTS};
use flyplay_train::es::EsConfig;
use flyplay_vision::compound::EyeConfig;
use flyplay_vision::VisionConfig;
use serde::Deserialize;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub graph: GraphConfig,
    pub brain: BrainConfig,
    pub vision: VisionConfig,
    pub readout: ReadoutConfig,
    pub game: GameConfig,
    pub view: View,
    /// Play Doom (through ViZDoom) instead of Snake. `game` and `view` are then unused.
    pub doom: Option<DoomConfig>,
    /// Drive a simulated fly body (FlyGym) instead of a game.
    pub body: Option<BodyConfig>,
    /// The body's compound eyes mapped onto FlyWire photoreceptors.
    pub eye: EyeConfig,
    /// Stage A evolution strategies (`flyplay evolve`).
    pub es: EsConfig,
    /// The body's target input: the biggest pillar or medkit in sight drives these visual
    /// cell types on its side, as Doodle Fly and similar demos do, instead of relying on the
    /// compound eye alone. An engineered input, not trained.
    pub target: Option<TargetConfig>,
    pub run: RunConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TargetConfig {
    /// Cell types driven on the target's side (the side its bearing is on).
    pub types: Vec<String>,
    /// Input at full strength.
    pub amp: f32,
    /// Angular radius, degrees, at which the input reaches full strength; smaller (farther)
    /// targets drive in proportion.
    pub full_size: f32,
    /// Within this many degrees of straight ahead, both sides get half the input.
    pub ahead: f32,
}

impl Default for TargetConfig {
    fn default() -> Self {
        TargetConfig { types: vec!["LC10a".into(), "LC10d".into()], amp: 0.3, full_size: 10.0, ahead: 3.0 }
    }
}

impl TargetConfig {
    /// Input to the left-side and right-side neurons for a target at `bearing` (degrees, + left)
    /// with angular radius `size` (0: none).
    pub fn drive(&self, bearing: f32, size: f32) -> [f32; 2] {
        if size <= 0.0 {
            return [0.0, 0.0];
        }
        let a = self.amp * (size / self.full_size).min(1.0);
        if bearing.abs() <= self.ahead {
            [a / 2.0, a / 2.0]
        } else if bearing > 0.0 {
            [a, 0.0]
        } else {
            [0.0, a]
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GraphConfig {
    pub path: PathBuf,
    /// Cell types to silence, for lesion conditions.
    pub lesion_types: Vec<String>,
}

impl Default for GraphConfig {
    fn default() -> Self {
        GraphConfig { path: "data/flywire.bin".into(), lesion_types: vec![] }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RunConfig {
    /// Games played at once (one brain each).
    pub batch: usize,
    pub max_ticks: u32,
    pub seed: u64,
    pub layouts: Vec<u32>,
}

impl Default for RunConfig {
    fn default() -> Self {
        RunConfig { batch: 16, max_ticks: 500, seed: 0, layouts: TRAIN_LAYOUTS.collect() }
    }
}

pub fn load(path: &Path) -> Result<Config> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_configs_parse() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let mut n = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "toml") {
                load(&p).unwrap();
                n += 1;
            }
        }
        assert!(n > 0);
    }

    #[test]
    fn unknown_keys_are_rejected() {
        assert!(toml::from_str::<Config>("[brain]\ngian = 2.0\n").is_err());
    }
}
