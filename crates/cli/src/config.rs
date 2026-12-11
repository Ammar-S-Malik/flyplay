//! One TOML file per experiment condition. Every section is optional and
//! falls back to the defaults in its crate.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use flyplay_body::BodyConfig;
use flyplay_brain::{BrainConfig, ReadoutConfig};
use flyplay_doom::DoomConfig;
use flyplay_snake::{GameConfig, View, TRAIN_LAYOUTS};
use flyplay_stk::StkConfig;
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
    /// Race SuperTuxKart (through pystk2) instead of Snake. `game` and `view` are then unused.
    pub stk: Option<StkConfig>,
    /// Drive a simulated fly body (FlyGym) instead of a game.
    pub body: Option<BodyConfig>,
    /// The body's compound eyes mapped onto FlyWire photoreceptors.
    pub eye: EyeConfig,
    /// Stage A evolution strategies (`flyplay evolve`).
    pub es: EsConfig,
    /// Stage B: dopamine-gated Kenyon cell → MBON plasticity (`flyplay learn`).
    pub plasticity: Option<flyplay_brain::PlasticityConfig>,
    /// The body's target input: the biggest pillar or medkit in sight drives these visual
    /// cell types on its side, as Doodle Fly and similar demos do, instead of relying on the
    /// compound eye alone. An engineered input, not trained.
    pub target: Option<TargetConfig>,
    /// An engineered obstacle input: a wall close ahead drives these cell types on both
    /// sides, stronger the closer it is. Turns on the body's `wall_sense`.
    pub obstacle: Option<ObstacleConfig>,
    /// Backing up: when these cell types (MDN) rise above their level at the end of the
    /// warm-up, both drives go negative and the fly walks backward.
    pub backing: Option<BackingConfig>,
    pub run: RunConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ObstacleConfig {
    pub types: Vec<String>,
    /// Input at full strength.
    pub amp: f32,
    /// The input starts when a wall is this close ahead, mm...
    pub near: f32,
    /// ...and is at full strength this close.
    pub full: f32,
}

impl Default for ObstacleConfig {
    fn default() -> Self {
        ObstacleConfig { types: vec!["LC16".into()], amp: 0.3, near: 4.0, full: 0.5 }
    }
}

impl ObstacleConfig {
    /// Input to both sides for a wall `dist` mm ahead.
    pub fn drive(&self, dist: f32) -> f32 {
        self.amp * ((self.near - dist) / (self.near - self.full)).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BackingConfig {
    pub types: Vec<String>,
    /// Rise in mean rate above the warm-up level at which backing starts...
    pub threshold: f32,
    /// ...and this much further rise gives full backing.
    pub full: f32,
    /// Both drives at full backing (FlyGym walks backward below 0; its minimum is −0.5).
    pub drive: f32,
}

impl Default for BackingConfig {
    fn default() -> Self {
        BackingConfig { types: vec!["MDN".into()], threshold: 0.001, full: 0.005, drive: -0.5 }
    }
}

impl BackingConfig {
    /// How much to back up, 0 to 1, for a rise `rise` above the warm-up level.
    pub fn amount(&self, rise: f32) -> f32 {
        ((rise - self.threshold) / self.full).clamp(0.0, 1.0)
    }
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
    let mut cfg: Config = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    if let Some(cue) = &cfg.vision.cue {
        // The worker sends two bearings (python/stk/game.py, cue_bearings).
        anyhow::ensure!(cue.types.len() == 2, "vision.cue.types needs two lists of cell types: near, then far");
        if let Some(s) = &mut cfg.stk {
            s.cue = cue.bins;
        }
    }
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_drives_the_side_it_is_on() {
        let t = TargetConfig::default();
        assert_eq!(t.drive(30.0, 0.0), [0.0, 0.0], "nothing in sight");
        assert_eq!(t.drive(30.0, 10.0), [0.3, 0.0], "left, full size");
        assert_eq!(t.drive(-30.0, 5.0), [0.0, 0.15], "right, half size");
        assert_eq!(t.drive(1.0, 20.0), [0.15, 0.15], "ahead: both halves");
    }

    #[test]
    fn obstacle_and_backing_ramp() {
        let o = ObstacleConfig { near: 3.0, full: 1.0, amp: 0.4, ..Default::default() };
        assert_eq!(o.drive(5.0), 0.0);
        assert!((o.drive(2.0) - 0.2).abs() < 1e-6);
        assert_eq!(o.drive(0.0), 0.4);
        let k = BackingConfig { threshold: 0.001, full: 0.002, ..Default::default() };
        assert_eq!(k.amount(0.0005), 0.0);
        assert!((k.amount(0.002) - 0.5).abs() < 1e-6);
        assert_eq!(k.amount(1.0), 1.0);
    }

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
