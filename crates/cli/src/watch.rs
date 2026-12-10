//! `watch`: see the fly play Doom, live in a window and/or recorded to a video.
//!
//! The game renders in colour at 640 × 480; the fly still gets the same 32 × 32
//! grey image it was trained on. `--live` opens the game window at Doom's own
//! speed. `--record <folder>` saves each episode and builds an MP4 with the
//! fly's eye view, its steering signal, health and medkits
//! (`python/doom/compose.py`).

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use anyhow::{bail, ensure, Context, Result};
use flyplay_doom::DoomEnv;
use flyplay_train::play_brain_seeds;

use crate::config::Config;
use crate::play::{build_agent, check_steering, set_gains};

pub struct WatchArgs<'a> {
    pub graph: Option<&'a Path>,
    pub gains: Option<&'a Path>,
    pub seed: u64,
    pub episodes: u64,
    pub live: bool,
    pub record: Option<&'a Path>,
    pub label: Option<&'a str>,
}

pub fn watch(cfg: &Config, a: &WatchArgs) -> Result<()> {
    let Some(base) = &cfg.doom else { bail!("watch needs a [doom] section in the config") };
    ensure!(a.live || a.record.is_some(), "give --live, --record <folder>, or both");
    check_steering(cfg)?;
    let mut agent = build_agent(cfg, 1, a.graph)?;
    if let Some(p) = a.gains {
        set_gains(&mut agent, cfg, a.graph, p)?;
    }
    let label = a.label.map(str::to_string).unwrap_or_else(|| match a.gains {
        Some(_) => "Trained (Stage A)".into(),
        None => "Untrained".into(),
    });

    for seed in a.seed..a.seed + a.episodes {
        let mut d = base.clone();
        d.resolution = "640x480".into();
        d.color = true;
        d.visible = a.live;
        d.realtime = a.live;
        let folder = a.record.map(|r| r.join(format!("seed-{seed}")));
        if let Some(f) = &folder {
            std::fs::create_dir_all(f).with_context(|| format!("creating {}", f.display()))?;
            d.record = Some(f.join("raw"));
        }
        let mut brain_csv = String::from("decision,signal,turn\n");
        let eps = {
            let mut env = DoomEnv::new(&d, 1)?;
            play_brain_seeds(&mut agent, &mut env, &[seed], cfg.run.max_ticks, |p| {
                let _ = writeln!(brain_csv, "{},{},{}", p.tick, p.steering_signal, p.turn);
            })
            // The worker finishes its recording when the env is dropped here.
        };
        let e = eps[0];
        let survived = !e.died;
        let summary = format!(
            "{label}, episode seed {seed}: {} medkits, {} decisions ({:.0} s){}",
            e.food,
            e.ticks,
            e.ticks as f32 * d.skip as f32 / 35.0,
            if survived { ", survived to the end" } else { "" }
        );
        println!("{summary}");

        if let Some(f) = folder {
            let raw = f.join("raw");
            std::fs::write(raw.join("brain.csv"), &brain_csv)?;
            let slug: String = label
                .to_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect::<Vec<_>>()
                .join("-");
            let out = f.join(format!("{slug}.mp4"));
            let compose = base.worker.with_file_name("compose.py");
            let caption =
                format!("{label} · seed {seed} · {} medkits{}", e.food, if survived { " · survived" } else { "" });
            let status = Command::new(&base.python)
                .arg(&compose)
                .arg(&raw)
                .arg("--out")
                .arg(&out)
                .args(["--caption", &caption])
                .args(["--threshold", &cfg.readout.threshold.to_string()])
                .args(["--side", &d.side.to_string()])
                .status()
                .with_context(|| format!("running {}", compose.display()))?;
            ensure!(status.success(), "compose.py failed (its error is above)");
        }
    }
    Ok(())
}
