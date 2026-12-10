//! `watch`: see the fly play Doom, live in a window and/or recorded to a video, or race
//! SuperTuxKart, recorded and then replayed at high detail.
//!
//! SuperTuxKart: the fly races at its usual low detail and the worker records the episode;
//! `python/stk/replay.py` then reruns the same race at 1080p and high detail with the same
//! steering, checking the kart's position at every decision, and adds the fly's eye view.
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
use flyplay_stk::{StkConfig, StkEnv};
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

fn label_of(a: &WatchArgs) -> String {
    a.label.map(str::to_string).unwrap_or_else(|| match a.gains {
        Some(_) => "Trained (Stage A)".into(),
        None => "Untrained".into(),
    })
}

fn slug(label: &str) -> String {
    label
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

pub fn watch(cfg: &Config, a: &WatchArgs) -> Result<()> {
    if let Some(s) = &cfg.stk {
        return watch_stk(cfg, s, a);
    }
    let Some(base) = &cfg.doom else { bail!("watch needs a [doom] or [stk] section in the config") };
    ensure!(a.live || a.record.is_some(), "give --live, --record <folder>, or both");
    check_steering(cfg)?;
    let mut agent = build_agent(cfg, 1, a.graph)?;
    if let Some(p) = a.gains {
        set_gains(&mut agent, cfg, a.graph, p)?;
    }
    let label = label_of(a);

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
            let out = f.join(format!("{}.mp4", slug(&label)));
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

/// Race one SuperTuxKart episode per seed, record it, and replay it at high detail into an MP4.
fn watch_stk(cfg: &Config, base: &StkConfig, a: &WatchArgs) -> Result<()> {
    ensure!(!a.live, "--live is Doom only; SuperTuxKart episodes are recorded and replayed (--record <folder>)");
    let Some(record) = a.record else { bail!("give --record <folder>") };
    let mut agent = build_agent(cfg, 1, a.graph)?;
    if let Some(p) = a.gains {
        set_gains(&mut agent, cfg, a.graph, p)?;
    }
    let label = label_of(a);
    let replay = base.worker.with_file_name("replay.py");
    for seed in a.seed..a.seed + a.episodes {
        let folder = record.join(format!("seed-{seed}"));
        let raw = folder.join("raw");
        std::fs::create_dir_all(&raw).with_context(|| format!("creating {}", raw.display()))?;
        let s = StkConfig { proportional: cfg.readout.proportional > 0.0, record: Some(raw.clone()), ..base.clone() };
        let track = &s.tracks[(seed % s.tracks.len() as u64) as usize];
        let mut brain_csv = String::from("decision,signal,turn\n");
        let eps = {
            let mut env = StkEnv::new(&s, 1)?;
            play_brain_seeds(&mut agent, &mut env, &[seed], cfg.run.max_ticks, |p| {
                let _ = writeln!(brain_csv, "{},{},{}", p.tick, p.steering_signal, p.turn);
            })
            // The worker saves its recording when the env is dropped here.
        };
        std::fs::write(raw.join("brain.csv"), &brain_csv)?;
        let e = eps[0];
        println!(
            "{label}, {track}, episode seed {seed}: {} m, {} decisions ({:.0} s)",
            e.food,
            e.ticks,
            e.ticks as f32 * s.step
        );
        let out = folder.join(format!("{}-{track}.mp4", slug(&label)));
        let mirrored = if s.mirror { " · mirrored" } else { "" };
        let caption = format!("{label} fly · {track}{mirrored}");
        let status = Command::new(&s.python)
            .arg(&replay)
            .arg(&raw)
            .arg("--out")
            .arg(&out)
            .args(["--caption", &caption])
            .status()
            .with_context(|| format!("running {}", replay.display()))?;
        ensure!(status.success(), "replay.py failed (its error is above)");
    }
    Ok(())
}
