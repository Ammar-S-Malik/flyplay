//! Doom as an [`Env`]: ViZDoom games run in Python worker processes
//! (`python/doom/worker.py`), driven over pipes.
//!
//! Each game runs in its own worker process. A step writes one command to every worker
//! and then reads every reply, so the workers' games advance in parallel.
//! Messages are small: one byte per turn out, and per game a reward, a flag
//! byte and the 32 × 32 grey image back.

use std::io::{BufReader, BufWriter, Read, Write};
use std::ops::Range;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use flyplay_brain::Turn;
use flyplay_train::{Env, GameSummary, Outcome};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DoomConfig {
    /// Python with ViZDoom installed (the `python/` uv project's environment).
    pub python: PathBuf,
    pub worker: PathBuf,
    /// A ViZDoom scenario name, such as `health_gathering` or `defend_the_center`.
    pub scenario: String,
    /// Game tics per decision.
    pub skip: u32,
    /// Side of the fly's square image.
    pub side: usize,
    /// Every turn also moves forward, so the fly walks unless told otherwise.
    pub forward: bool,
    /// Flip images left to right: a control for whether steering follows what the fly sees.
    pub mirror: bool,
    /// Proportional turning when above 0: degrees per tic at full turn strength (Doom's
    /// own fast turn is about 3.5). Needs a proportional readout. `0` uses the plain
    /// turn buttons, which also accelerate while held.
    pub turn_degrees: f32,
    /// Render resolution, such as `160x120` (training) or `640x480` (demos). The fly's image is
    /// always squashed to `side` × `side` grey.
    pub resolution: String,
    /// Render in colour; the fly still sees grey (BT.709 luminance).
    pub color: bool,
    /// Show the game window.
    pub visible: bool,
    /// Run at Doom's own speed, 35 tics per second, for watching.
    pub realtime: bool,
    /// Record game 0 into this folder (game.mp4, tics.csv, eye.bin) for `flyplay watch`.
    #[serde(skip)]
    pub record: Option<PathBuf>,
}

impl Default for DoomConfig {
    fn default() -> Self {
        let python = if cfg!(windows) { "python/.venv/Scripts/python.exe" } else { "python/.venv/bin/python" };
        DoomConfig {
            python: python.into(),
            worker: "python/doom/worker.py".into(),
            scenario: "health_gathering".into(),
            skip: 4,
            side: 32,
            forward: true,
            mirror: false,
            turn_degrees: 0.0,
            resolution: "160x120".into(),
            color: false,
            visible: false,
            realtime: false,
            record: None,
        }
    }
}

const READY: &[u8; 8] = b"FLYDOOM1";
const PICKED_UP: u8 = 1;
const DIED: u8 = 2;
const OVER: u8 = 4;

struct Worker {
    child: Child,
    tx: BufWriter<ChildStdin>,
    rx: BufReader<ChildStdout>,
    games: Range<usize>,
}

pub struct DoomEnv {
    pub cfg: DoomConfig,
    workers: Vec<Worker>,
    /// Latest image per game, `side²` bytes each.
    images: Vec<u8>,
    done: Vec<bool>,
    summaries: Vec<GameSummary>,
}

impl DoomEnv {
    /// Start workers for `n` games. Call [`Env::reset_all`] before playing.
    pub fn new(cfg: &DoomConfig, n: usize) -> Result<DoomEnv> {
        ensure!(n > 0, "need at least one game");
        ensure!(
            cfg.python.exists(),
            "no Python at {}: run `uv sync` in python/ (see docs/notes/2026-12-09-doom-speed.md)",
            cfg.python.display()
        );
        ensure!(cfg.worker.exists(), "no worker script at {}", cfg.worker.display());
        // One process per game: several ViZDoom games in one process slow each other
        // down about 100-fold (34 against 3,757 decisions per second, measured with 8).
        let w = n;
        let mut workers = Vec::with_capacity(w);
        for k in 0..w {
            let games = k * n / w..(k + 1) * n / w;
            let mut child = Command::new(&cfg.python)
                .arg(&cfg.worker)
                .args(["--scenario", &cfg.scenario])
                .args(["--games", &games.len().to_string()])
                .args(["--skip", &cfg.skip.to_string()])
                .args(["--side", &cfg.side.to_string()])
                .args(cfg.forward.then_some("--forward"))
                .args(cfg.mirror.then_some("--mirror"))
                .args(["--res", &cfg.resolution])
                .args(["--turn-degrees", &cfg.turn_degrees.to_string()])
                .args(cfg.color.then_some("--color"))
                .args(cfg.visible.then_some("--visible"))
                .args(cfg.realtime.then_some("--realtime"))
                .args(
                    cfg.record
                        .iter()
                        .filter(|_| k == 0)
                        .flat_map(|p| [std::ffi::OsStr::new("--record"), p.as_os_str()]),
                )
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .with_context(|| format!("starting {} {}", cfg.python.display(), cfg.worker.display()))?;
            let tx = BufWriter::new(child.stdin.take().unwrap());
            let rx = BufReader::new(child.stdout.take().unwrap());
            workers.push(Worker { child, tx, rx, games });
        }
        for wk in &mut workers {
            let mut hello = [0u8; 8];
            wk.rx.read_exact(&mut hello).context("Doom worker exited during start-up (its error is above)")?;
            if &hello != READY {
                bail!("Doom worker sent {hello:?} instead of its ready message");
            }
        }
        Ok(DoomEnv {
            cfg: cfg.clone(),
            workers,
            images: vec![0; n * cfg.side * cfg.side],
            done: vec![true; n],
            summaries: vec![GameSummary::default(); n],
        })
    }

    fn worker_of(&self, b: usize) -> usize {
        self.workers.iter().position(|w| w.games.contains(&b)).expect("game index out of range")
    }

    /// Read one record for game `b`; returns its reward and flags and stores its image.
    fn read_record(&mut self, k: usize, b: usize) -> (f32, u8) {
        let px = self.cfg.side * self.cfg.side;
        let mut head = [0u8; 5];
        let rx = &mut self.workers[k].rx;
        rx.read_exact(&mut head).expect("Doom worker stopped (its error is above)");
        rx.read_exact(&mut self.images[b * px..(b + 1) * px]).expect("Doom worker stopped (its error is above)");
        (f32::from_le_bytes(head[..4].try_into().unwrap()), head[4])
    }

    fn send(&mut self, k: usize, bytes: &[u8]) {
        let tx = &mut self.workers[k].tx;
        tx.write_all(bytes).and_then(|_| tx.flush()).expect("Doom worker stopped (its error is above)");
    }
}

impl Env for DoomEnv {
    fn batch(&self) -> usize {
        self.done.len()
    }

    fn image_side(&self) -> usize {
        self.cfg.side
    }

    fn reset_all(&mut self, seed: u64) {
        let seeds: Vec<u64> = (0..self.batch() as u64).map(|b| seed.wrapping_add(b)).collect();
        self.reset_each(&seeds);
    }

    fn reset_each(&mut self, seeds: &[u64]) {
        assert_eq!(seeds.len(), self.batch());
        // Send every reset first, then read the replies, so workers start episodes in parallel.
        for k in 0..self.workers.len() {
            let games = self.workers[k].games.clone();
            let mut msg = Vec::with_capacity(13 * games.len());
            for (i, b) in games.enumerate() {
                msg.push(b'R');
                msg.extend((i as u32).to_le_bytes());
                msg.extend(seeds[b].to_le_bytes());
            }
            self.send(k, &msg);
        }
        for k in 0..self.workers.len() {
            for b in self.workers[k].games.clone() {
                self.read_record(k, b);
                self.done[b] = false;
                self.summaries[b] = GameSummary::default();
            }
        }
    }

    fn reset(&mut self, b: usize, seed: u64) {
        let k = self.worker_of(b);
        let i = (b - self.workers[k].games.start) as u32;
        let mut msg = vec![b'R'];
        msg.extend(i.to_le_bytes());
        msg.extend(seed.to_le_bytes());
        self.send(k, &msg);
        self.read_record(k, b);
        self.done[b] = false;
        self.summaries[b] = GameSummary::default();
    }

    fn done(&self, b: usize) -> bool {
        self.done[b]
    }

    fn render(&self, b: usize, out: &mut [f32]) {
        let px = self.cfg.side * self.cfg.side;
        for (o, &v) in out.iter_mut().zip(&self.images[b * px..(b + 1) * px]) {
            *o = v as f32 / 255.0;
        }
    }

    fn step(&mut self, turns: &[Turn], out: &mut Vec<Outcome>) {
        assert_eq!(turns.len(), self.batch());
        for k in 0..self.workers.len() {
            let games = self.workers[k].games.clone();
            let mut msg = Vec::with_capacity(1 + games.len());
            msg.push(b'S');
            msg.extend(turns[games].iter().map(|&t| t as u8));
            self.send(k, &msg);
        }
        out.clear();
        for k in 0..self.workers.len() {
            for b in self.workers[k].games.clone() {
                let live = !self.done[b];
                let (reward, flags) = self.read_record(k, b);
                let o = Outcome {
                    reward,
                    got_food: flags & PICKED_UP != 0,
                    died: live && flags & DIED != 0,
                    done: flags & OVER != 0,
                    punished: false,
                };
                if live {
                    let s = &mut self.summaries[b];
                    s.ticks += 1;
                    s.reward += reward;
                    s.food += o.got_food as u32;
                }
                self.done[b] = o.done;
                out.push(o);
            }
        }
    }

    fn summary(&self, b: usize) -> GameSummary {
        self.summaries[b]
    }
}

impl Drop for DoomEnv {
    fn drop(&mut self) {
        for w in &mut self.workers {
            let _ = w.tx.write_all(b"Q").and_then(|_| w.tx.flush());
        }
        for w in &mut self.workers {
            if w.child.wait().is_err() {
                let _ = w.child.kill();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worker needs the `python/` environment; skip where it isn't installed (as in CI).
    fn cfg() -> Option<DoomConfig> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let d = DoomConfig::default();
        let c = DoomConfig { python: root.join(&d.python), worker: root.join(&d.worker), ..d };
        if c.python.exists() {
            Some(c)
        } else {
            eprintln!("skipping: no ViZDoom environment at {}", c.python.display());
            None
        }
    }

    fn play(env: &mut DoomEnv, seed: u64, ticks: usize) -> (Vec<u8>, Vec<Outcome>) {
        env.reset_all(seed);
        let mut all = vec![];
        let mut out = vec![];
        for t in 0..ticks {
            let turns: Vec<Turn> = (0..env.batch()).map(|b| ((t + b) % 3) as Turn - 1).collect();
            env.step(&turns, &mut out);
            all.extend(out.iter().copied());
        }
        (env.images.clone(), all)
    }

    #[test]
    fn doom_env_steps_and_is_reproducible() {
        let Some(cfg) = cfg() else { return };
        let mut env = DoomEnv::new(&cfg, 3).unwrap();
        assert_eq!(env.batch(), 3);
        let (img_a, out_a) = play(&mut env, 5, 40);
        let (img_b, out_b) = play(&mut env, 5, 40);
        assert_eq!(out_a, out_b, "same seed and turns must give the same game");
        assert_eq!(img_a, img_b);
        assert!(img_a.iter().any(|&v| v > 0), "images should not be blank");
        assert!(out_a.iter().all(|o| o.reward > 0.0 || o.done), "health gathering pays for staying alive");
        assert_eq!(env.summary(0).ticks, 40);

        let (_, out_c) = play(&mut env, 6, 40);
        assert_ne!(out_a, out_c, "a different seed should give a different game");

        let mut img = vec![0.0; 32 * 32];
        env.render(1, &mut img);
        assert!(img.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use std::time::Instant;

    /// Time one decision when stepped back to back and after a pause, as when a brain thinks
    /// between steps: `PAUSE_MS=25 cargo test --release -p flyplay-doom round_trip -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn round_trip_time() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let d = DoomConfig::default();
        let cfg = DoomConfig { python: root.join(&d.python), worker: root.join(&d.worker), ..d };
        let mut env = DoomEnv::new(&cfg, 1).unwrap();
        env.reset_all(1);
        let mut out = vec![];
        let mut n = 0;
        let pause: u64 = std::env::var("PAUSE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let mut busy = std::time::Duration::ZERO;
        while n < 100 && !env.done(0) {
            std::thread::sleep(std::time::Duration::from_millis(pause));
            let s = Instant::now();
            env.step(&[0], &mut out);
            busy += s.elapsed();
            n += 1;
        }
        eprintln!("pause {pause} ms: {n} steps, {:.2} ms each", busy.as_secs_f64() * 1000.0 / n as f64);
    }
}
