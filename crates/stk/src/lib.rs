//! SuperTuxKart as an [`Env`]: solo races through pystk2 run in Python worker processes
//! (`python/stk/worker.py`), driven over pipes.
//!
//! One race per worker process (pystk2 initialises once per process). A step writes one
//! steering value to every worker and then reads every reply, so the races advance in
//! parallel. Per game, a reward (metres of new progress), a flag byte and the 32 × 32 grey
//! image come back.
//!
//! The score is progress along the track: [`GameSummary::food`] is the whole metres of new
//! progress, so `play`, `evolve` and the controls work unchanged.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use flyplay_brain::{Turn, FULL_TURN};
use flyplay_train::{Env, GameSummary, Outcome};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StkConfig {
    /// Python with pystk2 installed (the `python/` uv project's environment).
    pub python: PathBuf,
    pub worker: PathBuf,
    /// Training tracks; a game on seed `s` races `tracks[s % len]`.
    pub tracks: Vec<String>,
    /// Held-out tracks, never trained on: `flyplay play --held-out` races these instead.
    pub held_out: Vec<String>,
    /// Game seconds per decision.
    pub step: f32,
    /// Render size, such as `128x96`. The fly's image is squashed to `side` × `side` grey,
    /// unless `view` is set.
    pub size: String,
    /// The fly's frame is `side` × `side` values.
    pub side: usize,
    /// Column-view frame (`rgbWxH` or `greyWxH`, filling the `side` × `side` values), for a
    /// vision config with `columns`. Empty: the square grey image.
    pub view: String,
    /// Flip images left to right: a control for whether steering follows what the fly sees.
    pub mirror: bool,
    /// Steering (0 to 1) for a plain left or right turn. Proportional turns (±127) scale
    /// up to full lock instead.
    pub steer: f32,
    /// Game seconds without new progress that end an episode (stuck, turned round, off the track).
    pub stall: f32,
    /// Decisions of seeded random steering after the countdown, so starts differ.
    pub jitter: u32,
    /// Accelerator held while the fly steers (the random start always uses full throttle).
    pub throttle: f32,
    /// Set from the readout: turns are proportional (±127) rather than plain (±1).
    #[serde(skip)]
    pub proportional: bool,
    /// Ask workers for the scripted expert's action with every record (imitation labels).
    #[serde(skip)]
    pub expert: bool,
    /// Share of decisions the expert takes over (DAgger's early rounds).
    #[serde(skip)]
    pub mix: f32,
    /// Look-ahead cue bins per bearing in the frame's tail (0: none). Set from `[vision.cue]`
    /// when the config loads.
    #[serde(skip)]
    pub cue: usize,
    /// Record game 0's latest episode into this folder (run.json, eye.bin) for
    /// `python/stk/replay.py`.
    #[serde(skip)]
    pub record: Option<PathBuf>,
}

impl Default for StkConfig {
    fn default() -> Self {
        let python = if cfg!(windows) { "python/.venv/Scripts/python.exe" } else { "python/.venv/bin/python" };
        StkConfig {
            python: python.into(),
            worker: "python/stk/worker.py".into(),
            tracks: vec!["lighthouse".into()],
            held_out: vec![],
            step: 0.1,
            size: "128x96".into(),
            side: 32,
            view: String::new(),
            mirror: false,
            steer: 0.5,
            stall: 5.0,
            jitter: 5,
            throttle: 1.0,
            proportional: false,
            expert: false,
            mix: 0.0,
            cue: 0,
            record: None,
        }
    }
}

impl StkConfig {
    /// The steering value (−1 left to 1 right) for a turn.
    pub fn steering(&self, t: Turn) -> f32 {
        if self.proportional {
            t as f32 / FULL_TURN as f32
        } else {
            t.signum() as f32 * self.steer
        }
    }
}

const READY: &[u8; 8] = b"FLYSTK01";
const PROGRESS: u8 = 1;
const OFF_ROAD: u8 = 2;
const OVER: u8 = 4;

struct Worker {
    child: Child,
    tx: BufWriter<ChildStdin>,
    rx: BufReader<ChildStdout>,
}

pub struct StkEnv {
    pub cfg: StkConfig,
    workers: Vec<Worker>,
    /// Latest image per game, `side²` bytes each.
    images: Vec<u8>,
    done: Vec<bool>,
    summaries: Vec<GameSummary>,
    /// With `expert`: per game, the expert's action for the current image, and the kart's speed.
    labels: Vec<Label>,
}

/// The scripted expert's action for the state a game's current image shows (python/stk/expert.py).
#[derive(Clone, Copy, Debug, Default)]
pub struct Label {
    pub steer: f32,
    pub accel: f32,
    pub brake: bool,
    pub speed: f32,
}

/// All three controls for one decision.
#[derive(Clone, Copy, Debug, Default)]
pub struct Controls {
    pub steer: f32,
    pub accel: f32,
    pub brake: bool,
}

impl StkEnv {
    /// Start one worker per game, for `n` games. Call [`Env::reset_all`] before playing.
    pub fn new(cfg: &StkConfig, n: usize) -> Result<StkEnv> {
        ensure!(n > 0, "need at least one game");
        ensure!(!cfg.tracks.is_empty(), "[stk] tracks is empty");
        ensure!(
            cfg.python.exists(),
            "no Python at {}: run `uv sync` in python/ (see python/stk/game.py for the Windows DLL pack)",
            cfg.python.display()
        );
        ensure!(cfg.worker.exists(), "no worker script at {}", cfg.worker.display());
        let mut workers = Vec::with_capacity(n);
        for b in 0..n {
            let mut child = Command::new(&cfg.python)
                .arg(&cfg.worker)
                .args(["--tracks", &cfg.tracks.join(",")])
                .args(["--step", &cfg.step.to_string()])
                .args(["--size", &cfg.size])
                .args(["--side", &cfg.side.to_string()])
                .args(["--view", &cfg.view])
                .args(["--stall", &cfg.stall.to_string()])
                .args(["--jitter", &cfg.jitter.to_string()])
                .args(["--throttle", &cfg.throttle.to_string()])
                .args(cfg.mirror.then_some("--mirror"))
                .args(cfg.expert.then_some("--expert"))
                .args(["--mix", &cfg.mix.to_string()])
                .args(["--cue", &cfg.cue.to_string()])
                .args(
                    cfg.record
                        .iter()
                        .filter(|_| b == 0)
                        .flat_map(|p| [std::ffi::OsStr::new("--record"), p.as_os_str()]),
                )
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .with_context(|| format!("starting {} {}", cfg.python.display(), cfg.worker.display()))?;
            let tx = BufWriter::new(child.stdin.take().unwrap());
            let rx = BufReader::new(child.stdout.take().unwrap());
            workers.push(Worker { child, tx, rx });
        }
        for wk in &mut workers {
            let mut hello = [0u8; 8];
            wk.rx.read_exact(&mut hello).context("SuperTuxKart worker exited during start-up (its error is above)")?;
            if &hello != READY {
                bail!("SuperTuxKart worker sent {hello:?} instead of its ready message");
            }
        }
        Ok(StkEnv {
            cfg: cfg.clone(),
            workers,
            images: vec![0; n * cfg.side * cfg.side],
            done: vec![true; n],
            summaries: vec![GameSummary::default(); n],
            labels: vec![Label::default(); n],
        })
    }

    /// Read game `b`'s record: its reward and flags, storing its image.
    fn read_record(&mut self, b: usize) -> (f32, u8) {
        let px = self.cfg.side * self.cfg.side;
        let mut head = [0u8; 5];
        let rx = &mut self.workers[b].rx;
        rx.read_exact(&mut head).expect("SuperTuxKart worker stopped (its error is above)");
        rx.read_exact(&mut self.images[b * px..(b + 1) * px])
            .expect("SuperTuxKart worker stopped (its error is above)");
        if self.cfg.expert {
            let mut l = [0u8; 13];
            rx.read_exact(&mut l).expect("SuperTuxKart worker stopped (its error is above)");
            let f = |o: usize| f32::from_le_bytes(l[o..o + 4].try_into().unwrap());
            self.labels[b] = Label { steer: f(0), accel: f(4), brake: l[8] != 0, speed: f(9) };
        }
        (f32::from_le_bytes(head[..4].try_into().unwrap()), head[4])
    }

    /// The expert's action for game `b`'s current image (needs `expert`).
    pub fn label(&self, b: usize) -> Label {
        self.labels[b]
    }

    /// Advance every game one decision with all three controls. Games already over ignore theirs.
    pub fn step_controls(&mut self, controls: &[Controls], out: &mut Vec<Outcome>) {
        assert_eq!(controls.len(), self.batch());
        for (b, c) in controls.iter().enumerate() {
            let mut msg = vec![b'A'];
            msg.extend(c.steer.to_le_bytes());
            msg.extend(c.accel.to_le_bytes());
            msg.push(c.brake as u8);
            self.send(b, &msg);
        }
        self.collect_step(out);
    }

    fn send(&mut self, b: usize, bytes: &[u8]) {
        let tx = &mut self.workers[b].tx;
        tx.write_all(bytes).and_then(|_| tx.flush()).expect("SuperTuxKart worker stopped (its error is above)");
    }

    fn send_reset(&mut self, b: usize, seed: u64) {
        let mut msg = vec![b'R'];
        msg.extend(seed.to_le_bytes());
        self.send(b, &msg);
    }

    fn finish_reset(&mut self, b: usize, seed: u64) {
        self.read_record(b);
        self.done[b] = false;
        let level = (seed % self.cfg.tracks.len() as u64) as u32;
        self.summaries[b] = GameSummary { level, ..GameSummary::default() };
    }
}

impl Env for StkEnv {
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
        // Send every reset first, then read the replies, so races start in parallel.
        for (b, &s) in seeds.iter().enumerate() {
            self.send_reset(b, s);
        }
        for (b, &s) in seeds.iter().enumerate() {
            self.finish_reset(b, s);
        }
    }

    fn reset(&mut self, b: usize, seed: u64) {
        self.send_reset(b, seed);
        self.finish_reset(b, seed);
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
        for (b, &t) in turns.iter().enumerate() {
            let mut msg = vec![b'S'];
            msg.extend(self.cfg.steering(t).to_le_bytes());
            self.send(b, &msg);
        }
        self.collect_step(out);
    }

    fn summary(&self, b: usize) -> GameSummary {
        self.summaries[b]
    }
}

impl StkEnv {
    fn collect_step(&mut self, out: &mut Vec<Outcome>) {
        out.clear();
        for b in 0..self.batch() {
            let live = !self.done[b];
            let (reward, flags) = self.read_record(b);
            let o = Outcome {
                reward,
                got_food: flags & PROGRESS != 0,
                died: false,
                done: flags & OVER != 0,
                punished: flags & OFF_ROAD != 0,
            };
            if live {
                let s = &mut self.summaries[b];
                s.ticks += 1;
                s.reward += reward;
                s.food = s.reward.max(0.0) as u32;
            }
            self.done[b] = o.done;
            out.push(o);
        }
    }
}

impl Drop for StkEnv {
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

    #[test]
    fn steering_maps_plain_and_proportional_turns() {
        let plain = StkConfig { steer: 0.5, ..Default::default() };
        assert_eq!([plain.steering(-1), plain.steering(0), plain.steering(1)], [-0.5, 0.0, 0.5]);
        let prop = StkConfig { proportional: true, ..Default::default() };
        assert_eq!(prop.steering(FULL_TURN), 1.0);
        assert_eq!(prop.steering(-FULL_TURN), -1.0);
        assert!((prop.steering(64) - 64.0 / 127.0).abs() < 1e-6);
    }

    /// The worker needs the `python/` environment with pystk2 and its game data; skip where it
    /// isn't installed (as in CI).
    fn cfg() -> Option<StkConfig> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let d = StkConfig::default();
        let c = StkConfig { python: root.join(&d.python), worker: root.join(&d.worker), ..d };
        let dlls = root.join("data/stk/dlls");
        if c.python.exists() && (!cfg!(windows) || dlls.exists()) {
            Some(c)
        } else {
            eprintln!("skipping: no pystk2 environment at {}", c.python.display());
            None
        }
    }

    fn play(env: &mut StkEnv, seed: u64, ticks: usize) -> (Vec<u8>, Vec<Outcome>) {
        env.reset_all(seed);
        let mut all = vec![];
        let mut out = vec![];
        for t in 0..ticks {
            let turns: Vec<Turn> = (0..env.batch()).map(|b| (((t / 10) + b) % 3) as Turn - 1).collect();
            env.step(&turns, &mut out);
            all.extend(out.iter().copied());
        }
        (env.images.clone(), all)
    }

    #[test]
    fn stk_env_drives_and_is_reproducible() {
        let Some(cfg) = cfg() else { return };
        let mut env = StkEnv::new(&cfg, 2).unwrap();
        let (img_a, out_a) = play(&mut env, 5, 40);
        let (img_b, out_b) = play(&mut env, 5, 40);
        assert_eq!(out_a, out_b, "same seed and turns must give the same race");
        // The physics repeats exactly; the rendering doesn't quite (animated scenery moves with
        // wall-clock time), so a few pixels differ by a few grey levels.
        let diff: Vec<i32> = img_a.iter().zip(&img_b).map(|(&a, &b)| (a as i32 - b as i32).abs()).collect();
        let mean = diff.iter().sum::<i32>() as f64 / diff.len() as f64;
        let changed = diff.iter().filter(|&&d| d > 0).count() as f64 / diff.len() as f64;
        eprintln!(
            "image difference between identical runs: mean {mean:.3} grey levels, {:.1}% of pixels",
            100.0 * changed
        );
        assert!(mean < 1.0 && changed < 0.1, "images should nearly repeat");
        assert!(img_a.iter().any(|&v| v > 0), "images should not be blank");
        assert!(env.summary(0).reward > 1.0, "a kart at full throttle should make progress");
        assert_eq!(env.summary(0).food, env.summary(0).reward as u32);

        let (_, out_c) = play(&mut env, 9, 40);
        assert_ne!(out_a, out_c, "a different seed should start differently");

        let mut img = vec![0.0; 32 * 32];
        env.render(1, &mut img);
        assert!(img.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}
