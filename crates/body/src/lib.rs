//! A simulated fly body: NeuroMechFly v2 through FlyGym (`flygym-gymnasium` 1.3.2),
//! run in Python worker processes (`python/body/worker.py`) driven over pipes.
//!
//! One process per fly. Each decision sends every fly a left and a right descending
//! drive; FlyGym's CPG network turns them into leg movements. Each reply gives the
//! fly's position, heading and both eyes' ommatidia.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BodyConfig {
    /// Python with FlyGym installed (the `python/` uv project's environment).
    pub python: PathBuf,
    pub worker: PathBuf,
    /// Render the compound eyes once per decision.
    pub vision: bool,
    /// Seconds of fly time per decision.
    pub decision: f32,
    /// FlyGym's own controller at every physics step, with its stumbling and retraction
    /// reflexes, instead of the lean loop (about 3.5 times slower).
    pub exact: bool,
    /// Dark pillars, `[x, y, radius]` in mm from where the fly starts (it faces +x, with +y
    /// to its left).
    pub pillars: Vec<[f32; 3]>,
    /// Pillar brightness, 0 (black) to 1 (white).
    pub pillar_shade: f32,
    /// Task T1: this many pillars (radius 1.5 mm), placed by the episode seed 5–30 mm around
    /// the fly. A touched pillar reappears 8–25 mm away, and one left more than 30 mm behind
    /// moves back to 10–25 mm, so the density around the fly stays the same. Pillars never
    /// collide with the fly.
    pub roaming: usize,
    /// Mirror the world left to right in the eyes: a control for steering by vision.
    pub mirror: bool,
    /// A plain grey floor instead of FlyGym's chequers.
    pub plain_floor: bool,
    /// A room from a Doom map (`flyplay arena`): its arena.xml. With `roaming`, the pillars
    /// are medkits on the room's free floor (spots.txt beside it), respawning on touch.
    pub arena: Option<PathBuf>,
    /// Report the distance to the nearest wall ahead in each state ([`BodyState::wall_ahead`]).
    pub wall_sense: bool,
    /// Record the first fly's last episode as a video, from a camera following it, with
    /// both eyes' views inset.
    pub record: Option<PathBuf>,
    /// A caption for the recording.
    pub label: String,
    /// Names of the recording's brain-panel traces; values come from [`BodyEnv::panel`].
    pub panel: Vec<String>,
    /// Descending drive when walking straight, both sides.
    pub base: f32,
    /// How far a full-strength turn moves the two drives apart: left `base + k·s`, right
    /// `base − k·s`, for steering strength `s` from −1 (left) to 1 (right).
    pub k: f32,
}

impl Default for BodyConfig {
    fn default() -> Self {
        let python = if cfg!(windows) { "python/.venv/Scripts/python.exe" } else { "python/.venv/bin/python" };
        BodyConfig {
            python: python.into(),
            worker: "python/body/worker.py".into(),
            vision: true,
            decision: 0.05,
            exact: false,
            pillars: vec![],
            pillar_shade: 1.0,
            roaming: 0,
            mirror: false,
            plain_floor: false,
            arena: None,
            wall_sense: false,
            record: None,
            label: String::new(),
            panel: vec![],
            base: 1.0,
            k: 0.6,
        }
    }
}

const READY: &[u8; 8] = b"FLYBODY1";
const FLIPPED: u8 = 1;
/// Two channels per ommatidium: yellow (R7y/R8y) and pale (R7p/R8p).
pub const CHANNELS: usize = 2;

/// Where a fly is after a decision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyState {
    /// Thorax position in millimetres.
    pub x: f32,
    pub y: f32,
    /// Heading in degrees, counter-clockwise from +x.
    pub heading: f32,
    pub flipped: bool,
    /// Pillars touched in the last decision.
    pub touched: u32,
    /// The pillar or medkit that looks biggest and isn't behind a wall: bearing in degrees
    /// (+ to the left; flipped when mirrored) and angular radius in degrees (0: none in sight).
    pub target_bearing: f32,
    pub target_size: f32,
    /// Distance in mm from the head to the nearest wall within 30 degrees of the heading
    /// (99 if none nearer, or `wall_sense` is off).
    pub wall_ahead: f32,
}

struct Worker {
    child: Child,
    tx: BufWriter<ChildStdin>,
    rx: BufReader<ChildStdout>,
}

pub struct BodyEnv {
    pub cfg: BodyConfig,
    workers: Vec<Worker>,
    /// Ommatidia per eye (0 without vision).
    per_eye: usize,
    states: Vec<BodyState>,
    /// Pillars touched per fly since its episode started.
    totals: Vec<u32>,
    /// Per fly: eye (L, R) × ommatidium × channel, 0–255.
    eyes: Vec<u8>,
}

impl BodyEnv {
    /// Start `n` flies, one worker process each. Call [`BodyEnv::reset_each`] before stepping.
    pub fn new(cfg: &BodyConfig, n: usize) -> Result<BodyEnv> {
        ensure!(n > 0, "need at least one fly");
        ensure!(cfg.python.exists(), "no Python at {}: run `uv sync` in python/", cfg.python.display());
        ensure!(cfg.worker.exists(), "no worker script at {}", cfg.worker.display());
        if let Some(a) = &cfg.arena {
            ensure!(a.exists(), "no arena at {}: build it with `flyplay arena --out <its folder>`", a.display());
        }
        let mut workers = Vec::with_capacity(n);
        for i in 0..n {
            let record = cfg.record.as_ref().filter(|_| i == 0);
            let mut child = Command::new(&cfg.python)
                .arg(&cfg.worker)
                .args(["--decision", &cfg.decision.to_string()])
                .args((!cfg.vision).then_some("--no-vision"))
                .args(cfg.exact.then_some("--exact"))
                .args(["--pillar-shade", &cfg.pillar_shade.to_string()])
                .args(["--roaming", &cfg.roaming.to_string()])
                .args(cfg.mirror.then_some("--mirror"))
                .args(cfg.plain_floor.then_some("--plain-floor"))
                .args(cfg.arena.iter().flat_map(|a| ["--arena".into(), a.as_os_str().to_owned()]))
                .args(cfg.wall_sense.then_some("--wall-sense"))
                .args(
                    record
                        .map(|r| {
                            ["--record".into(), r.as_os_str().to_owned(), "--label".into(), cfg.label.clone().into()]
                        })
                        .into_iter()
                        .flatten(),
                )
                .args(
                    record
                        .filter(|_| !cfg.panel.is_empty())
                        .map(|_| ["--panel".to_string(), cfg.panel.join(",")])
                        .into_iter()
                        .flatten(),
                )
                .args(cfg.pillars.iter().flat_map(|[x, y, r]| ["--pillar".to_string(), format!("{x},{y},{r}")]))
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .with_context(|| format!("starting {} {}", cfg.python.display(), cfg.worker.display()))?;
            let tx = BufWriter::new(child.stdin.take().unwrap());
            let rx = BufReader::new(child.stdout.take().unwrap());
            workers.push(Worker { child, tx, rx });
        }
        let mut per_eye = None;
        for w in &mut workers {
            let mut hello = [0u8; 12];
            w.rx.read_exact(&mut hello).context("body worker exited during start-up (its error is above)")?;
            if &hello[..8] != READY {
                bail!("body worker sent {:?} instead of its ready message", &hello[..8]);
            }
            let n = u32::from_le_bytes(hello[8..].try_into().unwrap()) as usize;
            ensure!(per_eye.is_none_or(|p| p == n), "workers disagree on ommatidia per eye");
            per_eye = Some(n);
        }
        let per_eye = per_eye.unwrap();
        Ok(BodyEnv {
            cfg: cfg.clone(),
            workers,
            per_eye,
            states: vec![BodyState::default(); n],
            totals: vec![0; n],
            eyes: vec![0; n * 2 * per_eye * CHANNELS],
        })
    }

    pub fn batch(&self) -> usize {
        self.states.len()
    }

    /// Ommatidia per eye: 721 in NeuroMechFly v2, 0 without vision.
    pub fn ommatidia_per_eye(&self) -> usize {
        self.per_eye
    }

    pub fn state(&self, b: usize) -> BodyState {
        self.states[b]
    }

    /// Pillars fly `b` has touched this episode.
    pub fn touched(&self, b: usize) -> u32 {
        self.totals[b]
    }

    /// Fly `b`'s eyes: eye (L, R) × ommatidium × channel (yellow, pale), 0–255.
    pub fn eyes(&self, b: usize) -> &[u8] {
        let n = 2 * self.per_eye * CHANNELS;
        &self.eyes[b * n..(b + 1) * n]
    }

    /// Start a new episode for every fly, fly `b` on `seeds[b]`.
    pub fn reset_each(&mut self, seeds: &[u64]) {
        assert_eq!(seeds.len(), self.batch());
        for (k, s) in seeds.iter().enumerate() {
            let mut msg = vec![b'R'];
            msg.extend(s.to_le_bytes());
            self.send(k, &msg);
        }
        self.read_all();
        self.totals.iter_mut().for_each(|t| *t = 0);
    }

    /// One decision for every fly: `drives[b]` is fly `b`'s left and right descending drive.
    /// Equal drives walk straight; a weaker side turns the fly toward that side. FlyGym's
    /// range is −0.5 (walk backward) to 1.5.
    pub fn step(&mut self, drives: &[[f32; 2]]) {
        assert_eq!(drives.len(), self.batch());
        for (k, [l, r]) in drives.iter().enumerate() {
            let mut msg = vec![b'S'];
            msg.extend(l.to_le_bytes());
            msg.extend(r.to_le_bytes());
            self.send(k, &msg);
        }
        self.read_all();
    }

    /// Values for fly `b`'s brain panel, drawn in its recording at the next step (one per
    /// name in `panel`; ignored by flies that aren't recording).
    pub fn panel(&mut self, b: usize, values: &[f32]) {
        if self.cfg.panel.is_empty() || b != 0 || self.cfg.record.is_none() {
            return;
        }
        let mut msg = vec![b'V', values.len() as u8];
        for v in values {
            msg.extend(v.to_le_bytes());
        }
        self.send(b, &msg);
    }

    fn send(&mut self, k: usize, bytes: &[u8]) {
        let tx = &mut self.workers[k].tx;
        tx.write_all(bytes).and_then(|_| tx.flush()).expect("body worker stopped (its error is above)");
    }

    fn read_all(&mut self) {
        let n = 2 * self.per_eye * CHANNELS;
        for k in 0..self.workers.len() {
            let rx = &mut self.workers[k].rx;
            let mut head = [0u8; 26];
            let head = &mut head[..if self.cfg.wall_sense { 26 } else { 22 }];
            rx.read_exact(head).expect("body worker stopped (its error is above)");
            rx.read_exact(&mut self.eyes[k * n..(k + 1) * n]).expect("body worker stopped (its error is above)");
            let f = |i: usize| f32::from_le_bytes(head[i..i + 4].try_into().unwrap());
            let touched = head[13] as u32;
            self.totals[k] += touched;
            self.states[k] = BodyState {
                x: f(0),
                y: f(4),
                heading: f(8),
                flipped: head[12] & FLIPPED != 0,
                touched,
                target_bearing: f(14),
                target_size: f(18),
                wall_ahead: if self.cfg.wall_sense { f(22) } else { 99.0 },
            };
        }
    }
}

impl Drop for BodyEnv {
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

impl BodyConfig {
    /// The left and right drives for steering strength `s` (−1 full left to 1 full right),
    /// clipped to FlyGym's range.
    pub fn drives(&self, s: f32) -> [f32; 2] {
        let s = s.clamp(-1.0, 1.0);
        [(self.base + self.k * s).clamp(-0.5, 1.5), (self.base - self.k * s).clamp(-0.5, 1.5)]
    }
}

/// Signed change in heading from `a` to `b`, in degrees, within ±180.
pub fn turned(a: f32, b: f32) -> f32 {
    (b - a + 540.0).rem_euclid(360.0) - 180.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steering_spreads_the_drives() {
        let c = BodyConfig::default();
        assert_eq!(c.drives(0.0), [1.0, 1.0]);
        let [l, r] = c.drives(1.0);
        assert!(l > r, "a right turn drives the left legs harder");
        assert_eq!(c.drives(5.0), c.drives(1.0));
    }

    #[test]
    fn heading_changes_wrap() {
        assert_eq!(turned(170.0, -170.0), 20.0);
        assert_eq!(turned(-170.0, 170.0), -20.0);
        assert_eq!(turned(10.0, 30.0), 20.0);
    }

    /// The worker needs the `python/` environment; skip where it isn't installed (as in CI).
    fn cfg() -> Option<BodyConfig> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let d = BodyConfig::default();
        let c = BodyConfig { python: root.join(&d.python), worker: root.join(&d.worker), ..d };
        let has_flygym = c.python.exists()
            && Command::new(&c.python)
                .args(["-c", "import flygym_gymnasium"])
                .output()
                .is_ok_and(|o| o.status.success());
        if has_flygym {
            Some(c)
        } else {
            eprintln!("skipping: no FlyGym environment at {}", c.python.display());
            None
        }
    }

    #[test]
    fn walking_into_a_pillar_touches_it_and_mirror_swaps_sides() {
        let Some(base) = cfg() else { return };
        // T1: touches must repeat exactly on the same seed.
        let t1 = BodyConfig { roaming: 6, ..base.clone() };
        let mut env = BodyEnv::new(&t1, 2).unwrap();
        let run = |env: &mut BodyEnv| {
            env.reset_each(&[3, 3]);
            for _ in 0..40 {
                env.step(&[[1.0, 1.0], [0.6, 1.2]]);
            }
            (env.touched(0), env.touched(1), env.state(0))
        };
        let a = run(&mut env);
        assert_eq!(run(&mut env), a, "T1 must repeat on the same seed");
        drop(env);
        // A bright pillar ahead-left: brighter left eye; mirrored, brighter right eye.
        let lit = |mirror: bool| {
            let c = BodyConfig { pillars: vec![[6.0, 4.0, 1.0]], mirror, ..base.clone() };
            let mut env = BodyEnv::new(&c, 1).unwrap();
            env.reset_each(&[0]);
            let n = env.ommatidia_per_eye() * CHANNELS;
            let sum = |s: &[u8]| s.iter().map(|&v| v as u64).sum::<u64>();
            let e = env.eyes(0);
            (sum(&e[..n]), sum(&e[n..]))
        };
        let (plain, mirrored) = (lit(false), lit(true));
        // Not exact: the chequered floor and the fly's resting pose are not quite symmetric.
        let close = |a: u64, b: u64| (a as f64 - b as f64).abs() < 0.005 * a as f64;
        assert!(plain.0 > plain.1, "the pillar is on the left: {plain:?}");
        assert!(
            close(plain.0, mirrored.1) && close(plain.1, mirrored.0),
            "mirroring swaps the eyes: {plain:?} {mirrored:?}"
        );
    }

    #[test]
    fn flies_walk_turn_and_repeat() {
        let Some(cfg) = cfg() else { return };
        let mut env = BodyEnv::new(&cfg, 3).unwrap();
        assert_eq!(env.ommatidia_per_eye(), 721);
        let run = |env: &mut BodyEnv| {
            env.reset_each(&[0, 0, 0]);
            let start: Vec<BodyState> = (0..3).map(|b| env.state(b)).collect();
            for _ in 0..10 {
                env.step(&[[1.0, 1.0], [0.4, 1.2], [1.2, 0.4]]);
            }
            let end: Vec<BodyState> = (0..3).map(|b| env.state(b)).collect();
            (start, end, env.eyes(0).to_vec())
        };
        let (s, e, eyes) = run(&mut env);
        let dist = ((e[0].x - s[0].x).powi(2) + (e[0].y - s[0].y).powi(2)).sqrt();
        assert!(dist > 3.0, "walked only {dist} mm in 0.5 s");
        assert!(turned(s[1].heading, e[1].heading) > 30.0, "weaker left drive should turn left");
        assert!(turned(s[2].heading, e[2].heading) < -30.0, "weaker right drive should turn right");
        assert!(eyes.iter().any(|&v| v > 0), "the eyes see something");
        assert_eq!(run(&mut env).1, e, "same seed and drives must give the same walk");
    }
}
