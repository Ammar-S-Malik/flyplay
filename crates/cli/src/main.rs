//! `flyplay`: build graphs, check the simulator, and play Snake.

mod body;
mod config;
mod decoding;
mod diagnose;
mod drive;
mod evolve;
mod features;
mod learn;
mod play;
mod watch;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use flyplay_brain::{Brain, BrainConfig, Params};
use flyplay_connectome::{controls, flywire, synth};

#[derive(Parser)]
#[command(version, about = "The FlyWire connectome plays Snake")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert FlyWire Codex CSVs into a binary graph.
    Import {
        /// Directory holding neurons, classification and connections (.csv or .csv.gz).
        #[arg(long, default_value = "data/flywire")]
        dir: PathBuf,
        #[arg(long, default_value = "data/flywire.bin")]
        out: PathBuf,
        /// Minimum synapses per neuron pair.
        #[arg(long, default_value_t = 5)]
        min_syn: u32,
        /// Sign for dopamine, serotonin, octopamine and unknown transmitters.
        #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
        modulatory_sign: f32,
    },
    /// Write a synthetic graph for smoke tests (says nothing about the fly).
    Synth {
        #[arg(long, default_value_t = 20_000)]
        neurons: usize,
        #[arg(long, default_value_t = 20)]
        fan_in: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "data/synth.bin")]
        out: PathBuf,
    },
    /// Build a control graph from a real one.
    Control {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long, value_enum)]
        kind: ControlKind,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Print graph size and time one simulation step at several batch sizes.
    Stats {
        #[arg(long)]
        graph: PathBuf,
        /// Comma-separated batch sizes to time.
        #[arg(long, default_value = "1,16,64", value_delimiter = ',')]
        batch: Vec<usize>,
        #[arg(long, default_value_t = 20)]
        steps: usize,
    },
    /// Play one game tick by tick and check activity is stable and reaches the steering neurons.
    Probe {
        #[arg(long, default_value = "configs/real.toml")]
        config: PathBuf,
        /// Use this graph instead of the config's (e.g. a control graph).
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, default_value_t = 60)]
        ticks: u32,
    },
    /// Test whether food direction can be decoded from the descending neurons.
    Decode {
        #[arg(long, default_value = "configs/real.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        /// Labelled frames recorded elsewhere (FLYFRAME file, e.g. from python/doom/look.py)
        /// instead of generated Snake images.
        #[arg(long)]
        frames: Option<PathBuf>,
        /// Comma-separated uniform gains to test.
        #[arg(long, default_value = "1,2,4,8,16", value_delimiter = ',')]
        gain: Vec<f32>,
        /// Images per set (clean and game).
        #[arg(long, default_value_t = 600)]
        images: usize,
        /// Ticks each image is held before reading the neurons.
        #[arg(long, default_value_t = 10)]
        ticks: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Run the frozen brain over recorded driving (python/stk/record.py) and save one population's
    /// rates at every decision, for fitting a readout offline.
    Features {
        #[arg(long, default_value = "configs/stk.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        /// frames.bin from python/stk/record.py
        #[arg(long)]
        frames: PathBuf,
        /// Super class of the neurons to save.
        #[arg(long, default_value = "descending")]
        population: String,
        /// Override the brain's gain.
        #[arg(long)]
        gain: Option<f32>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Drive SuperTuxKart with a trained linear readout (python/stk/fit_readout.py), saving
    /// features and the expert's labels for DAgger.
    Drive {
        #[arg(long, default_value = "configs/stk.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long)]
        readout: PathBuf,
        #[arg(long, default_value_t = 4_000_000)]
        seed: u64,
        #[arg(long, default_value_t = 16)]
        episodes: usize,
        #[arg(long, default_value_t = 300)]
        decisions: usize,
        /// Share of decisions the expert takes over.
        #[arg(long, default_value_t = 0.0)]
        mix: f32,
        #[arg(long)]
        held_out: bool,
        /// Show the brain a black screen: a control for whether driving uses vision.
        #[arg(long)]
        blind: bool,
        #[arg(long)]
        gain: Option<f32>,
        /// Save game 0's latest episode here for python/stk/replay.py (a video at high detail).
        #[arg(long)]
        record: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Trace the signal from the eyes to the steering neurons under fixed images.
    Diagnose {
        #[arg(long, default_value = "configs/real.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, default_value_t = 40)]
        ticks: u32,
    },
    /// Play many games and report the score.
    Play {
        #[arg(long, default_value = "configs/real.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        /// Play random actions instead of using the brain (baseline).
        #[arg(long)]
        random: bool,
        #[arg(long, default_value_t = 64)]
        games: usize,
        /// Always make this turn instead of using the brain (baseline): left, straight or right.
        #[arg(long, value_parser = ["left", "straight", "right"])]
        turn: Option<String>,
        /// Play the held-out layouts K-O (Snake) or held-out tracks (SuperTuxKart) instead of the config's.
        #[arg(long)]
        held_out: bool,
        /// Gains from `flyplay evolve` (best.tsv) for every brain.
        #[arg(long)]
        gains: Option<PathBuf>,
    },
    /// Watch the fly play Doom: live in a window, recorded to an MP4, or both.
    Watch {
        #[arg(long, default_value = "configs/stage-a.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        /// Gains from `flyplay evolve` (best.tsv); without it the fly is untrained.
        #[arg(long)]
        gains: Option<PathBuf>,
        /// First episode seed. Training uses seeds from 1,000,000 and validation from 0,
        /// so the default is an episode the fly has never played.
        #[arg(long, default_value_t = 2_000_000)]
        seed: u64,
        #[arg(long, default_value_t = 1)]
        episodes: u64,
        /// Show the game window, at Doom's own speed.
        #[arg(long)]
        live: bool,
        /// Record each episode into this folder and make an MP4.
        #[arg(long)]
        record: Option<PathBuf>,
        /// Name shown in the video, such as "Trained (Stage A)".
        #[arg(long)]
        label: Option<String>,
    },
    /// Stage A: evolve per-cell-type gains with evolution strategies.
    Evolve {
        #[arg(long, default_value = "configs/doom-turning.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, default_value_t = 50)]
        generations: u32,
        /// Folder for log.csv, gains.tsv and best.tsv.
        #[arg(long)]
        out: PathBuf,
        /// Start from gains saved by an earlier run instead of the config's uniform gain.
        #[arg(long)]
        init: Option<PathBuf>,
    },
    /// Stage B: sessions of several episodes in a row, learning Kenyon cell -> MBON synapses
    /// from dopamine; prints the score by episode number.
    Learn {
        #[arg(long, default_value = "configs/stage-b-stk.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        /// Start from gains saved by Stage A.
        #[arg(long)]
        gains: Option<PathBuf>,
        /// Sessions, a multiple of [run] batch.
        #[arg(long, default_value_t = 16)]
        sessions: usize,
        #[arg(long, default_value_t = 10)]
        episodes: usize,
        #[arg(long, default_value = "learning")]
        label: String,
        /// Folder for episodes.csv.
        #[arg(long)]
        out: PathBuf,
    },
    /// Body milestone 2: a still pillar on one side, seen through the compound eyes, and the
    /// steering neurons' response.
    BodyEye {
        #[arg(long, default_value = "configs/body.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, default_value_t = 30)]
        ticks: u32,
        /// Pillar distance ahead, mm.
        #[arg(long, default_value_t = 6.0)]
        distance: f32,
        /// Pillar offset to the side, mm.
        #[arg(long, default_value_t = 4.0)]
        offset: f32,
    },
    /// Drive a visual cell type on one side only and read the steering neurons: does a
    /// target on one side turn the fly toward it, untrained?
    TargetProbe {
        #[arg(long, default_value = "configs/body.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, value_delimiter = ',', default_value = "LC10a,LC10b,LC10c,LC10d,LC9,LC12,LC4,LPLC2,LC11,LC18")]
        types: Vec<String>,
        #[arg(long, default_value_t = 1.0)]
        amp: f32,
        #[arg(long, default_value_t = 20)]
        ticks: usize,
    },
    /// Drive visual cell types on both sides (an obstacle or looming shape ahead) and read
    /// chosen output types, such as MDN (backing up) and DNp01 (the giant fiber, escape).
    DriveProbe {
        #[arg(long, default_value = "configs/body.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, value_delimiter = ',', default_value = "LC16,LPLC1,LPLC2,LC4,LC6,LC10a,LC12,LC18")]
        types: Vec<String>,
        #[arg(long, value_delimiter = ',', default_value = "MDN,DNp01,DNa01,DNa02")]
        read: Vec<String>,
        #[arg(long, default_value_t = 0.3)]
        amp: f32,
        #[arg(long, default_value_t = 20)]
        ticks: usize,
    },
    /// The cell types that feed a cell type most strongly: total signed synaptic weight onto
    /// all its neurons, by presynaptic type.
    Upstream {
        #[arg(long, default_value = "data/flywire.bin")]
        graph: PathBuf,
        /// The cell type to look upstream of, such as MDN.
        #[arg(long = "type")]
        cell_type: String,
        #[arg(long, default_value_t = 20)]
        top: usize,
    },
    /// List a WAD's maps, or summarise one: sectors, walls, things.
    Wad {
        #[arg(long, default_value = "data/freedoom2.wad")]
        file: PathBuf,
        #[arg(long)]
        map: Option<String>,
    },
    /// Build a world for the fly body from a section of a Doom map: arena.xml (MJCF) and
    /// items.json (health and monsters, in mm) and spots.txt (free floor for medkits).
    Arena {
        #[arg(long, default_value = "data/freedoom2.wad")]
        file: PathBuf,
        #[arg(long, default_value = "MAP01")]
        map: String,
        /// Keep sectors within this many map units of the player start.
        #[arg(long, default_value_t = 768.0)]
        radius: f32,
        /// Doom map units per mm of fly world.
        #[arg(long, default_value_t = 16.0)]
        scale: f32,
        #[arg(long)]
        out: PathBuf,
    },
    /// Body milestone 3: task T1, walking to bright pillars, closed loop.
    T1 {
        #[arg(long, default_value = "configs/body.toml")]
        config: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "brain")]
        policy: body::Policy,
        #[arg(long, default_value_t = 32)]
        episodes: usize,
        /// Decisions per episode (50 ms each by default).
        #[arg(long, default_value_t = 200)]
        decisions: usize,
        /// Mirror the world left to right in the eyes.
        #[arg(long)]
        mirror: bool,
        /// Instead of roaming pillars, one fixed pillar at X,Y mm: a closed-loop check of
        /// the steering sign.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        approach: Option<Vec<f32>>,
        /// Record the first fly's last episode as a video (mp4).
        #[arg(long)]
        record: Option<PathBuf>,
        /// A caption for the recording.
        #[arg(long, default_value = "")]
        label: String,
    },
    /// Drive simulated fly bodies with random drives and time them (FlyGym).
    BodySpeed {
        /// Numbers of flies to time, each in its own worker process.
        #[arg(long, value_delimiter = ',', default_value = "1,8,16")]
        flies: Vec<usize>,
        #[arg(long, default_value_t = 20)]
        decisions: usize,
        #[arg(long)]
        no_vision: bool,
        /// FlyGym's own controller at every physics step instead of the lean loop.
        #[arg(long)]
        exact: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum ControlKind {
    /// Same in/out degree and signs, wiring random.
    Random,
    /// Edges re-dealt within each (pre type, post type) block.
    TypeShuffle,
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Upstream { graph, cell_type, top } => upstream(&graph, &cell_type, top)?,
        Cmd::DriveProbe { config, graph, types, read, amp, ticks } => {
            body::drive_probe(&config::load(&config)?, graph.as_deref(), &types, &read, amp, ticks)?
        }
        Cmd::TargetProbe { config, graph, types, amp, ticks } => {
            body::target_probe(&config::load(&config)?, graph.as_deref(), &types, amp, ticks)?
        }
        Cmd::BodyEye { config, graph, ticks, distance, offset } => {
            body::eye_probe(&config::load(&config)?, graph.as_deref(), ticks, distance, offset)?
        }
        Cmd::T1 { config, graph, policy, episodes, decisions, mirror, approach, record, label } => {
            let mut cfg = config::load(&config)?;
            if let Some(b) = cfg.body.as_mut() {
                b.mirror |= mirror;
                b.record = record;
                b.label = label;
            }
            body::t1(&cfg, graph.as_deref(), policy, episodes, decisions, approach.map(|a| [a[0], a[1]]))?
        }
        Cmd::Wad { file, map } => wad_info(&file, map.as_deref())?,
        Cmd::Arena { file, map, radius, scale, out } => arena(&file, &map, radius, scale, &out)?,
        Cmd::BodySpeed { flies, decisions, no_vision, exact } => body::speed(&flies, decisions, !no_vision, exact)?,
        Cmd::Import { dir, out, min_syn, modulatory_sign } => {
            let t = Instant::now();
            let c = flywire::import_dir(&dir, &flywire::ImportOptions { min_syn, modulatory_sign })?;
            flyplay_connectome::save(&c, &out)?;
            println!("{}\nwrote {} in {:.1}s", c.summary(), out.display(), t.elapsed().as_secs_f32());
        }
        Cmd::Synth { neurons, fan_in, seed, out } => {
            let c = synth::synthetic(&synth::SynthOptions { neurons, fan_in, seed });
            flyplay_connectome::save(&c, &out)?;
            println!("{}\nwrote {}", c.summary(), out.display());
        }
        Cmd::Control { graph, kind, seed, out } => {
            let c = flyplay_connectome::load(&graph)?;
            let t = Instant::now();
            let ctl = match kind {
                ControlKind::Random => controls::degree_matched_random(&c, seed),
                ControlKind::TypeShuffle => controls::cell_type_shuffle(&c, seed),
            };
            flyplay_connectome::save(&ctl, &out)?;
            println!("{}\nwrote {} in {:.1}s", ctl.summary(), out.display(), t.elapsed().as_secs_f32());
        }
        Cmd::Stats { graph, batch, steps } => stats(&graph, &batch, steps)?,
        Cmd::Probe { config, graph, ticks } => play::probe(&config::load(&config)?, graph.as_deref(), ticks)?,
        Cmd::Features { config, graph, frames, population, gain, out } => {
            let mut cfg = config::load(&config)?;
            if let Some(g) = gain {
                cfg.brain.gain = g;
            }
            features::features(&cfg, graph.as_deref(), &frames, &population, &out)?
        }
        Cmd::Drive { config, graph, readout, seed, episodes, decisions, mix, held_out, blind, gain, record, out } => {
            let mut cfg = config::load(&config)?;
            if let Some(g) = gain {
                cfg.brain.gain = g;
            }
            drive::drive(
                &cfg,
                graph.as_deref(),
                &readout,
                seed,
                episodes,
                decisions,
                mix,
                held_out,
                blind,
                record.as_deref(),
                &out,
            )?
        }
        Cmd::Diagnose { config, graph, ticks } => diagnose::diagnose(&config::load(&config)?, graph.as_deref(), ticks)?,
        Cmd::Decode { config, graph, frames, gain, images, ticks, seed } => {
            decoding::decode(&config::load(&config)?, graph.as_deref(), frames.as_deref(), &gain, images, ticks, seed)?
        }
        Cmd::Play { config, graph, random, turn, games, held_out, gains } => play::play(
            &config::load(&config)?,
            graph.as_deref(),
            random,
            turn.as_deref(),
            games,
            held_out,
            gains.as_deref(),
        )?,
        Cmd::Watch { config, graph, gains, seed, episodes, live, record, label } => watch::watch(
            &config::load(&config)?,
            &watch::WatchArgs {
                graph: graph.as_deref(),
                gains: gains.as_deref(),
                seed,
                episodes,
                live,
                record: record.as_deref(),
                label: label.as_deref(),
            },
        )?,
        Cmd::Evolve { config, graph, generations, out, init } => {
            evolve::evolve(&config::load(&config)?, graph.as_deref(), generations, &out, init.as_deref())?
        }
        Cmd::Learn { config, graph, gains, sessions, episodes, label, out } => {
            learn::learn(&config::load(&config)?, graph.as_deref(), gains.as_deref(), sessions, episodes, &label, &out)?
        }
    }
    Ok(())
}

fn stats(graph: &PathBuf, batches: &[usize], steps: usize) -> Result<()> {
    let t = Instant::now();
    let c = flyplay_connectome::load(graph)?;
    println!("{}\nloaded in {:.2}s\n", c.summary(), t.elapsed().as_secs_f32());
    if steps == 0 {
        bail!("--steps must be at least 1");
    }
    let cfg = BrainConfig::default();
    println!("{:>6} {:>12} {:>16} {:>14}", "batch", "ms/step", "ms/step/brain", "edges/s");
    for &b in batches {
        let mut brain = Brain::new(&c, cfg.clone(), b);
        let p = Params::uniform(c.n_cell_types(), b, &cfg);
        brain.ext.iter_mut().step_by(7).for_each(|e| *e = 0.5); // some input so rates are not all zero
        brain.step(&p); // warm up
        let t = Instant::now();
        for _ in 0..steps {
            brain.step(&p);
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let eps = c.csr.nnz() as f64 * b as f64 / (ms / 1e3);
        println!("{b:>6} {ms:>12.3} {:>16.4} {eps:>14.3e}", ms / b as f64);
    }
    Ok(())
}

fn wad_info(file: &Path, map: Option<&str>) -> Result<()> {
    let wad = flyplay_wad::Wad::open(file)?;
    let Some(name) = map else {
        println!("{}: {} lumps; maps {}", file.display(), wad.lumps.len(), wad.maps().join(" "));
        return Ok(());
    };
    let m = wad.map(name)?;
    let (xs, ys): (Vec<i16>, Vec<i16>) = m.vertices.iter().map(|v| (v.x, v.y)).unzip();
    let span = |v: &[i16]| v.iter().max().unwrap() - v.iter().min().unwrap();
    println!(
        "{}: {} vertices, {} walls ({} two-sided), {} sectors ({} damaging), {} things; {} × {} map units",
        m.name,
        m.vertices.len(),
        m.linedefs.len(),
        m.linedefs.iter().filter(|l| l.back.is_some()).count(),
        m.sectors.len(),
        m.sectors.iter().filter(|s| s.damaging()).count(),
        m.things.len(),
        span(&xs),
        span(&ys)
    );
    use flyplay_wad::ThingClass::*;
    for class in [PlayerStart, Health, Monster] {
        println!("  {class:?}: {}", m.things.iter().filter(|t| t.class() == class).count());
    }
    let lights: Vec<i16> = m.sectors.iter().map(|s| s.light).collect();
    println!("  sector light {} to {}", lights.iter().min().unwrap(), lights.iter().max().unwrap());
    Ok(())
}

fn arena(file: &Path, map: &str, radius: f32, scale: f32, out: &Path) -> Result<()> {
    let m = flyplay_wad::Wad::open(file)?.map(map)?;
    let cfg = flyplay_arena::ArenaConfig { radius, units_per_mm: scale, ..Default::default() };
    let s = flyplay_arena::build(&m, &cfg)?;
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("arena.xml"), s.mjcf(&cfg))?;
    let items: Vec<String> = s
        .items
        .iter()
        .map(|i| {
            format!("  {{\"class\": \"{}\", \"kind\": {}, \"x\": {:.3}, \"y\": {:.3}}}", i.class, i.kind, i.x, i.y)
        })
        .collect();
    std::fs::write(out.join("items.json"), format!("[\n{}\n]\n", items.join(",\n")))?;
    // Free floor where medkits can appear, one "x y" per line, mm.
    let spots: String = s.spots.iter().map(|[x, y]| format!("{x} {y}\n")).collect();
    std::fs::write(out.join("spots.txt"), spots)?;
    let [x0, y0, x1, y1] = s.bounds;
    println!(
        "{map}: {} sectors within {radius} units of the start, {} walls, ceiling {:.1} mm; {:.0} × {:.0} mm; {} health, {} monsters; {} medkit spots\nwrote {}",
        s.sectors.len(),
        s.walls.len(),
        s.ceiling,
        x1 - x0,
        y1 - y0,
        s.items.iter().filter(|i| i.class == "Health").count(),
        s.items.iter().filter(|i| i.class == "Monster").count(),
        s.spots.len(),
        out.join("arena.xml").display()
    );
    Ok(())
}

fn upstream(graph: &Path, cell_type: &str, top: usize) -> Result<()> {
    let c = flyplay_connectome::load(graph)?;
    let targets = c.select(&[cell_type.to_string()], None);
    anyhow::ensure!(!targets.is_empty(), "no neurons of type {cell_type}");
    let mut by_type: std::collections::HashMap<u32, (f32, usize)> = std::collections::HashMap::new();
    for &n in &targets {
        let (pre, w) = c.csr.row(n as usize);
        for (&p, &w) in pre.iter().zip(w) {
            let e = by_type.entry(c.neurons.cell_type[p as usize]).or_default();
            e.0 += w;
            e.1 += 1;
        }
    }
    let mut rows: Vec<_> = by_type.into_iter().collect();
    rows.sort_by(|a, b| b.1 .0.abs().total_cmp(&a.1 .0.abs()));
    println!("inputs to {} {cell_type} neurons, by presynaptic cell type (signed weight, connections):", targets.len());
    for (t, (w, k)) in rows.into_iter().take(top) {
        println!("  {:>14} {w:+10.1} {k:6}", c.cell_types[t as usize]);
    }
    Ok(())
}
