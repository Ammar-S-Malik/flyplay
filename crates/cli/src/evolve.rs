//! `evolve`: Stage A, evolution strategies over per-cell-type gains.
//!
//! Writes to the output folder as it goes, so a stopped run keeps its results:
//! - `log.csv`: one line per generation, with validation scores where measured;
//! - `gains.tsv`: the latest centre, one `cell type <tab> gain` line per type;
//! - `best.tsv`: the centre with the best validation score so far.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use flyplay_train::es::{evaluate, load_gains, save_gains, Es};
use flyplay_train::{mean_ci, summarize, Agent, Env};

use crate::config::Config;
use crate::play::{build_agent, make_env};

pub fn evolve(cfg: &Config, graph: Option<&Path>, generations: u32, out: &Path, init: Option<&Path>) -> Result<()> {
    let pop = cfg.run.batch;
    ensure!(pop >= 2 && pop.is_multiple_of(2), "[run] batch is the population and must be even, got {pop}");
    let types = flyplay_connectome::load(graph.unwrap_or(&cfg.graph.path))?.cell_types;
    let mut agent = build_agent(cfg, pop, graph)?;
    let mut env = make_env(cfg, &cfg.run.layouts, pop)?;
    let mut es = match init {
        Some(p) => {
            let g = load_gains(p, &types, cfg.brain.gain).with_context(|| format!("reading {}", p.display()))?;
            Es::new(g.iter().map(|g| g.max(1e-6).ln()).collect(), cfg.es.clone())
        }
        None => Es::uniform(types.len(), cfg.brain.gain, cfg.es.clone()),
    };
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let log_path = out.join("log.csv");
    let mut log = OpenOptions::new().create(true).truncate(true).write(true).open(&log_path)?;
    writeln!(
        log,
        "generation,cap,mean_food,best_food,mean_ticks,step_rms,seconds,val_food,val_food_ci,val_ticks,val_survived"
    )?;

    let c = &cfg.es;
    println!(
        "Stage A: {} cell types, population {pop}, sigma {}, lr {}, {} episodes of up to {} decisions per member;\n\
         validating on {} episodes (seeds 0..) of up to {} decisions every {} generations\n",
        types.len(),
        c.sigma,
        c.lr,
        c.episodes,
        c.max_ticks,
        c.validate_episodes,
        cfg.run.max_ticks,
        c.validate_every
    );
    println!(
        "{:>4} {:>9} {:>9} {:>8} {:>9} {:>7}  validation (medkits per episode)",
        "gen", "mean", "best", "ticks", "step", "secs"
    );

    if c.max_ticks_final > c.max_ticks {
        println!(
            "training episode cap grows from {} to {} decisions over {} generations; fitness = medkits + {} × decisions alive
",
            c.max_ticks, c.max_ticks_final, c.ramp_generations, c.survival_weight
        );
    }
    let mut best = f64::NEG_INFINITY;
    let mut validate = |es: &Es, agent: &mut Agent, env: &mut dyn Env, gen: u32| -> Result<(f64, f64, f64, usize)> {
        let gains = es.gains();
        let eps = evaluate(agent, env, &gains, c.validate_episodes, cfg.run.max_ticks);
        let (food, ci) = mean_ci(&eps.iter().map(|e| e.food as f64).collect::<Vec<_>>());
        let (ticks, _) = mean_ci(&eps.iter().map(|e| e.ticks as f64).collect::<Vec<_>>());
        let survived = eps.iter().filter(|e| !e.died).count();
        save_gains(&out.join("gains.tsv"), &types, &gains)?;
        if food > best {
            best = food;
            save_gains(&out.join("best.tsv"), &types, &gains)?;
        }
        println!("     after generation {gen}: {}", summarize(&eps));
        Ok((food, ci, ticks, survived))
    };

    let t0 = Instant::now();
    let (f, ci, tk, sv) = validate(&es, &mut agent, &mut *env, 0)?;
    writeln!(log, "0,,,,,,{:.1},{f:.3},{ci:.3},{tk:.1},{sv}", t0.elapsed().as_secs_f32())?;
    for gen in 1..=generations {
        let t = Instant::now();
        let s = es.generation(&mut agent, &mut *env, gen);
        let secs = t.elapsed().as_secs_f32();
        println!(
            "{gen:>4} {:>9.3} {:>9.3} {:>8.1} {:>9.5} {secs:>7.1}",
            s.mean_food, s.best_food, s.mean_ticks, s.step_rms
        );
        let val = if gen.is_multiple_of(c.validate_every.max(1)) || gen == generations {
            let (f, ci, tk, sv) = validate(&es, &mut agent, &mut *env, gen)?;
            format!("{f:.3},{ci:.3},{tk:.1},{sv}")
        } else {
            ",,,".into()
        };
        writeln!(
            log,
            "{gen},{},{:.4},{:.4},{:.2},{:.6},{secs:.1},{val}",
            c.cap(gen),
            s.mean_food,
            s.best_food,
            s.mean_ticks,
            s.step_rms
        )?;
        log.flush()?;
    }
    println!(
        "\nbest validation {best:.3} medkits per episode; gains in {} ({:.1} min)",
        out.display(),
        t0.elapsed().as_secs_f32() / 60.0
    );
    Ok(())
}
