//! Import the FlyWire public release (Codex CSV downloads) into a [`Connectome`].
//!
//! Expected files in one directory, plain or gzipped (`.csv` or `.csv.gz`):
//!
//! - `neurons`: `root_id`, `nt_type` (predicted neurotransmitter)
//! - `classification`: `root_id`, `super_class`, `cell_type`, `hemibrain_type`, `side`
//! - `connections`: `pre_root_id`, `post_root_id`, `syn_count` (one row per neuropil)
//!
//! Columns are found by name, so extra columns and reordering are fine.
//! Rows for the same neuron pair are summed over neuropils first, then pairs
//! with fewer than `min_syn` synapses are dropped.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use flate2::read::MultiGzDecoder;

use crate::{Connectome, Csr, Interner, Neurons, Nt, Side};

#[derive(Clone, Debug)]
pub struct ImportOptions {
    /// Keep a neuron pair only if it has at least this many synapses in total.
    pub min_syn: u32,
    /// Sign given to dopamine, serotonin, octopamine and unknown transmitters.
    pub modulatory_sign: f32,
}

impl Default for ImportOptions {
    fn default() -> Self {
        ImportOptions { min_syn: 5, modulatory_sign: 1.0 }
    }
}

pub fn import_dir(dir: impl AsRef<Path>, opts: &ImportOptions) -> Result<Connectome> {
    let dir = dir.as_ref();
    let neurons = find(dir, "neurons")?;
    let classification = find(dir, "classification")?;
    let connections = find(dir, "connections")?;
    import(&neurons, &classification, &connections, opts)
}

pub fn import(neurons: &Path, classification: &Path, connections: &Path, opts: &ImportOptions) -> Result<Connectome> {
    // Neurons and transmitters.
    let mut index: HashMap<i64, u32> = HashMap::new();
    let mut root_id = Vec::new();
    let mut nt = Vec::new();
    {
        let mut rdr = reader(neurons)?;
        let h = Header::new(&mut rdr, neurons)?;
        let (c_id, c_nt) = (h.col("root_id")?, h.col("nt_type")?);
        for rec in rdr.records() {
            let rec = rec?;
            let id: i64 = rec[c_id].parse().with_context(|| format!("bad root_id {:?}", &rec[c_id]))?;
            if index.insert(id, root_id.len() as u32).is_none() {
                root_id.push(id);
                nt.push(Nt::parse(&rec[c_nt]));
            }
        }
    }
    let n = root_id.len();
    if n == 0 {
        bail!("{} has no neurons", neurons.display());
    }

    // Cell types, super classes and sides.
    let mut types = Interner::default();
    let mut supers = Interner::default();
    let mut cell_type = vec![u32::MAX; n];
    let mut super_class = vec![u16::MAX; n];
    let mut side = vec![Side::Unknown; n];
    {
        let mut rdr = reader(classification)?;
        let h = Header::new(&mut rdr, classification)?;
        let c_id = h.col("root_id")?;
        let c_super = h.col("super_class")?;
        let c_type = h.col("cell_type")?;
        let c_hemi = h.opt("hemibrain_type");
        let c_side = h.opt("side");
        for rec in rdr.records() {
            let rec = rec?;
            let id: i64 = rec[c_id].parse()?;
            let Some(&i) = index.get(&id) else { continue };
            let i = i as usize;
            let sup = non_empty(&rec[c_super]).unwrap_or("unknown");
            let ty = non_empty(&rec[c_type])
                .or_else(|| c_hemi.and_then(|c| non_empty(&rec[c])))
                .map(str::to_string)
                // Untyped neurons share one type per super class.
                .unwrap_or_else(|| format!("untyped:{sup}"));
            cell_type[i] = types.get(&ty);
            super_class[i] = supers.get(sup) as u16;
            side[i] = c_side.map(|c| Side::parse(&rec[c])).unwrap_or(Side::Unknown);
        }
    }
    let mut unclassified = 0usize;
    for i in 0..n {
        if cell_type[i] == u32::MAX {
            unclassified += 1;
            cell_type[i] = types.get("untyped:unknown");
            super_class[i] = supers.get("unknown") as u16;
        }
    }

    // Connections: sum over neuropils, then threshold, then sign by presynaptic transmitter.
    let mut triples: Vec<(u32, u32, f32)> = Vec::new();
    let mut skipped = 0usize;
    {
        let mut rdr = reader(connections)?;
        let h = Header::new(&mut rdr, connections)?;
        let (c_pre, c_post, c_syn) = (h.col("pre_root_id")?, h.col("post_root_id")?, h.col("syn_count")?);
        let mut rec = csv::StringRecord::new();
        while rdr.read_record(&mut rec)? {
            let pre: i64 = rec[c_pre].parse()?;
            let post: i64 = rec[c_post].parse()?;
            let syn: f32 = rec[c_syn].parse()?;
            match (index.get(&pre), index.get(&post)) {
                (Some(&a), Some(&b)) => triples.push((b, a, syn)),
                _ => skipped += 1,
            }
        }
    }
    let merged = Csr::from_triples(n, triples);
    let kept: Vec<(u32, u32, f32)> = merged
        .triples()
        .into_iter()
        .filter(|&(_, _, s)| s >= opts.min_syn as f32)
        .map(|(post, pre, s)| (post, pre, s * nt[pre as usize].sign(opts.modulatory_sign)))
        .collect();
    let csr = Csr::from_triples(n, kept);

    let c = Connectome {
        neurons: Neurons { root_id, cell_type, super_class, side, nt },
        cell_types: types.names,
        super_classes: supers.names,
        csr,
        provenance: format!(
            "source=flywire min_syn={} modulatory_sign={} pairs_before_threshold={} unclassified_neurons={} rows_with_unknown_neurons={}",
            opts.min_syn,
            opts.modulatory_sign,
            merged.nnz(),
            unclassified,
            skipped
        ),
    };
    c.validate()?;
    Ok(c)
}

fn find(dir: &Path, stem: &str) -> Result<PathBuf> {
    for ext in ["csv.gz", "csv"] {
        let p = dir.join(format!("{stem}.{ext}"));
        if p.exists() {
            return Ok(p);
        }
    }
    bail!("no {stem}.csv or {stem}.csv.gz in {} (see docs/data.md)", dir.display())
}

fn reader(path: &Path) -> Result<csv::Reader<Box<dyn Read>>> {
    let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let r: Box<dyn Read> = if path.extension().is_some_and(|e| e == "gz") {
        Box::new(MultiGzDecoder::new(BufReader::with_capacity(1 << 20, f)))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, f))
    };
    Ok(csv::ReaderBuilder::new().flexible(true).from_reader(r))
}

struct Header {
    cols: HashMap<String, usize>,
    file: String,
}

impl Header {
    fn new(rdr: &mut csv::Reader<Box<dyn Read>>, path: &Path) -> Result<Header> {
        let cols = rdr
            .headers()?
            .iter()
            .enumerate()
            .map(|(i, s)| (s.trim().to_ascii_lowercase(), i))
            .collect();
        Ok(Header { cols, file: path.display().to_string() })
    }

    fn col(&self, name: &str) -> Result<usize> {
        self.opt(name).ok_or_else(|| anyhow!("{} has no column {name:?}", self.file))
    }

    fn opt(&self, name: &str) -> Option<usize> {
        self.cols.get(name).copied()
    }
}

fn non_empty(s: &str) -> Option<&str> {
    let s = s.trim();
    (!s.is_empty() && s != "NA" && s != "None").then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_merges_thresholds_and_signs() {
        let dir = std::env::temp_dir().join(format!("flyplay-fw-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("neurons.csv"), "root_id,group,nt_type\n10,x,ACH\n20,x,GABA\n30,x,DA\n").unwrap();
        std::fs::write(
            dir.join("classification.csv"),
            "root_id,flow,super_class,class,sub_class,cell_type,hemibrain_type,side\n\
             10,in,optic,,,R7,,left\n20,in,central,,,,FB1,right\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("connections.csv"),
            "pre_root_id,post_root_id,neuropil,syn_count,nt_type\n\
             10,20,ME_L,3,ACH\n10,20,LO_L,4,ACH\n20,10,ME_L,9,GABA\n30,10,ME_L,2,DA\n99,10,ME_L,50,ACH\n",
        )
        .unwrap();
        let c = import_dir(&dir, &ImportOptions::default()).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(c.n_neurons(), 3);
        // 10 -> 20: 3 + 4 = 7 synapses, kept, excitatory. 20 -> 10: 9, inhibitory.
        // 30 -> 10: only 2 synapses, dropped. 99 is not a known neuron.
        assert_eq!(c.csr.triples(), vec![(0, 1, -9.0), (1, 0, 7.0)]);
        assert_eq!(c.cell_types[c.neurons.cell_type[1] as usize], "FB1");
        assert_eq!(c.cell_types[c.neurons.cell_type[2] as usize], "untyped:unknown");
        assert_eq!(c.neurons.side[0], Side::Left);
        assert!(c.provenance.contains("rows_with_unknown_neurons=1"));
    }
}
