//! Compact little-endian binary format, so a full connectome loads in seconds.
//!
//! Layout: magic, version, counts, then each array as raw little-endian
//! values, then string tables as length-prefixed UTF-8.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

use crate::{Connectome, Csr, Neurons, Nt, Side};

const MAGIC: &[u8; 8] = b"FLYPLAY\0";
const VERSION: u32 = 1;

pub fn save(c: &Connectome, path: impl AsRef<Path>) -> Result<()> {
    c.validate()?;
    let path = path.as_ref();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(c.n_neurons() as u64).to_le_bytes())?;
    w.write_all(&(c.csr.nnz() as u64).to_le_bytes())?;

    let nb = &c.neurons;
    put(&mut w, &nb.root_id, |x| x.to_le_bytes())?;
    put(&mut w, &nb.cell_type, |x| x.to_le_bytes())?;
    put(&mut w, &nb.super_class, |x| x.to_le_bytes())?;
    put(&mut w, &nb.side, |&x| [x as u8])?;
    put(&mut w, &nb.nt, |&x| [x as u8])?;
    put(&mut w, &c.csr.row_ptr, |x| x.to_le_bytes())?;
    put(&mut w, &c.csr.col, |x| x.to_le_bytes())?;
    put(&mut w, &c.csr.w, |x| x.to_le_bytes())?;

    put_strings(&mut w, &c.cell_types)?;
    put_strings(&mut w, &c.super_classes)?;
    put_strings(&mut w, std::slice::from_ref(&c.provenance))?;
    w.flush()?;
    Ok(())
}

pub fn load(path: impl AsRef<Path>) -> Result<Connectome> {
    let path = path.as_ref();
    let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        bail!("{} is not a flyplay graph file", path.display());
    }
    let version = u32::from_le_bytes(take(&mut r)?);
    ensure!(version == VERSION, "graph file version {version}, expected {VERSION}");
    let n = u64::from_le_bytes(take(&mut r)?) as usize;
    let nnz = u64::from_le_bytes(take(&mut r)?) as usize;

    let neurons = Neurons {
        root_id: get(&mut r, n, i64::from_le_bytes)?,
        cell_type: get(&mut r, n, u32::from_le_bytes)?,
        super_class: get(&mut r, n, u16::from_le_bytes)?,
        side: get(&mut r, n, |b: [u8; 1]| Side::from_u8(b[0]))?,
        nt: get(&mut r, n, |b: [u8; 1]| Nt::from_u8(b[0]))?,
    };
    let csr = Csr {
        row_ptr: get(&mut r, n + 1, u64::from_le_bytes)?,
        col: get(&mut r, nnz, u32::from_le_bytes)?,
        w: get(&mut r, nnz, f32::from_le_bytes)?,
    };
    let cell_types = get_strings(&mut r)?;
    let super_classes = get_strings(&mut r)?;
    let provenance = get_strings(&mut r)?.pop().unwrap_or_default();
    let c = Connectome { neurons, cell_types, super_classes, csr, provenance };
    c.validate().with_context(|| format!("checking {}", path.display()))?;
    Ok(c)
}

fn put<W: Write, T, const K: usize>(w: &mut W, xs: &[T], f: impl Fn(&T) -> [u8; K]) -> Result<()> {
    // Encode in chunks to keep the write calls large without a full copy.
    let mut buf = Vec::with_capacity(K * 65536);
    for chunk in xs.chunks(65536) {
        buf.clear();
        for x in chunk {
            buf.extend_from_slice(&f(x));
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn take<R: Read, const K: usize>(r: &mut R) -> Result<[u8; K]> {
    let mut b = [0u8; K];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn get<R: Read, T, const K: usize>(r: &mut R, n: usize, f: impl Fn([u8; K]) -> T) -> Result<Vec<T>> {
    let mut bytes = vec![0u8; n * K];
    r.read_exact(&mut bytes).context("graph file is truncated")?;
    Ok(bytes.as_chunks::<K>().0.iter().map(|&c| f(c)).collect())
}

fn put_strings<W: Write>(w: &mut W, xs: &[String]) -> Result<()> {
    w.write_all(&(xs.len() as u64).to_le_bytes())?;
    for s in xs {
        w.write_all(&(s.len() as u32).to_le_bytes())?;
        w.write_all(s.as_bytes())?;
    }
    Ok(())
}

fn get_strings<R: Read>(r: &mut R) -> Result<Vec<String>> {
    let n = u64::from_le_bytes(take(r)?) as usize;
    let mut out = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let len = u32::from_le_bytes(take(r)?) as usize;
        let mut b = vec![0u8; len];
        r.read_exact(&mut b)?;
        out.push(String::from_utf8(b).context("string table is not UTF-8")?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let c = Connectome {
            neurons: Neurons {
                root_id: vec![720575940000000001, 720575940000000002, 3],
                cell_type: vec![0, 1, 1],
                super_class: vec![0, 0, 0],
                side: vec![Side::Left, Side::Right, Side::Unknown],
                nt: vec![Nt::Ach, Nt::Gaba, Nt::Da],
            },
            cell_types: vec!["R7".into(), "DNa02".into()],
            super_classes: vec!["optic".into()],
            csr: Csr::from_triples(3, vec![(0, 1, -7.0), (2, 0, 12.0)]),
            provenance: "test".into(),
        };
        let dir = std::env::temp_dir().join(format!("flyplay-io-{}", std::process::id()));
        let path = dir.join("g.bin");
        save(&c, &path).unwrap();
        let back = load(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(back, c);
    }
}
