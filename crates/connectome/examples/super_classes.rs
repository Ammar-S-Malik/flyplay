//! One-off: count neurons per FlyWire super class, to size a readout over all descending neurons.
fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "data/flywire.bin".into());
    let c = flyplay_connectome::load(std::path::Path::new(&path))?;
    let mut n = vec![0usize; c.super_classes.len()];
    for &s in &c.neurons.super_class {
        if (s as usize) < n.len() {
            n[s as usize] += 1;
        }
    }
    for (name, k) in c.super_classes.iter().zip(n) {
        println!("{name:>24} {k}");
    }
    Ok(())
}
