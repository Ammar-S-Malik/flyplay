//! One-off: list mushroom body cell types (Kenyon cells, MBONs, PAM and PPL1 dopamine neurons)
//! and count the Kenyon cell -> MBON synapses that Stage B would make plastic.
use std::collections::BTreeMap;

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "data/flywire.bin".into());
    let c = flyplay_connectome::load(std::path::Path::new(&path))?;
    let ty = |i: usize| c.cell_types[c.neurons.cell_type[i] as usize].as_str();
    let group = |t: &str| {
        if t.starts_with("KC") {
            Some("KC")
        } else if t.starts_with("MBON") {
            Some("MBON")
        } else if t.starts_with("PAM") {
            Some("PAM")
        } else if t.starts_with("PPL1") {
            Some("PPL1")
        } else {
            None
        }
    };
    let mut types: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for i in 0..c.n_neurons() {
        if let Some(g) = group(ty(i)) {
            *types.entry((g, ty(i))).or_default() += 1;
        }
    }
    let mut per_group: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for ((g, _), n) in &types {
        let e = per_group.entry(g).or_default();
        e.0 += 1;
        e.1 += n;
    }
    for (g, (nt, nn)) in &per_group {
        println!("{g}: {nt} types, {nn} neurons");
    }
    for g in ["MBON", "PAM", "PPL1"] {
        let names: Vec<String> =
            types.iter().filter(|((gg, _), _)| *gg == g).map(|((_, t), n)| format!("{t}({n})")).collect();
        println!("{g} types: {}", names.join(" "));
    }
    let kc: Vec<&str> = types.keys().filter(|(g, _)| *g == "KC").map(|(_, t)| *t).collect();
    println!("KC types: {}", kc.join(" "));
    // Rows are postsynaptic. Count KC -> MBON edges, and DAN -> MBON edges (the compartment link).
    let (mut kc_mbon, mut dan_mbon, mut mbon_rows_with_dan) = (0usize, 0usize, 0usize);
    for i in 0..c.n_neurons() {
        if group(ty(i)) != Some("MBON") {
            continue;
        }
        let (cols, _) = c.csr.row(i);
        let mut any_dan = false;
        for &j in cols {
            match group(ty(j as usize)) {
                Some("KC") => kc_mbon += 1,
                Some("PAM") | Some("PPL1") => {
                    dan_mbon += 1;
                    any_dan = true;
                }
                _ => {}
            }
        }
        mbon_rows_with_dan += any_dan as usize;
    }
    println!("KC->MBON edges {kc_mbon}; DAN->MBON edges {dan_mbon}; MBONs with DAN input {mbon_rows_with_dan}");
    Ok(())
}
