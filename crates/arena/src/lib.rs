//! A section of a Doom map as a world for the fly body (MuJoCo MJCF).
//!
//! The section is the player start's sector and the sectors reachable from it
//! through openings a player could walk through (at least 56 units of headroom, and the
//! same floor height while `flat` is on; otherwise a step of at most 24 units), within `radius` map units of the start. Map
//! coordinates are moved so the start is at the origin facing +x (where FlyGym puts
//! the fly) and scaled by `units_per_mm`.
//!
//! - **Walls:** every wall with the section on one side only, or a step or gap too big
//!   to walk through, becomes a thin box from the lowest floor to the sector's
//!   ceiling. Collinear runs are merged. Boxes collide faster and more reliably than
//!   meshes in MuJoCo.
//! - **Ceiling:** one box over the section at its lowest ceiling, so the fly (whose
//!   feet stick) can't walk up a wall and out of the map.
//! - **Floor:** FlyGym's own flat floor, at the start sector's height. Raised and
//!   lowered floors (steps, ledges) are not built yet: the section must be flat.
//! - **Light:** each wall's grey level is its sector's light level, so the compound
//!   eye sees Doom's lighting, clamped below at `min_light`.

use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;

use anyhow::{ensure, Context, Result};
use flyplay_wad::{Map, ThingClass};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ArenaConfig {
    /// Doom map units per millimetre of fly world. At 16, a 128-unit corridor is 8 mm,
    /// about three body lengths.
    pub units_per_mm: f32,
    /// Keep sectors within this many map units of the player start.
    pub radius: f32,
    /// Wall thickness, mm.
    pub wall_mm: f32,
    /// Darkest light level (0–255) used for walls, so the eye can see in dark sectors.
    pub min_light: i16,
    /// Only take in sectors at the start's floor height; a step becomes a wall. On until
    /// raised floors are built.
    pub flat: bool,
    /// Medkit spots keep at least this far from every wall, mm.
    pub clear_mm: f32,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        ArenaConfig { units_per_mm: 16.0, radius: 768.0, wall_mm: 0.5, min_light: 96, flat: true, clear_mm: 2.0 }
    }
}

/// A wall segment in fly-world millimetres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wall {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub bottom: f32,
    pub top: f32,
    /// Grey level, 0–1.
    pub shade: f32,
}

/// A thing in fly-world millimetres.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Item {
    pub class: String,
    pub kind: i16,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Section {
    pub sectors: BTreeSet<u16>,
    pub walls: Vec<Wall>,
    /// Ceiling height (lowest in the section), mm above the floor.
    pub ceiling: f32,
    /// Section bounds, mm: min x, min y, max x, max y.
    pub bounds: [f32; 4],
    pub items: Vec<Item>,
    /// Free floor on a 1 mm grid, at least `clear_mm` from every wall: where medkits can
    /// appear.
    pub spots: Vec<[f32; 2]>,
}

/// Distance from `p` to the segment `a`–`b`.
fn to_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
    ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)).sqrt()
}

/// Whether `(x, y)` is inside sector `s`: count crossings of a ray to +x over the
/// walls with `s` on exactly one side.
pub fn in_sector(map: &Map, s: u16, x: f32, y: f32) -> bool {
    let mut inside = false;
    for l in &map.linedefs {
        let front = l.front.map(|d| map.sector_of(d));
        let back = l.back.map(|d| map.sector_of(d));
        if (front == Some(s)) == (back == Some(s)) {
            continue;
        }
        let (a, b) = (map.vertices[l.v1 as usize], map.vertices[l.v2 as usize]);
        let (ax, ay, bx, by) = (a.x as f32, a.y as f32, b.x as f32, b.y as f32);
        if (ay > y) != (by > y) && x < ax + (y - ay) / (by - ay) * (bx - ax) {
            inside = !inside;
        }
    }
    inside
}

/// The smallest sector containing a point (sectors can nest).
pub fn sector_at(map: &Map, x: f32, y: f32) -> Option<u16> {
    let area = |s: u16| -> f32 {
        // Twice the signed area from the sector's own walls (its loops), used only to
        // pick the innermost of nested sectors.
        map.linedefs
            .iter()
            .filter_map(|l| {
                let f = l.front.map(|d| map.sector_of(d)) == Some(s);
                let k = l.back.map(|d| map.sector_of(d)) == Some(s);
                (f != k).then(|| {
                    let (a, b) = (map.vertices[l.v1 as usize], map.vertices[l.v2 as usize]);
                    (a.x as f32 * b.y as f32 - b.x as f32 * a.y as f32).abs()
                })
            })
            .sum()
    };
    (0..map.sectors.len() as u16).filter(|&s| in_sector(map, s, x, y)).min_by(|&a, &b| area(a).total_cmp(&area(b)))
}

pub fn build(map: &Map, cfg: &ArenaConfig) -> Result<Section> {
    let start =
        map.things.iter().find(|t| t.class() == ThingClass::PlayerStart).context("the map has no player 1 start")?;
    let (sx, sy) = (start.x as f32, start.y as f32);
    let first = sector_at(map, sx, sy).context("the player start is in no sector")?;
    let near = |v: u16| {
        let p = map.vertices[v as usize];
        ((p.x as f32 - sx).powi(2) + (p.y as f32 - sy).powi(2)).sqrt() <= cfg.radius
    };
    // Sectors a player could walk into from the start, near enough.
    let passable = |a: u16, b: u16| {
        let (a, b) = (&map.sectors[a as usize], &map.sectors[b as usize]);
        let step = if cfg.flat { 0 } else { 24 };
        (a.floor - b.floor).abs() <= step && a.ceiling.min(b.ceiling) - a.floor.max(b.floor) >= 56
    };
    let mut sectors = BTreeSet::from([first]);
    let mut queue = VecDeque::from([first]);
    while let Some(s) = queue.pop_front() {
        for l in &map.linedefs {
            let (Some(f), Some(k)) = (l.front, l.back) else { continue };
            let (f, k) = (map.sector_of(f), map.sector_of(k));
            let other = if f == s {
                k
            } else if k == s {
                f
            } else {
                continue;
            };
            if !sectors.contains(&other) && passable(s, other) && near(l.v1) && near(l.v2) {
                sectors.insert(other);
                queue.push_back(other);
            }
        }
    }
    let floor = map.sectors[first as usize].floor as f32;
    for &s in &sectors {
        ensure!(
            map.sectors[s as usize].floor as f32 == floor,
            "sector {s} has floor {} but the start's is {floor}: raised floors aren't built yet; try a smaller radius",
            map.sectors[s as usize].floor
        );
    }
    // Map units to fly-world mm: start at the origin, facing +x.
    let turn = -(start.angle as f32).to_radians();
    let (c, sn) = (turn.cos(), turn.sin());
    let to_mm = |x: f32, y: f32| {
        let (dx, dy) = (x - sx, y - sy);
        [(c * dx - sn * dy) / cfg.units_per_mm, (sn * dx + c * dy) / cfg.units_per_mm]
    };
    let mut walls = vec![];
    for l in &map.linedefs {
        let f = l.front.map(|d| map.sector_of(d));
        let k = l.back.map(|d| map.sector_of(d));
        let fin = f.is_some_and(|s| sectors.contains(&s));
        let kin = k.is_some_and(|s| sectors.contains(&s));
        // Both sides inside: an opening (they are passable, or one wasn't reached through it).
        let wall = match (fin, kin) {
            (false, false) => continue,
            (true, true) => !passable(f.unwrap(), k.unwrap()),
            _ => true,
        };
        if !wall {
            continue;
        }
        let s = if fin { f.unwrap() } else { k.unwrap() };
        let sec = &map.sectors[s as usize];
        let (a, b) = (map.vertices[l.v1 as usize], map.vertices[l.v2 as usize]);
        walls.push(Wall {
            a: to_mm(a.x as f32, a.y as f32),
            b: to_mm(b.x as f32, b.y as f32),
            bottom: 0.0,
            top: (sec.ceiling as f32 - floor) / cfg.units_per_mm,
            shade: sec.light.clamp(cfg.min_light, 255) as f32 / 255.0,
        });
    }
    ensure!(!walls.is_empty(), "the section has no walls");
    let walls = merge_collinear(walls);
    let ceiling = sectors.iter().map(|&s| map.sectors[s as usize].ceiling).min().unwrap() as f32 - floor;
    let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for w in &walls {
        for p in [w.a, w.b] {
            bounds = [bounds[0].min(p[0]), bounds[1].min(p[1]), bounds[2].max(p[0]), bounds[3].max(p[1])];
        }
    }
    let items = map
        .things
        .iter()
        .filter(|t| matches!(t.class(), ThingClass::Health | ThingClass::Monster))
        .filter(|t| sector_at(map, t.x as f32, t.y as f32).is_some_and(|s| sectors.contains(&s)))
        .map(|t| {
            let [x, y] = to_mm(t.x as f32, t.y as f32);
            Item { class: format!("{:?}", t.class()), kind: t.kind, x, y }
        })
        .collect();
    // Back from mm to map units, to test which sector a grid point is in.
    let to_map = |x: f32, y: f32| {
        let (mx, my) = (x * cfg.units_per_mm, y * cfg.units_per_mm);
        (sx + c * mx + sn * my, sy - sn * mx + c * my)
    };
    let mut spots = vec![];
    let mut y = bounds[1].ceil();
    while y <= bounds[3] {
        let mut x = bounds[0].ceil();
        while x <= bounds[2] {
            let (mx, my) = to_map(x, y);
            let inside = sector_at(map, mx, my).is_some_and(|s| sectors.contains(&s));
            if inside && walls.iter().all(|w| to_segment([x, y], w.a, w.b) >= cfg.clear_mm) {
                spots.push([x, y]);
            }
            x += 1.0;
        }
        y += 1.0;
    }
    Ok(Section { sectors, walls, ceiling: ceiling / cfg.units_per_mm, bounds, items, spots })
}

/// Join walls that continue each other in a straight line with the same height and shade.
pub fn merge_collinear(mut walls: Vec<Wall>) -> Vec<Wall> {
    let close = |p: [f32; 2], q: [f32; 2]| (p[0] - q[0]).abs() < 1e-4 && (p[1] - q[1]).abs() < 1e-4;
    let dir = |w: &Wall| {
        let (dx, dy) = (w.b[0] - w.a[0], w.b[1] - w.a[1]);
        let n = (dx * dx + dy * dy).sqrt().max(1e-9);
        [dx / n, dy / n]
    };
    loop {
        let mut merged = false;
        'outer: for i in 0..walls.len() {
            for j in 0..walls.len() {
                if i == j {
                    continue;
                }
                let (u, v) = (walls[i], walls[j]);
                let (du, dv) = (dir(&u), dir(&v));
                let same = (du[0] * dv[0] + du[1] * dv[1]) > 0.99999;
                if same && close(u.b, v.a) && u.top == v.top && u.shade == v.shade {
                    walls[i].b = v.b;
                    walls.swap_remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            return walls;
        }
    }
}

impl Section {
    /// The section as MJCF: walls and ceiling in a `<worldbody>`, ready to attach to a
    /// FlyGym arena.
    pub fn mjcf(&self, cfg: &ArenaConfig) -> String {
        let mut s = String::from("<mujoco model=\"doom-section\">\n  <worldbody>\n");
        for (i, w) in self.walls.iter().enumerate() {
            let (dx, dy) = (w.b[0] - w.a[0], w.b[1] - w.a[1]);
            let len = (dx * dx + dy * dy).sqrt();
            let (cx, cy, cz) = ((w.a[0] + w.b[0]) / 2.0, (w.a[1] + w.b[1]) / 2.0, (w.bottom + w.top) / 2.0);
            let g = w.shade;
            writeln!(
                s,
                "    <geom name=\"wall{i}\" type=\"box\" size=\"{:.4} {:.4} {:.4}\" pos=\"{cx:.4} {cy:.4} {cz:.4}\" \
                 euler=\"0 0 {:.6}\" rgba=\"{g:.3} {g:.3} {g:.3} 1\"/>",
                len / 2.0 + cfg.wall_mm / 2.0,
                cfg.wall_mm / 2.0,
                (w.top - w.bottom) / 2.0,
                dy.atan2(dx)
            )
            .unwrap();
        }
        let [x0, y0, x1, y1] = self.bounds;
        writeln!(
            s,
            "    <geom name=\"ceiling\" type=\"box\" size=\"{:.4} {:.4} {:.4}\" pos=\"{:.4} {:.4} {:.4}\" rgba=\"0.2 0.2 0.2 1\"/>",
            (x1 - x0) / 2.0 + 1.0,
            (y1 - y0) / 2.0 + 1.0,
            cfg.wall_mm / 2.0,
            (x0 + x1) / 2.0,
            (y0 + y1) / 2.0,
            self.ceiling + cfg.wall_mm / 2.0
        )
        .unwrap();
        s.push_str("  </worldbody>\n</mujoco>\n");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flyplay_wad::test_map;

    #[test]
    fn finds_sectors_by_point() {
        let m = test_map();
        assert_eq!(sector_at(&m, 64.0, 128.0), Some(0));
        assert_eq!(sector_at(&m, 400.0, 128.0), Some(1));
        assert_eq!(sector_at(&m, 400.0, 20.0), None);
    }

    #[test]
    fn the_test_room_becomes_walls_around_the_start() {
        let mut m = test_map();
        // Flatten the corridor so the section takes it in.
        m.sectors[1].floor = 0;
        let cfg = ArenaConfig::default();
        let s = build(&m, &cfg).unwrap();
        assert_eq!(s.sectors, BTreeSet::from([0, 1]));
        // The opening is not a wall; the room's two east wall parts stay separate
        // (the opening lies between them); everything else is one wall per side.
        assert_eq!(s.walls.len(), 8, "{:#?}", s.walls);
        // The start (64, 128) is the origin; the room's west wall runs 64 units behind it.
        let west = s
            .walls
            .iter()
            .find(|w| (w.a[0] + 4.0).abs() < 1e-3 && (w.b[0] + 4.0).abs() < 1e-3)
            .expect("west wall at x = -4 mm");
        assert!((west.a[1] - west.b[1]).abs() > 15.9);
        assert!((s.ceiling - 8.0).abs() < 1e-4, "128 units at 16 per mm");
        assert_eq!(s.items.len(), 2, "the medikit and the imp");
        // Spots are on free floor: inside the room or corridor and 2 mm from any wall.
        assert!(!s.spots.is_empty());
        assert!(s.spots.contains(&[0.0, 0.0]), "the start is free floor");
        for p in &s.spots {
            assert!(s.walls.iter().all(|w| to_segment(*p, w.a, w.b) >= 2.0));
            assert!(p[0] >= s.bounds[0] && p[0] <= s.bounds[2] && p[1] >= s.bounds[1] && p[1] <= s.bounds[3]);
        }
        let xml = s.mjcf(&cfg);
        assert_eq!(xml.matches("<geom").count(), 9);
    }

    #[test]
    fn raised_floors_are_refused_and_walls_merge() {
        // The corridor's floor is 16 units up: flat sections stop at the step, which
        // becomes a wall; with `flat` off it would join, but raised floors aren't built yet.
        let flat = build(&test_map(), &ArenaConfig::default()).unwrap();
        assert_eq!(flat.sectors, BTreeSet::from([0]));
        assert!(build(&test_map(), &ArenaConfig { flat: false, ..Default::default() }).is_err());
        let w = |a: [f32; 2], b: [f32; 2]| Wall { a, b, bottom: 0.0, top: 1.0, shade: 1.0 };
        let merged =
            merge_collinear(vec![w([0.0, 0.0], [1.0, 0.0]), w([1.0, 0.0], [3.0, 0.0]), w([3.0, 0.0], [3.0, 2.0])]);
        assert_eq!(merged.len(), 2);
        assert!(merged.contains(&w([0.0, 0.0], [3.0, 0.0])));
    }
}
