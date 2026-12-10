//! Read Doom-format maps from a WAD file: the directory, then one map's VERTEXES,
//! LINEDEFS, SIDEDEFS, SECTORS and THINGS lumps. Nothing else (no textures yet,
//! no BSP nodes, no Hexen format).
//!
//! A WAD is a 12-byte header (`IWAD` or `PWAD`, lump count, directory offset), the
//! lumps, and a directory of 16-byte entries (offset, size, 8-byte name). A map is a
//! marker lump (`MAP01`, `E1M1`, …) followed by its data lumps.

use anyhow::{bail, ensure, Context, Result};

/// A lump's place in the file.
#[derive(Clone, Debug, PartialEq)]
pub struct Lump {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

pub struct Wad {
    data: Vec<u8>,
    pub lumps: Vec<Lump>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub x: i16,
    pub y: i16,
}

/// A wall between two vertices. `front` is the sidedef on its right going from `v1`
/// to `v2`; `back` the one on its left, if any (a two-sided line between sectors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Linedef {
    pub v1: u16,
    pub v2: u16,
    pub flags: i16,
    pub special: i16,
    pub tag: i16,
    pub front: Option<u16>,
    pub back: Option<u16>,
}

impl Linedef {
    /// Blocks the player: Doom's flag bit 0.
    pub fn blocking(&self) -> bool {
        self.flags & 1 != 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sidedef {
    pub x_offset: i16,
    pub y_offset: i16,
    pub upper: String,
    pub lower: String,
    pub middle: String,
    pub sector: u16,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sector {
    pub floor: i16,
    pub ceiling: i16,
    pub floor_flat: String,
    pub ceiling_flat: String,
    /// 0 (dark) to 255 (bright).
    pub light: i16,
    /// Damaging floors (nukage, lava) have specials 4, 5, 7, 11 and 16.
    pub special: i16,
    pub tag: i16,
}

impl Sector {
    /// A floor that hurts to stand on (nukage, slime or lava).
    pub fn damaging(&self) -> bool {
        matches!(self.special, 4 | 5 | 7 | 11 | 16)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thing {
    pub x: i16,
    pub y: i16,
    /// Facing, in degrees counter-clockwise from east.
    pub angle: i16,
    /// Doom's thing type number, such as 1 (player 1 start) or 2012 (medikit).
    pub kind: i16,
    pub flags: i16,
}

/// What a thing type is, for the ones the fly's world uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThingClass {
    PlayerStart,
    Health,
    Monster,
    Other,
}

impl Thing {
    pub fn class(&self) -> ThingClass {
        match self.kind {
            1 => ThingClass::PlayerStart,
            // Stimpack, medikit, health bonus, soulsphere.
            2011..=2014 => ThingClass::Health,
            // Zombieman, shotgun guy, imp, demon, spectre, lost soul, cacodemon, baron,
            // chaingunner, hell knight, arachnotron, pain elemental, revenant, mancubus,
            // arch-vile, spider mastermind, cyberdemon, wolfenstein SS.
            3004 | 9 | 3001 | 3002 | 58 | 3006 | 3005 | 3003 | 65 | 69 | 68 | 71 | 66 | 67 | 64 | 7 | 16 | 84 => {
                ThingClass::Monster
            }
            _ => ThingClass::Other,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Map {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub linedefs: Vec<Linedef>,
    pub sidedefs: Vec<Sidedef>,
    pub sectors: Vec<Sector>,
    pub things: Vec<Thing>,
}

impl Map {
    /// Check every index points at something.
    pub fn validate(&self) -> Result<()> {
        for (i, l) in self.linedefs.iter().enumerate() {
            ensure!(
                (l.v1 as usize) < self.vertices.len() && (l.v2 as usize) < self.vertices.len(),
                "linedef {i}: vertex out of range"
            );
            for s in [l.front, l.back].into_iter().flatten() {
                ensure!((s as usize) < self.sidedefs.len(), "linedef {i}: sidedef {s} out of range");
            }
            ensure!(l.front.is_some(), "linedef {i} has no front side");
        }
        for (i, s) in self.sidedefs.iter().enumerate() {
            ensure!((s.sector as usize) < self.sectors.len(), "sidedef {i}: sector {} out of range", s.sector);
        }
        Ok(())
    }

    /// The sector a sidedef faces.
    pub fn sector_of(&self, side: u16) -> u16 {
        self.sidedefs[side as usize].sector
    }
}

fn name8(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).to_ascii_uppercase()
}

fn i16_at(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[i], b[i + 1]])
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn i32_at(b: &[u8], i: usize) -> i32 {
    i32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

const MAP_LUMPS: [&str; 10] =
    ["THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SEGS", "SSECTORS", "NODES", "SECTORS", "REJECT", "BLOCKMAP"];

impl Wad {
    pub fn open(path: &std::path::Path) -> Result<Wad> {
        let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Wad::from_bytes(data).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Wad> {
        ensure!(data.len() >= 12, "too short for a WAD header");
        let id = &data[..4];
        ensure!(id == b"IWAD" || id == b"PWAD", "not a WAD (starts {:?})", String::from_utf8_lossy(id));
        let n = i32_at(&data, 4);
        let dir = i32_at(&data, 8);
        ensure!(n >= 0 && dir >= 0, "negative lump count or directory offset");
        let (n, dir) = (n as usize, dir as usize);
        ensure!(dir + 16 * n <= data.len(), "directory runs past the end of the file");
        let mut lumps = Vec::with_capacity(n);
        for k in 0..n {
            let e = dir + 16 * k;
            let (offset, size) = (i32_at(&data, e), i32_at(&data, e + 4));
            ensure!(
                offset >= 0 && size >= 0 && (offset as usize + size as usize) <= data.len(),
                "lump {k} runs past the end of the file"
            );
            lumps.push(Lump { name: name8(&data[e + 8..e + 16]), offset: offset as usize, size: size as usize });
        }
        Ok(Wad { data, lumps })
    }

    pub fn bytes(&self, lump: &Lump) -> &[u8] {
        &self.data[lump.offset..lump.offset + lump.size]
    }

    /// Map marker names, in file order: lumps followed by a THINGS lump.
    pub fn maps(&self) -> Vec<String> {
        self.lumps
            .windows(2)
            .filter(|w| w[1].name == "THINGS" && !MAP_LUMPS.contains(&w[0].name.as_str()))
            .map(|w| w[0].name.clone())
            .collect()
    }

    /// Read map `name` (such as `MAP01` or `E1M1`).
    pub fn map(&self, name: &str) -> Result<Map> {
        let name = name.to_ascii_uppercase();
        let start = self
            .lumps
            .iter()
            .position(|l| l.name == name)
            .with_context(|| format!("no map {name}; maps here: {:?}", self.maps()))?;
        let find = |want: &str| -> Result<&[u8]> {
            // A map's lumps follow its marker until the next marker.
            for l in &self.lumps[start + 1..] {
                if l.name == want {
                    return Ok(self.bytes(l));
                }
                if !MAP_LUMPS.contains(&l.name.as_str())
                    && !["BEHAVIOR", "SCRIPTS", "GL_VERT"].contains(&l.name.as_str())
                {
                    break;
                }
            }
            bail!("map {name} has no {want} lump")
        };
        let records = |b: &[u8], size: usize, what: &str| -> Result<usize> {
            ensure!(b.len().is_multiple_of(size), "{what} lump is {} bytes, not a multiple of {size}", b.len());
            Ok(b.len() / size)
        };
        let b = find("VERTEXES")?;
        let vertices =
            (0..records(b, 4, "VERTEXES")?).map(|i| Vertex { x: i16_at(b, 4 * i), y: i16_at(b, 4 * i + 2) }).collect();
        let b = find("LINEDEFS")?;
        let side = |v: u16| (v != 0xFFFF).then_some(v);
        let linedefs = (0..records(b, 14, "LINEDEFS")?)
            .map(|i| {
                let r = 14 * i;
                Linedef {
                    v1: u16_at(b, r),
                    v2: u16_at(b, r + 2),
                    flags: i16_at(b, r + 4),
                    special: i16_at(b, r + 6),
                    tag: i16_at(b, r + 8),
                    front: side(u16_at(b, r + 10)),
                    back: side(u16_at(b, r + 12)),
                }
            })
            .collect();
        let b = find("SIDEDEFS")?;
        let sidedefs = (0..records(b, 30, "SIDEDEFS")?)
            .map(|i| {
                let r = 30 * i;
                Sidedef {
                    x_offset: i16_at(b, r),
                    y_offset: i16_at(b, r + 2),
                    upper: name8(&b[r + 4..r + 12]),
                    lower: name8(&b[r + 12..r + 20]),
                    middle: name8(&b[r + 20..r + 28]),
                    sector: u16_at(b, r + 28),
                }
            })
            .collect();
        let b = find("SECTORS")?;
        let sectors = (0..records(b, 26, "SECTORS")?)
            .map(|i| {
                let r = 26 * i;
                Sector {
                    floor: i16_at(b, r),
                    ceiling: i16_at(b, r + 2),
                    floor_flat: name8(&b[r + 4..r + 12]),
                    ceiling_flat: name8(&b[r + 12..r + 20]),
                    light: i16_at(b, r + 20),
                    special: i16_at(b, r + 22),
                    tag: i16_at(b, r + 24),
                }
            })
            .collect();
        let b = find("THINGS")?;
        let things = (0..records(b, 10, "THINGS")?)
            .map(|i| {
                let r = 10 * i;
                Thing {
                    x: i16_at(b, r),
                    y: i16_at(b, r + 2),
                    angle: i16_at(b, r + 4),
                    kind: i16_at(b, r + 6),
                    flags: i16_at(b, r + 8),
                }
            })
            .collect();
        let map = Map { name, vertices, linedefs, sidedefs, sectors, things };
        map.validate()?;
        Ok(map)
    }
}

/// Write a WAD holding `lumps` (name, bytes): for tests and hand-made maps.
pub fn write_wad(lumps: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = b"PWAD".to_vec();
    out.extend((lumps.len() as i32).to_le_bytes());
    let body: usize = lumps.iter().map(|(_, b)| b.len()).sum();
    out.extend(((12 + body) as i32).to_le_bytes());
    let mut dir = vec![];
    for (name, b) in lumps {
        dir.extend((out.len() as i32).to_le_bytes());
        dir.extend((b.len() as i32).to_le_bytes());
        let mut n = [0u8; 8];
        n[..name.len()].copy_from_slice(name.as_bytes());
        dir.extend(n);
        out.extend(b);
    }
    out.extend(dir);
    out
}

/// Encode a map's lumps in Doom format (the inverse of [`Wad::map`]), marker first.
pub fn map_lumps(map: &Map) -> Vec<(String, Vec<u8>)> {
    let name8 = |s: &str| {
        let mut n = [0u8; 8];
        n[..s.len().min(8)].copy_from_slice(&s.as_bytes()[..s.len().min(8)]);
        n
    };
    let mut things = vec![];
    for t in &map.things {
        for v in [t.x, t.y, t.angle, t.kind, t.flags] {
            things.extend(v.to_le_bytes());
        }
    }
    let mut lines = vec![];
    for l in &map.linedefs {
        lines.extend(l.v1.to_le_bytes());
        lines.extend(l.v2.to_le_bytes());
        for v in [l.flags, l.special, l.tag] {
            lines.extend(v.to_le_bytes());
        }
        lines.extend(l.front.unwrap_or(0xFFFF).to_le_bytes());
        lines.extend(l.back.unwrap_or(0xFFFF).to_le_bytes());
    }
    let mut sides = vec![];
    for s in &map.sidedefs {
        sides.extend(s.x_offset.to_le_bytes());
        sides.extend(s.y_offset.to_le_bytes());
        for t in [&s.upper, &s.lower, &s.middle] {
            sides.extend(name8(t));
        }
        sides.extend(s.sector.to_le_bytes());
    }
    let mut verts = vec![];
    for v in &map.vertices {
        verts.extend(v.x.to_le_bytes());
        verts.extend(v.y.to_le_bytes());
    }
    let mut secs = vec![];
    for s in &map.sectors {
        secs.extend(s.floor.to_le_bytes());
        secs.extend(s.ceiling.to_le_bytes());
        secs.extend(name8(&s.floor_flat));
        secs.extend(name8(&s.ceiling_flat));
        for v in [s.light, s.special, s.tag] {
            secs.extend(v.to_le_bytes());
        }
    }
    vec![
        (map.name.clone(), vec![]),
        ("THINGS".into(), things),
        ("LINEDEFS".into(), lines),
        ("SIDEDEFS".into(), sides),
        ("VERTEXES".into(), verts),
        ("SECTORS".into(), secs),
    ]
}

/// A hand-made test map: a 256 × 256 room (sector 0) with a 64-unit-wide corridor
/// (sector 1, floor 16 higher, a nukage floor) leading east, a player start and a
/// medikit in the room, and an imp at the far end of the corridor.
pub fn test_map() -> Map {
    let v = |x, y| Vertex { x, y };
    // Room 0..256 square; corridor from x 256 to 512, y 96 to 160.
    let vertices = vec![v(0, 0), v(256, 0), v(256, 96), v(256, 160), v(256, 256), v(0, 256), v(512, 96), v(512, 160)];
    let side = |sector: u16, middle: &str| Sidedef {
        x_offset: 0,
        y_offset: 0,
        upper: "-".into(),
        lower: "-".into(),
        middle: middle.into(),
        sector,
    };
    // Sidedefs 0-4 face the room, 5-7 face the corridor; 8 and 9 are the opening's two sides.
    let mut sidedefs: Vec<Sidedef> = (0..5).map(|_| side(0, "STARTAN3")).collect();
    sidedefs.extend((0..3).map(|_| side(1, "BROWN1")));
    sidedefs.push(side(0, "-"));
    sidedefs.push(side(1, "-"));
    let line = |v1, v2, front, back: Option<u16>| Linedef {
        v1,
        v2,
        flags: if back.is_some() { 4 } else { 1 },
        special: 0,
        tag: 0,
        front: Some(front),
        back,
    };
    // Room walls clockwise (Doom's front side is on the right).
    let linedefs = vec![
        line(5, 4, 0, None),    // north wall
        line(4, 3, 1, None),    // east wall, upper part
        line(2, 1, 2, None),    // east wall, lower part
        line(1, 0, 3, None),    // south wall
        line(0, 5, 4, None),    // west wall
        line(3, 7, 5, None),    // corridor north wall
        line(7, 6, 6, None),    // corridor east end
        line(6, 2, 7, None),    // corridor south wall
        line(3, 2, 8, Some(9)), // the opening, two-sided
    ];
    let sector = |floor, flat: &str, light, special| Sector {
        floor,
        ceiling: 128,
        floor_flat: flat.into(),
        ceiling_flat: "CEIL3_5".into(),
        light,
        special,
        tag: 0,
    };
    let sectors = vec![sector(0, "FLOOR4_8", 192, 0), sector(16, "NUKAGE1", 128, 7)];
    let thing = |x, y, kind| Thing { x, y, angle: 0, kind, flags: 7 };
    let things = vec![thing(64, 128, 1), thing(192, 192, 2012), thing(480, 128, 3001)];
    Map { name: "MAP01".into(), vertices, linedefs, sidedefs, sectors, things }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_wad() -> Wad {
        let lumps = map_lumps(&test_map());
        let refs: Vec<(&str, Vec<u8>)> = lumps.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        Wad::from_bytes(write_wad(&refs)).unwrap()
    }

    #[test]
    fn hand_made_map_round_trips() {
        let wad = test_wad();
        assert_eq!(wad.maps(), vec!["MAP01".to_string()]);
        let m = wad.map("map01").unwrap();
        assert_eq!(m, test_map());
        assert_eq!(m.vertices.len(), 8);
        assert_eq!(m.linedefs[8].back, Some(9));
        assert!(m.linedefs[0].blocking() && !m.linedefs[8].blocking());
        assert!(m.sectors[1].damaging() && !m.sectors[0].damaging());
        let classes: Vec<ThingClass> = m.things.iter().map(|t| t.class()).collect();
        assert_eq!(classes, vec![ThingClass::PlayerStart, ThingClass::Health, ThingClass::Monster]);
        assert_eq!(m.sector_of(m.linedefs[8].back.unwrap()), 1);
    }

    #[test]
    fn bad_files_are_errors() {
        assert!(Wad::from_bytes(b"nope".to_vec()).is_err());
        assert!(Wad::from_bytes(b"PWAD\x05\0\0\0\x0c\0\0\0".to_vec()).is_err(), "directory past the end");
        assert!(test_wad().map("E1M1").is_err());
        // A sidedef pointing at a missing sector.
        let mut m = test_map();
        m.sidedefs[0].sector = 9;
        assert!(m.validate().is_err());
    }
}
