//! Batched, headless, seeded Snake.
//!
//! [`Batch`] steps N independent boards in one call. Every board layout and
//! food sequence comes from a seed, so any game can be replayed exactly.
//! The snake turns relative to its heading: left, straight or right.

mod render;

use std::collections::VecDeque;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

pub use render::{render_ascii, View};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Action {
    Left = 0,
    Straight = 1,
    Right = 2,
}

impl Action {
    pub const ALL: [Action; 3] = [Action::Left, Action::Straight, Action::Right];
}

/// Heading as 0 = up, 1 = right, 2 = down, 3 = left (clockwise).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dir(pub u8);

impl Dir {
    pub fn delta(self) -> (i32, i32) {
        [(0, -1), (1, 0), (0, 1), (-1, 0)][self.0 as usize & 3]
    }

    pub fn turn(self, a: Action) -> Dir {
        match a {
            Action::Left => Dir((self.0 + 3) & 3),
            Action::Straight => self,
            Action::Right => Dir((self.0 + 1) & 3),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GameConfig {
    pub width: usize,
    pub height: usize,
    pub start_length: usize,
    pub food_reward: f32,
    pub death_reward: f32,
    /// Charged on every tick that doesn't eat, so circling forever costs.
    pub tick_cost: f32,
    /// A game ends if this many ticks pass without food, plus `timeout_per_length` per segment.
    pub timeout_base: u32,
    pub timeout_per_length: u32,
}

impl Default for GameConfig {
    fn default() -> Self {
        GameConfig {
            width: 16,
            height: 16,
            start_length: 3,
            food_reward: 1.0,
            death_reward: -1.0,
            tick_cost: 0.01,
            timeout_base: 100,
            timeout_per_length: 10,
        }
    }
}

/// Number of layouts. Layouts 0..10 (A–J) are for training, 10..15 (K–O) are held out.
pub const N_LAYOUTS: u32 = 15;
pub const TRAIN_LAYOUTS: std::ops::Range<u32> = 0..10;
pub const HELD_OUT_LAYOUTS: std::ops::Range<u32> = 10..15;

pub fn layout_name(id: u32) -> char {
    (b'A' + id as u8) as char
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cell {
    Empty = 0,
    Wall = 1,
    Body = 2,
    Food = 3,
}

/// Wall map for one layout: an edge wall on every layout, and from layout B
/// on, a few inner wall bars placed by the layout's own fixed seed.
pub fn layout_walls(cfg: &GameConfig, id: u32) -> Vec<bool> {
    let (w, h) = (cfg.width, cfg.height);
    let mut walls = vec![false; w * h];
    for x in 0..w {
        walls[x] = true;
        walls[(h - 1) * w + x] = true;
    }
    for y in 0..h {
        walls[y * w] = true;
        walls[y * w + w - 1] = true;
    }
    if id == 0 {
        return walls;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_0000 + id as u64);
    let bars = 1 + (id as usize % 4);
    let (cx, cy) = (w / 2, h / 2);
    let mut placed = 0;
    while placed < bars {
        let horizontal = rng.random_bool(0.5);
        let len = rng.random_range(2..=w.min(h) / 3);
        let x0 = rng.random_range(2..w - 2);
        let y0 = rng.random_range(2..h - 2);
        let cells: Vec<(usize, usize)> =
            (0..len).map(|k| if horizontal { (x0 + k, y0) } else { (x0, y0 + k) }).collect();
        // Keep bars off the edge band and away from the start area around the centre.
        let ok = cells
            .iter()
            .all(|&(x, y)| x >= 2 && y >= 2 && x < w - 2 && y < h - 2 && (x.abs_diff(cx) > 2 || y.abs_diff(cy) > 3));
        if ok {
            for (x, y) in cells {
                walls[y * w + x] = true;
            }
            placed += 1;
        }
    }
    walls
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepResult {
    pub reward: f32,
    pub ate: bool,
    pub died: bool,
    pub timed_out: bool,
}

impl StepResult {
    pub fn done(&self) -> bool {
        self.died || self.timed_out
    }
}

/// One game on one board.
#[derive(Clone, Debug)]
pub struct Game {
    pub cfg: GameConfig,
    pub layout: u32,
    pub seed: u64,
    walls: Vec<bool>,
    /// Head is at the front.
    pub body: VecDeque<(i32, i32)>,
    pub dir: Dir,
    pub food: Option<(i32, i32)>,
    rng: ChaCha8Rng,
    pub ticks: u32,
    pub ticks_since_food: u32,
    pub food_eaten: u32,
    pub done: bool,
    pub total_reward: f32,
}

impl Game {
    pub fn new(cfg: GameConfig, layout: u32, seed: u64) -> Game {
        let walls = layout_walls(&cfg, layout);
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ ((layout as u64) << 48));
        let (cx, cy) = (cfg.width as i32 / 2, cfg.height as i32 / 2);
        let dir = Dir(rng.random_range(0..4));
        let (dx, dy) = dir.delta();
        let body: VecDeque<(i32, i32)> = (0..cfg.start_length as i32).map(|k| (cx - dx * k, cy - dy * k)).collect();
        let mut g = Game {
            cfg,
            layout,
            seed,
            walls,
            body,
            dir,
            food: None,
            rng,
            ticks: 0,
            ticks_since_food: 0,
            food_eaten: 0,
            done: false,
            total_reward: 0.0,
        };
        g.place_food();
        g
    }

    pub fn head(&self) -> (i32, i32) {
        self.body[0]
    }

    pub fn len(&self) -> usize {
        self.body.len()
    }

    pub fn is_empty(&self) -> bool {
        self.body.is_empty()
    }

    pub fn in_bounds(&self, (x, y): (i32, i32)) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.cfg.width && (y as usize) < self.cfg.height
    }

    /// What is at a cell. Anything off the board reads as wall.
    pub fn cell(&self, p: (i32, i32)) -> Cell {
        if !self.in_bounds(p) || self.walls[p.1 as usize * self.cfg.width + p.0 as usize] {
            Cell::Wall
        } else if self.food == Some(p) {
            Cell::Food
        } else if self.body.contains(&p) {
            Cell::Body
        } else {
            Cell::Empty
        }
    }

    fn place_food(&mut self) {
        let free: Vec<(i32, i32)> = (0..self.cfg.height as i32)
            .flat_map(|y| (0..self.cfg.width as i32).map(move |x| (x, y)))
            .filter(|&p| !self.walls[p.1 as usize * self.cfg.width + p.0 as usize] && !self.body.contains(&p))
            .collect();
        self.food = (!free.is_empty()).then(|| free[self.rng.random_range(0..free.len())]);
    }

    pub fn step(&mut self, a: Action) -> StepResult {
        if self.done {
            return StepResult::default();
        }
        self.dir = self.dir.turn(a);
        let (dx, dy) = self.dir.delta();
        let (hx, hy) = self.head();
        let next = (hx + dx, hy + dy);
        self.ticks += 1;

        let eats = self.food == Some(next);
        // The tail moves away this tick unless the snake grows, so its cell is safe.
        let tail = *self.body.back().unwrap();
        let hits_body = self.body.contains(&next) && (eats || next != tail);
        let hits_wall = !self.in_bounds(next) || self.walls[next.1 as usize * self.cfg.width + next.0 as usize];

        let mut r = StepResult::default();
        if hits_wall || hits_body {
            r.died = true;
            r.reward = self.cfg.death_reward;
        } else {
            self.body.push_front(next);
            if eats {
                r.ate = true;
                r.reward = self.cfg.food_reward;
                self.food_eaten += 1;
                self.ticks_since_food = 0;
                self.place_food();
                if self.food.is_none() {
                    // Board full: nothing left to eat.
                    r.timed_out = true;
                }
            } else {
                self.body.pop_back();
                r.reward = -self.cfg.tick_cost;
                self.ticks_since_food += 1;
                let limit = self.cfg.timeout_base + self.cfg.timeout_per_length * self.len() as u32;
                r.timed_out = self.ticks_since_food >= limit;
            }
        }
        self.done = r.done();
        self.total_reward += r.reward;
        r
    }
}

/// Many games stepped together. Finished games stay finished until reset.
pub struct Batch {
    pub games: Vec<Game>,
}

impl Batch {
    /// `B` games; game `i` plays layout `layouts[i % layouts.len()]` with seed `seed + i`.
    pub fn new(cfg: &GameConfig, b: usize, layouts: &[u32], seed: u64) -> Batch {
        assert!(!layouts.is_empty());
        let games =
            (0..b).map(|i| Game::new(cfg.clone(), layouts[i % layouts.len()], seed.wrapping_add(i as u64))).collect();
        Batch { games }
    }

    pub fn len(&self) -> usize {
        self.games.len()
    }

    pub fn is_empty(&self) -> bool {
        self.games.is_empty()
    }

    pub fn all_done(&self) -> bool {
        self.games.iter().all(|g| g.done)
    }

    pub fn step(&mut self, actions: &[Action], out: &mut Vec<StepResult>) {
        assert_eq!(actions.len(), self.games.len());
        out.clear();
        out.extend(self.games.iter_mut().zip(actions).map(|(g, &a)| g.step(a)));
    }

    pub fn reset(&mut self, i: usize, seed: u64) {
        let g = &self.games[i];
        self.games[i] = Game::new(g.cfg.clone(), g.layout, seed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_are_fixed_and_differ() {
        let cfg = GameConfig::default();
        assert_eq!(layout_walls(&cfg, 3), layout_walls(&cfg, 3));
        let inner = |id| layout_walls(&cfg, id).iter().filter(|&&w| w).count();
        assert_eq!(inner(0), 4 * 15);
        for id in 1..N_LAYOUTS {
            assert!(inner(id) > inner(0), "layout {id} has no inner walls");
        }
        assert_ne!(layout_walls(&cfg, 1), layout_walls(&cfg, 2));
    }

    #[test]
    fn same_seed_same_game() {
        let cfg = GameConfig::default();
        let play = || {
            let mut g = Game::new(cfg.clone(), 4, 99);
            let mut trace = vec![];
            for t in 0..200 {
                if g.done {
                    break;
                }
                g.step(Action::ALL[(t * 7 % 5) % 3]);
                trace.push((g.head(), g.food));
            }
            trace
        };
        assert_eq!(play(), play());
    }

    #[test]
    fn driving_straight_hits_the_wall() {
        let mut g = Game::new(GameConfig::default(), 0, 1);
        let mut last = StepResult::default();
        for _ in 0..20 {
            if g.done {
                break;
            }
            g.food = None; // nothing to eat on the way
            last = g.step(Action::Straight);
        }
        assert!(last.died);
        assert_eq!(last.reward, -1.0);
    }

    #[test]
    fn eating_grows_and_rewards() {
        let mut g = Game::new(GameConfig::default(), 0, 2);
        let (hx, hy) = g.head();
        let (dx, dy) = g.dir.delta();
        g.food = Some((hx + dx, hy + dy));
        let r = g.step(Action::Straight);
        assert!(r.ate && !r.done());
        assert_eq!(r.reward, 1.0);
        assert_eq!(g.len(), 4);
        assert!(g.food.is_some() && g.food != Some(g.head()));
    }

    #[test]
    fn moving_into_the_tail_is_safe() {
        let mut g = Game::new(GameConfig { start_length: 4, ..GameConfig::default() }, 0, 3);
        g.food = None;
        g.body = VecDeque::from(vec![(5, 5), (6, 5), (6, 6), (5, 6)]);
        g.dir = Dir(3); // heading left; turning left points down into (5, 6), the tail
        let r = g.step(Action::Left);
        assert!(!r.died);
        assert_eq!(g.head(), (5, 6));
    }

    #[test]
    fn timeout_ends_a_circling_game() {
        let cfg = GameConfig { timeout_base: 10, timeout_per_length: 0, ..GameConfig::default() };
        let mut g = Game::new(cfg, 0, 5);
        let mut n = 0;
        while !g.done {
            g.food = Some((1, 1));
            // Circle in place: four right turns.
            g.step(Action::Right);
            n += 1;
        }
        assert_eq!(n, 10);
    }

    #[test]
    fn batch_steps_every_game() {
        let mut b = Batch::new(&GameConfig::default(), 8, &[0, 1, 2], 0);
        let mut out = vec![];
        b.step(&[Action::Straight; 8], &mut out);
        assert_eq!(out.len(), 8);
        assert!(b.games.iter().all(|g| g.ticks == 1));
        assert_eq!(b.games[4].layout, 1);
    }
}
