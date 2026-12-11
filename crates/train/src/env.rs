//! The game side of the loop, so rollouts, evolution and the controls run on
//! any game: Snake now, Doom later.
//!
//! An environment holds a batch of games, one per brain. Each tick it gives
//! every game's 32 × 32 grey image and takes one turn per game: `-1` left,
//! `0` straight, `1` right. What "straight" means is up to the game (keep
//! heading in Snake, move forward in Doom's health gathering).

use flyplay_brain::Turn;
use flyplay_snake::{Action, Batch, GameConfig, StepResult, View};

/// What one tick did to one game.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Outcome {
    pub reward: f32,
    /// Picked up food (Snake) or a medkit (Doom).
    pub got_food: bool,
    pub died: bool,
    /// The game is over, by death or by timeout.
    pub done: bool,
    /// Something to punish happened this tick (SuperTuxKart: the kart is off road). Drives the
    /// punishment dopamine neurons in Stage B; never seen by the eyes or the steering.
    pub punished: bool,
}

/// Running totals for one game.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GameSummary {
    /// Layout or scenario number.
    pub level: u32,
    pub food: u32,
    /// Snake length; games without one report 0.
    pub length: usize,
    pub ticks: u32,
    pub reward: f32,
}

pub trait Env {
    /// Games in the batch.
    fn batch(&self) -> usize;
    /// Side of the square image, in pixels.
    fn image_side(&self) -> usize;
    /// Start a new game in every slot; slot `b` uses seed `seed + b`.
    fn reset_all(&mut self, seed: u64);
    /// Start a new game in slot `b` only.
    fn reset(&mut self, b: usize, seed: u64);
    /// Start a new game in every slot, slot `b` on `seeds[b]`. Giving every slot the same
    /// seed lets a population of brains play the same episode.
    fn reset_each(&mut self, seeds: &[u64]) {
        assert_eq!(seeds.len(), self.batch());
        for (b, &s) in seeds.iter().enumerate() {
            self.reset(b, s);
        }
    }
    fn done(&self, b: usize) -> bool;
    /// Write game `b`'s image into `out` (`image_side²` values, row-major, 0 to 1).
    fn render(&self, b: usize, out: &mut [f32]);
    /// Advance every game one tick. Games already over ignore their turn.
    fn step(&mut self, turns: &[Turn], out: &mut Vec<Outcome>);
    fn summary(&self, b: usize) -> GameSummary;

    fn all_done(&self) -> bool {
        (0..self.batch()).all(|b| self.done(b))
    }
}

/// Snake as an [`Env`]: a batch of boards seen through the egocentric view.
pub struct SnakeEnv {
    pub cfg: GameConfig,
    pub view: View,
    pub layouts: Vec<u32>,
    pub games: Batch,
    steps: Vec<StepResult>,
    actions: Vec<Action>,
}

impl SnakeEnv {
    /// `n` games; game `b` plays `layouts[b % layouts.len()]`.
    pub fn new(cfg: GameConfig, view: View, layouts: Vec<u32>, n: usize) -> SnakeEnv {
        let games = Batch::new(&cfg, n, &layouts, 0);
        SnakeEnv { cfg, view, layouts, games, steps: Vec::with_capacity(n), actions: vec![Action::Straight; n] }
    }
}

pub fn turn_to_action(t: Turn) -> Action {
    match t.signum() {
        -1 => Action::Left,
        1 => Action::Right,
        _ => Action::Straight,
    }
}

impl Env for SnakeEnv {
    fn batch(&self) -> usize {
        self.games.len()
    }

    fn image_side(&self) -> usize {
        self.view.size
    }

    fn reset_all(&mut self, seed: u64) {
        self.games = Batch::new(&self.cfg, self.games.len(), &self.layouts, seed);
    }

    fn reset(&mut self, b: usize, seed: u64) {
        self.games.reset(b, seed);
    }

    fn done(&self, b: usize) -> bool {
        self.games.games[b].done
    }

    fn render(&self, b: usize, out: &mut [f32]) {
        self.view.render(&self.games.games[b], out);
    }

    fn step(&mut self, turns: &[Turn], out: &mut Vec<Outcome>) {
        for (a, &t) in self.actions.iter_mut().zip(turns) {
            *a = turn_to_action(t);
        }
        self.games.step(&self.actions, &mut self.steps);
        out.clear();
        out.extend(self.steps.iter().map(|r| Outcome {
            reward: r.reward,
            got_food: r.ate,
            died: r.died,
            done: r.done(),
            punished: false,
        }));
    }

    fn summary(&self, b: usize) -> GameSummary {
        let g = &self.games.games[b];
        GameSummary { level: g.layout, food: g.food_eaten, length: g.len(), ticks: g.ticks, reward: g.total_reward }
    }

    fn all_done(&self) -> bool {
        self.games.all_done()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snake_env_matches_the_batch_it_wraps() {
        let cfg = GameConfig::default();
        let mut env = SnakeEnv::new(cfg.clone(), View::default(), vec![0, 3], 4);
        env.reset_all(9);
        let mut direct = Batch::new(&cfg, 4, &[0, 3], 9);
        let (mut out, mut steps) = (vec![], vec![]);
        let turns: [Turn; 4] = [-1, 0, 1, 0];
        let actions: Vec<Action> = turns.iter().map(|&t| turn_to_action(t)).collect();
        for _ in 0..30 {
            env.step(&turns, &mut out);
            direct.step(&actions, &mut steps);
            for (o, s) in out.iter().zip(&steps) {
                assert_eq!((o.reward, o.got_food, o.died, o.done), (s.reward, s.ate, s.died, s.done()));
            }
        }
        for (b, g) in direct.games.iter().enumerate() {
            assert_eq!(env.summary(b).ticks, g.ticks);
            assert_eq!(env.summary(b).level, g.layout);
        }
        let mut img = vec![0.0; env.image_side().pow(2)];
        env.render(1, &mut img);
        assert!(img.iter().any(|&v| v > 0.0));
    }
}
