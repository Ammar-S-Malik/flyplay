//! Egocentric renderer: what the snake's head would see.
//!
//! The image is rotated so the snake's heading is always up. The head sits
//! near the bottom centre, so most of the view is ahead. Each board cell
//! covers `cell_px` × `cell_px` pixels; anything off the board reads as wall.

use serde::{Deserialize, Serialize};

use crate::{Cell, Game};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct View {
    /// Image width and height in pixels.
    pub size: usize,
    pub cell_px: usize,
    /// Cells visible behind the head.
    pub cells_behind: usize,
    pub empty: f32,
    pub body: f32,
    pub wall: f32,
    pub food: f32,
}

impl Default for View {
    fn default() -> Self {
        // 32 px at 4 px per cell: 8 × 8 cells, 6 ahead, 1 behind.
        View { size: 32, cell_px: 4, cells_behind: 1, empty: 0.0, body: 0.35, wall: 0.65, food: 1.0 }
    }
}

impl View {
    pub fn pixels(&self) -> usize {
        self.size * self.size
    }

    pub fn brightness(&self, c: Cell) -> f32 {
        match c {
            Cell::Empty => self.empty,
            Cell::Body => self.body,
            Cell::Wall => self.wall,
            Cell::Food => self.food,
        }
    }

    /// Board offset `(forward, right)` in cells for pixel `(px, py)`, head at `(0, 0)`.
    pub fn cell_offset(&self, px: usize, py: usize) -> (i32, i32) {
        let c = self.cell_px as f32;
        // Pixel centre of the head cell.
        let head_x = self.size as f32 / 2.0;
        let head_y = self.size as f32 - (self.cells_behind as f32 + 0.5) * c;
        let fwd = (head_y - (py as f32 + 0.5)) / c;
        let right = ((px as f32 + 0.5) - head_x) / c;
        (fwd.round() as i32, right.round() as i32)
    }

    /// Write the game's view into `out` (row-major, `size * size`).
    pub fn render(&self, g: &Game, out: &mut [f32]) {
        assert_eq!(out.len(), self.pixels());
        let (hx, hy) = g.head();
        let (fx, fy) = g.dir.delta();
        let (rx, ry) = (-fy, fx); // heading turned clockwise
                                  // Neighbouring pixels share a cell, so look each cell up once per row run.
        for py in 0..self.size {
            let mut last: Option<((i32, i32), f32)> = None;
            for px in 0..self.size {
                let (f, r) = self.cell_offset(px, py);
                let v = match last {
                    Some((k, v)) if k == (f, r) => v,
                    _ => {
                        let p = (hx + f * fx + r * rx, hy + f * fy + r * ry);
                        let v = self.brightness(g.cell(p));
                        last = Some(((f, r), v));
                        v
                    }
                };
                out[py * self.size + px] = v;
            }
        }
    }
}

/// Top-down text picture of a board, for logs and debugging.
pub fn render_ascii(g: &Game) -> String {
    let mut s = String::new();
    for y in 0..g.cfg.height as i32 {
        for x in 0..g.cfg.width as i32 {
            let ch = if g.head() == (x, y) {
                ['^', '>', 'v', '<'][g.dir.0 as usize]
            } else {
                match g.cell((x, y)) {
                    Cell::Empty => '.',
                    Cell::Wall => '#',
                    Cell::Body => 'o',
                    Cell::Food => '*',
                }
            };
            s.push(ch);
        }
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dir, GameConfig};
    use std::collections::VecDeque;

    fn game(dir: u8) -> Game {
        let mut g = Game::new(GameConfig::default(), 0, 0);
        g.body = VecDeque::from(vec![(8, 8), (8, 9), (8, 10)]);
        g.dir = Dir(dir);
        g.food = None;
        g
    }

    fn at(v: &View, img: &[f32], fwd: i32, right: i32) -> f32 {
        for py in 0..v.size {
            for px in 0..v.size {
                if v.cell_offset(px, py) == (fwd, right) {
                    return img[py * v.size + px];
                }
            }
        }
        panic!("cell ({fwd}, {right}) not in view");
    }

    #[test]
    fn head_cell_is_four_by_four() {
        let v = View::default();
        let n =
            (0..v.size).flat_map(|y| (0..v.size).map(move |x| (x, y))).filter(|&(x, y)| v.cell_offset(x, y) == (0, 0));
        assert_eq!(n.count(), 16);
    }

    #[test]
    fn view_rotates_with_heading() {
        let v = View::default();
        let mut img = vec![0.0; v.pixels()];
        for (dir, food) in [(0, (8, 6)), (1, (10, 8)), (2, (8, 10)), (3, (6, 8))] {
            let mut g = game(dir);
            g.body = VecDeque::from(vec![(8, 8)]);
            g.food = Some(food);
            v.render(&g, &mut img);
            // Food two cells straight ahead always appears straight ahead.
            assert_eq!(at(&v, &img, 2, 0), v.food, "heading {dir}");
        }
        // Heading up, food to the board's right shows on the right of the image.
        let mut g = game(0);
        g.food = Some((10, 8));
        v.render(&g, &mut img);
        assert_eq!(at(&v, &img, 0, 2), v.food);
        assert_eq!(at(&v, &img, 0, -2), v.empty);
        assert_eq!(at(&v, &img, -1, 0), v.body);
    }

    #[test]
    fn off_board_is_wall() {
        let v = View::default();
        let mut g = game(0);
        g.body = VecDeque::from(vec![(8, 2)]);
        let mut img = vec![0.0; v.pixels()];
        v.render(&g, &mut img);
        assert_eq!(at(&v, &img, 2, 0), v.wall); // y = 0 is the edge wall
        assert_eq!(at(&v, &img, 5, 0), v.wall); // off the board
        assert_eq!(at(&v, &img, 1, 0), v.empty);
    }

    #[test]
    fn ascii_shows_board() {
        let g = game(0);
        let s = render_ascii(&g);
        assert_eq!(s.lines().count(), 16);
        assert_eq!(s.lines().nth(8).unwrap().chars().nth(8), Some('^'));
    }
}
