"""Checks of the flapping game: edge cases of the rules, then the expert and simple baselines over 30 lives.

The expert must reach the 79-pillar cap in every life on the training settings; if it can't, the rules or
the expert are wrong.

  data/flyvis-env/Scripts/python.exe -I python/flybrain/flap/test_game.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import game  # noqa: E402
from game import Game, expert  # noqa: E402


def play(rules: game.Rules, policy, lives: int = 30, seed0: int = 1000) -> np.ndarray:
    g = Game(lives, rules)
    g.reset(range(lives), range(seed0, seed0 + lives))
    gen = torch.Generator().manual_seed(seed0)
    while not g.done.all():
        g.step(policy(g, gen))
    return g.score.numpy()


def rule_checks() -> None:
    r = game.TRAINING
    c = game.layout(5, r)
    assert c.min() >= 135 and c.max() <= 265, "gap centres outside the margins"
    assert np.all(np.abs(np.diff(c)) <= 60 + 1e-9), "gap moved more than the shift"
    assert np.array_equal(c, game.layout(5, r)), "layouts must be reproducible"
    # Gliding from the start: the fly falls to the ground and crashes before the first pillar.
    g = Game(1, r)
    g.reset([0], [5])
    while not g.done.all():
        g.step(torch.zeros(1))
    assert g.crashed[0] and g.score[0] == 0 and g.y[0] + r.radius >= r.ground - 1
    # Flapping as often as allowed: the fly hits the ceiling.
    g.reset([0], [5])
    while not g.done.all():
        g.step(torch.ones(1))
    assert g.crashed[0] and g.y[0] - r.radius <= 1
    # Cooldown: two flaps 40 ms apart, the second refused; 120 ms apart, allowed.
    g.reset([0], [5])
    assert g.flap(torch.ones(1))[0]
    g.advance(40)
    assert not g.flap(torch.ones(1))[0]
    g.advance(80)
    assert g.flap(torch.ones(1))[0]
    print("rule checks passed")


def summary(name: str, s: np.ndarray) -> str:
    return (f"{name:<34} mean {s.mean():5.1f}  median {np.median(s):5.1f}  best {s.max():3.0f}  "
            f"at cap {(s >= 79).sum():2d}  at zero {(s == 0).sum():2d}")


def main() -> None:
    rule_checks()
    hover_every = 8  # decisions between flaps for a blind flapper; set below by search

    def blind(k):
        def pol(g, gen):
            return torch.as_tensor((g.t / g.r.decision_ms).round() % k == 0)
        return pol

    # The blind flapper: the best fixed rhythm (no vision), for the floor.
    best = max(range(2, 22), key=lambda k: (play(game.TRAINING, blind(k), lives=30).mean(), -k))
    hover_every = best
    rows = []
    for name, rules in (("training", game.TRAINING), ("original", game.ORIGINAL), ("easy", game.EASY)):
        rows.append(summary(f"expert, {name}", play(rules, lambda g, gen: expert(g))))
    rows.append(summary("expert, training, unseen (seed 99..)", play(game.TRAINING, lambda g, gen: expert(g), seed0=99)))
    rows.append(summary(f"blind rhythm (every {hover_every}), training",
                        play(game.TRAINING, blind(hover_every))))
    rows.append(summary("random (p = 0.25), training",
                        play(game.TRAINING, lambda g, gen: torch.rand(g.n, generator=gen) < 0.25)))
    print("\n".join(rows))
    for name, rules in (("training", game.TRAINING), ("original", game.ORIGINAL)):
        s = play(rules, lambda g, gen: expert(g))
        assert (s >= 79).all(), f"the expert must reach the cap in every {name} life"
    print("expert reaches the cap in all 30 lives, training and original settings")


if __name__ == "__main__":
    main()
