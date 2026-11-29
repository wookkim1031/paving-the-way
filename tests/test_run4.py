"""run4 = run3 with Johan's stack picker seeded by Grounding DINO (paving.pile_dino). No model weights needed."""
from types import SimpleNamespace

import numpy as np

from src.paving import pile_dino, run4, stack


def test_run4_defaults_to_johan_dino_live():
    src = open(run4.__file__).read()
    assert "from .pile_dino import JohanDinoDetector" in src
    assert "'johan-dino' if live else 'geometry'" in src


def test_yaw_is_measured_from_base_y_for_both_stone_directions():
    along_y = stack.Stone(0, 0, 3.0, True, -160, 0, -160, 50)
    along_x = stack.Stone(0, 0, 3.0, False, -160, 0, -160, 50)
    assert pile_dino.yaw_from_base_y(along_y) == 3.0
    assert abs(pile_dino.yaw_from_base_y(along_x) - (-87.0)) < 1e-9


def test_cups_need_flat_depth_under_both():
    x, y = np.meshgrid(np.arange(-50, 50, 4.0), np.arange(-100, 100, 4.0))
    flat = np.c_[x.ravel(), y.ravel(), np.full(x.size, -160.0)]
    st = stack.Stone(0, 0, 0.0, True, -160.0, 0, -160.0, 50)
    assert pile_dino.cups_ok(SimpleNamespace(B=flat), st)
    holed = flat[~((flat[:, 1] > 40) & (np.hypot(flat[:, 0], flat[:, 1] - 67.5) < 30))]
    assert not pile_dino.cups_ok(SimpleNamespace(B=holed), st)
