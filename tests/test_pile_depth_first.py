"""Depth-first pile stage 1 on synthetic depth: no model weights, no controller."""
from types import SimpleNamespace

import numpy as np

from src.paving import pile_depth_first as df


def scan_from_base(B, camera=(0.0, 0.0, 800.0)):
    """Camera straight above the scene looking down (camera z = -base z), fisheye K like the wrist camera."""
    Rbc = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])        # camera -> base
    K = np.array([[566.0, 0, 640], [0, 566.0, 400], [0, 0, 1]])
    return SimpleNamespace(B=np.asarray(B, float), Rbc=Rbc, tbc=np.array(camera), K=K, D=np.zeros(4),
                           img=np.zeros((800, 1280, 3), np.uint8))


def grid(x0, x1, y0, y1, z, step=8.0):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, z)]


def test_top_area_is_the_flat_layer_not_a_leaning_stone():
    floor = grid(-500, 500, -400, 400, 0.0)
    pile = grid(-300, 100, -200, 200, 312.0)                  # four layers high, flat top
    # a stone leaning on the pile: 195 x 95, rising 60 mm across its width, highest point above the layer
    lx, ly = np.meshgrid(np.arange(150, 345, 8.0), np.arange(-47, 48, 8.0))
    lean = np.c_[lx.ravel(), ly.ravel(), 340 + (ly.ravel() + 47) * 0.6]
    B = np.r_[floor[~((floor[:, 0] > -300) & (floor[:, 0] < 100) & (np.abs(floor[:, 1]) < 200))], pile, lean]
    regions, up = df.regions(scan_from_base(B))
    assert regions, "no region found"
    best = regions[0]
    assert abs(best["z"] - 312.0) < 15                       # the flat pile top, not the leaning stone
    assert -300 < best["x"] < 100 and abs(best["y"]) < 200
    assert np.allclose(up, [0, 0, 1], atol=0.05)
