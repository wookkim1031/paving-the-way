"""learn_place: the bed model from taught plan slots, robust to a slot taught on the wrong spot."""
import math

import numpy as np

from src.paving import learn_place


def slots():
    th = math.radians(-178.5)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    t = {0: np.array([1700.0, 400.0]), 90: np.array([1730.0, 420.0])}
    rows = []
    for i, (px, py, a) in enumerate([(2045, 1023, 0), (1802, 1071, 90), (1656, 1023, 0), (1412, 1071, 90),
                                     (1266, 1023, 0), (2094, 1169, 90), (1948, 1120, 0)]):
        x, y = R @ [px, py] + t[a]
        rows.append(dict(name=f"plan_{i}", px=px, py=py, angle=a, x=x, y=y, z=-300.0 + 0.01 * px, q=[1, 0, 0, 0], conf=[0, 0, 0, 0]))
    rows.append(dict(name="plan_bad", px=2289, py=974, angle=90, x=rows[1]["x"] + 400, y=rows[1]["y"], z=-243.0,
                     q=[1, 0, 0, 0], conf=[0, 0, 0, 0]))
    return rows


def test_fit_drops_the_badly_taught_slot_and_fits_the_rest():
    rows = slots()
    f = learn_place.fit_bed(rows)
    assert "plan_bad" not in f["used"] and len(f["used"]) == 7
    assert max(f["res"][:-1]) < 0.5 and f["res"][-1] > 100
    assert abs(math.degrees(f["theta"]) + 178.5) < 0.1
    p = learn_place.predict(f, rows, 1500.0, 1023.0, 0)
    q = learn_place.predict(f, rows, 2045.0, 1023.0, 0)
    assert abs(q.x - rows[0]["x"]) < 0.5 and abs(q.y - rows[0]["y"]) < 0.5 and abs(p.z - (-285.0)) < 0.5
