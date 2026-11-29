"""src/paving/collect.py with a made-up stack: the grid is learned from hand-set poses, labels, suggestions, records."""
import math

import numpy as np
import pytest

from src.paving import collect

Q = (0.4982, 0.5010, 0.5072, 0.4935)          # the taught pick orientation: tool x along base +y
A = np.array([-1000.0, -50.0, -120.0])


def true_pose(lrc, along=(0.0, 199.0), across=(-97.0, 0.0), noise=(0.0, 0.0)):
    """Where a person would put the gripper on stone lrc of a stack whose rows run along base +y."""
    p = A[:2] + (lrc[1] - 1) * np.array(along) + (lrc[2] - 1) * np.array(across) + np.array(noise)
    return [float(p[0]), float(p[1]), float(A[2] - (lrc[0] - 1) * 78.0)]


@pytest.fixture
def col(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "ROOT", tmp_path / "collect")
    monkeypatch.setattr(collect, "STATE", tmp_path / "collect" / "state.json")
    said, pose = [], {"tool": list(A)}
    c = collect.Collector(robot_reader=lambda: {"tool": list(pose["tool"]), "q": list(Q), "conf": [-2, 0, -2, 0],
                                                "mode": "MANR", "ctrl": "guardstop", "suction_DO1": "1"},
                          scanner=lambda out, name: {"file": name, "tool": list(pose["tool"]), "q": list(Q), "depth_points": 123},
                          out=said.append)
    return c, said, pose


def test_labels():
    assert collect.parse_label("L1-R2-C3") == (1, 2, 3) and collect.parse_label("r4c1") == (1, 4, 1)
    assert collect.parse_label("l2 r1 c1") == (2, 1, 1) and collect.label((2, 3, 4)) == "L2-R3-C4"
    with pytest.raises(ValueError):
        collect.parse_label("row 2")


def test_first_suggestions_teach_the_grid(col):
    c, said, pose = col
    c.ep(1)
    assert "NEXT: L1-R1-C1" in said[-2] and "ANCHOR" in said[-2]
    c.set()
    assert "NEXT: L1-R2-C1" in said[-2] and "LONG side" in said[-2]
    pose["tool"] = true_pose((1, 2, 1))
    c.set()
    assert "NEXT: L1-R1-C2" in said[-2] and "ACROSS" in said[-2]
    pose["tool"] = true_pose((1, 1, 2))
    c.set()
    g = collect.learn_grid(collect.load_records(1))
    assert g["learned"] == ["rows", "columns"]
    assert g["u"] == pytest.approx([0.0, 199.0]) and g["v"] == pytest.approx([-97.0, 0.0])
    assert collect.predict(g, (1, 3, 3)) == pytest.approx(true_pose((1, 3, 3)))
    assert collect.predict(g, (2, 1, 1))[2] == pytest.approx(A[2] - 78.0)


def test_deviation_is_split_along_and_across(col):
    c, said, pose = col
    c.ep(1)
    for lrc in ((1, 1, 1), (1, 2, 1), (1, 1, 2)):
        pose["tool"] = true_pose(lrc)
        c.set(collect.label(lrc))
    pose["tool"] = true_pose((1, 3, 1), noise=(4.0, 7.0))        # 7 mm further along the row, 4 mm across
    c.set("L1-R3-C1")
    rec = [r for r in collect.load_records(1) if r["kind"] == "set"][-1]
    assert rec["deviation"]["along_mm"] == pytest.approx(7.0, abs=0.5)
    assert abs(rec["deviation"]["across_mm"]) == pytest.approx(4.0, abs=0.5)
    assert "along +7 mm" in next(s for s in said if s.startswith("saved L1-R3-C1"))


def test_rows_direction_from_the_gripper_before_learning():
    assert collect.tool_x_dir(Q) == pytest.approx([0.0, 1.0], abs=0.05)


def test_holes_scans_held_and_list(col):
    c, said, pose = col
    c.ep(2)
    c.scan()
    c.set()
    c.held("y")
    pose["tool"] = true_pose((1, 2, 1))
    c.set()
    c.hole()                                                  # no stone across from the anchor
    assert collect.suggest(collect.load_records(2), collect.learn_grid(collect.load_records(2))) == (1, 1, 3)
    c.list()
    text = "\n".join(said)
    assert "episode 2: 2 grabs, 1 stones with a scan, 1 holes" in text and "holes: L1-R1-C2" in text
    kinds = [r["kind"] for r in collect.load_records(2)]
    assert kinds == ["scan", "set", "held", "set", "hole"]


def test_command_lines_and_label_selection(col):
    c, said, pose = col
    assert collect.run_line(c, "ep 3")
    assert collect.run_line(c, "L1-R4-C2") and collect.load_state()["current"] == [1, 4, 2]
    assert collect.run_line(c, "set") and collect.load_records(3)[0]["label"] == "L1-R4-C2"
    assert collect.run_line(c, "note cups slightly toward the hall") and collect.load_records(3)[-1]["text"].startswith("cups")
    assert not collect.run_line(c, "q")
