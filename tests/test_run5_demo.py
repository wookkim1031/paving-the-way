"""Placement-only demo tests start with a paver on the gripper."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.paving import plan, plan2, run5, run5_demo, stack
from src.paving.robot import Pose, fake


SEAT = Pose(166., -738., -293., (.5, .5, -.5, -.5))


def test_demo_order_keeps_two_open_sides_with_or_without_plan_144():
    layout = plan.load_plan(Path(__file__).resolve().parents[1] / 'plan/paving_plan.json')
    for filled in ({143, 145}, {143, 144, 145}):
        cells = plan2.observed_cells(layout, {o: ('filled' if s['already_laid'] or o in filled else 'empty', 0.)
                                             for o, s in layout['by_order'].items()})
        for order, sides in [(158, 3), (157, 2)]:
            stone = layout['by_order'][order]
            assert plan2.edge_states(stone, cells).count({'empty'}) == sides
            assert run5.entry_direction(stone, cells) is not None
            x0, y0, x1, y1 = plan.grid_bounds(stone)
            cells.update({(x, y): 'filled' for x in range(x0, x1) for y in range(y0, y1)})


@pytest.mark.parametrize('scenario', ['clear', 'no depth', 'short slide', 'declined', 'short lift'])
def test_placement_starts_held_and_releases_only_after_vertical_seating(scenario):
    target, = run5_demo.demo_plan({'plan_158': asdict(SEAT)}, [158])
    carry_z = target['carry_z']
    _, _, stage, above, _ = run5_demo.waypoints(SEAT, target['slide'], carry_z)
    high = SEAT.moved(dz=carry_z-SEAT.z)
    start = high.moved(dz=-50.)

    class Robot(fake.FakeRobot):
        def move(self, pose, **kwargs):
            if scenario == 'short slide' and pose == above:
                pose = pose.moved(dx=3.)
            if scenario == 'short lift' and pose == high:
                pose = pose.moved(dz=-3.)
            return super().move(pose, **kwargs)

    robot = Robot(start=start, time_scale=0., verbose=False, limits=run5_demo.REPLAY_BOX)
    robot.vacuum(True)
    robot.log.clear()

    def confirm(prompt):
        return not (scenario == 'declined' and 'horizontal path' in prompt)

    def capture(name):
        quality = 'inconclusive' if scenario == 'no depth' else 'for visual review'
        return {'name': name, 'status': quality}

    report = run5_demo.execute_held(robot, target, run5_demo.REPLAY_BOX, confirm, capture, sleep=lambda _: None)
    assert ('vacuum', True) not in robot.log
    if scenario in ('clear', 'no depth'):
        assert report['result'] == 'done' and not report['suction_left_on']
        release = robot.log.index(('vacuum', False))
        slow = run5_demo.LOW_SPEED      # 12 mm/s since the demo speeds of 29 Nov (5 before)
        assert robot.log[release-3:release] == [('move', stage, slow, True), ('move', above, slow, True),
                                               ('move', SEAT, slow, True)]
        assert stage.z == above.z == SEAT.z + 40.
        assert (above.x, above.y) == (SEAT.x, SEAT.y)
        assert report['wrist'][0]['status'] == capture('before')['status']
    else:
        assert report['result'] == 'stopped' and report['suction_left_on']
        assert ('vacuum', False) not in robot.log
        if scenario == 'short lift':
            assert len(robot.log) == 1
        elif scenario == 'declined':
            assert robot.pose() == stage
        else:
            assert robot.pose() == above.moved(dx=3.)


def test_wrist_coverage_uses_spatial_support_on_the_placement_patch():
    target, = run5_demo.demo_plan({'plan_158': asdict(SEAT)}, [158])
    x, y = np.meshgrid(np.arange(50., 270., 3.), np.arange(-855., -625., 3.))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -430.)))
    points[::7, 2] += 100.
    scan = SimpleNamespace(B=points, name='bed')
    evidence = run5_demo.wrist_evidence(scan, target, stack.SITE)
    assert evidence['supported_regions'] == 18
    assert evidence['median_surface_z_mm'] == -430.
    scan.B = np.empty((0, 3))
    assert run5_demo.wrist_evidence(scan, target, stack.SITE)['status'] == 'inconclusive'


def test_run5_simulates_both_seats_with_only_taught_placement_poses(tmp_path):
    from src.paving.__main__ import main

    positions = tmp_path / 'positions.json'
    positions.write_text(json.dumps({'plan_158': asdict(SEAT), 'plan_157': asdict(SEAT.moved(dx=-80.))}))
    assert main(['run5', '--simulate', '--held-only', '--two', '--positions', str(positions), '--output', str(tmp_path)]) == 0
    for order in [158, 157]:
        report_path = next(tmp_path.glob(f'sim-*/plan_{order}/motion.json'))
        report = json.loads(report_path.read_text())
        assert report['result'] == 'done'
        commands = json.loads(report_path.with_name('commands.json').read_text())
        assert [command for command in commands if command[0] == 'vacuum'] == [['vacuum', False]]


@pytest.mark.parametrize('leg', ['slide', 'lower'])
def test_full_cycle_retries_with_the_same_paver(tmp_path, monkeypatch, leg):
    from src.paving.__main__ import main

    target, = run5_demo.demo_plan({'plan_158': asdict(SEAT)}, [158])
    _, _, stage, above, _ = run5_demo.waypoints(SEAT, target['slide'], 100.)
    goal, start = (above, stage) if leg == 'slide' else (SEAT, above)
    original_move = fake.FakeRobot.move
    failed = False

    def move(robot, pose, **kw):
        nonlocal failed
        if pose == goal and not failed:
            failed = True
            pose = goal.moved((start.x-goal.x)/2, (start.y-goal.y)/2, (start.z-goal.z)/2)
        original_move(robot, pose, **kw)

    monkeypatch.setattr(fake.FakeRobot, 'move', move)
    positions = tmp_path / 'positions.json'
    positions.write_text(json.dumps({'plan_158': asdict(SEAT), 'row_pick': asdict(Pose(-790., -140., -119.))}))
    assert main(['run5', '--simulate', '--positions', str(positions), '--output', str(tmp_path)]) == 0
    report = next(tmp_path.glob('sim-*/plan_158/motion.json'))
    motion = json.loads(report.read_text())
    commands = json.loads(report.with_name('commands.json').read_text())
    events = json.loads(report.with_name('placement.json').read_text())
    assert failed and motion['placed'] == 1
    assert [cmd for cmd in commands if cmd[0] == 'vacuum'] == [['vacuum', False], ['vacuum', True], ['vacuum', False]]
    assert sum(event['event'] == 'blocked' for event in events) == 1
    assert sum(event.get('step') == 'vertical withdrawal with held paver' for event in events) == 1


def test_live_command_uses_run3_wrist_picker(tmp_path, monkeypatch):
    from src.paving.__main__ import main

    pick = Pose(-790., -140., -119.)
    robot = fake.FakeRobot(start=pick.moved(dz=300.), time_scale=0., verbose=False, limits=run5_demo.REPLAY_BOX)
    positions = tmp_path / 'positions.json'
    positions.write_text(json.dumps({'plan_158': asdict(SEAT), 'row_pick': asdict(pick)}))
    calibration = tmp_path / 'handeye.json'
    calibration.write_text('{}')
    recorded = []

    def capture(_robot, _settings, _calibration, name, _folder):
        recorded.append(name)
        return SimpleNamespace(B=np.empty((0, 3)), name=name)

    def camera_pick(rb, _store, _folder, *, grab, **_):
        assert rb is robot
        grab('far')
        grab('close')
        return pick, None

    monkeypatch.setattr(run5_demo, 'connect', lambda **_: robot)
    monkeypatch.setattr(run5_demo.run, 'workspace_box', lambda _: run5_demo.REPLAY_BOX)
    monkeypatch.setattr(run5_demo.run3, 'ask', lambda _: True)
    monkeypatch.setattr(run5_demo.run3, 'stable_capture', capture)
    monkeypatch.setattr(run5_demo.pick3, 'detector', lambda: object())
    monkeypatch.setattr(run5_demo.pick3, 'camera_pick', camera_pick)
    monkeypatch.setattr(run5_demo.time, 'sleep', lambda _: None)
    assert main(['run5', 'demo', '--live', '--execute', '--positions', str(positions), '--handeye', str(calibration),
                 '--output', str(tmp_path)]) == 0
    assert recorded == ['far', 'close', 'before', 'after']
