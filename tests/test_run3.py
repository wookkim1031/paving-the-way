"""Run 3 pickup and supervised live placement regressions."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.paving import depth_first3, plan2, run3, stack
from src.paving.robot import Pose, RobotError, RobotState, fake


def test_run3_parses_and_defaults_to_depth_first_live():
    src = open(run3.__file__).read()
    assert "from .depth_first3 import DepthFirstDetector" in src
    assert "'depth-first' if live else 'geometry'" in src


def test_frozen_top_level_ignores_scattered_noise():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 600, size=(20000, 2))
    z = np.zeros(len(xy))
    noise = rng.random(len(xy)) < 0.08          # scattered readings 65 mm too high, no connected patch
    z[noise] = 65.0
    P = np.c_[xy, z]
    top, _ = depth_first3.HeightMap(P, np.array([0.0, 0.0, 1.0])).top_level()
    assert abs(top) < 10


def paver_rotation(roll, pitch, yaw):
    roll, pitch, yaw = np.radians([roll, pitch, yaw])
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return z @ y @ x


@pytest.mark.parametrize('scenario', [
    'flat', 'roll 2', 'roll -4', 'pitch 4', 'live entry point', 'wide camera', 'outside camera path',
    'clipped view', 'too tilted', 'too wide', 'loses alignment', 'slips at approach',
    'short move', 'controller error', 'controller unavailable', 'blocked slot',
    'unchanged', 'seating declined', 'vacuum error',
])
def test_run3_held_paver_at_a_tight_slot(tmp_path, monkeypatch, scenario):
    size = np.array([195., 95.])
    height, gap = 78., 1.1
    nominal_top = np.array([-470., -200., -290.])
    bed_z = nominal_top[2] - height
    original = Pose(-500., -200., -230., stack.turn_z((0., 0., 1., 0.), 30.))
    original_xyz = np.array([original.x, original.y, original.z])
    original_axes = stack.quat_to_R(original.q)
    stone = dict(laying_order=143, x_mm=nominal_top[0], y_mm=nominal_top[1], height_mm=height,
                 length_mm=size[0], width_mm=size[1], angle_deg=0.)
    target = dict(stone=143, pick=Pose(-800., 50., -150.), place=original, carry_z=100., column=0,
                  layer=0, guarded_descent_mm=height + 30.)
    planner = SimpleNamespace(target=target, settings={}, box=run3.run.LAST_REAL_BOX, joint=gap,
                              frame=plan2.BedFrame(np.zeros(3), np.eye(3), 0.))
    reference = SimpleNamespace(stone=stone, ground=bed_z, measure=lambda *_: {'status': 'verified'},
                                scan=SimpleNamespace(name='before'), standoff_mm=lambda: 400.)
    face_grid = np.stack(np.meshgrid(np.linspace(-size[0]/2, size[0]/2, 79),
                                    np.linspace(-size[1]/2, size[1]/2, 39), [0.]), axis=-1).reshape(-1, 3)
    corners = np.array([[x, y, z] for x in (-size[0]/2, size[0]/2)
                        for y in (-size[1]/2, size[1]/2) for z in (0., -height)])
    roll, pitch, yaw = {
        'roll 2': (2, 0, 0), 'roll -4': (-4, 0, 0), 'pitch 4': (0, 4, 0),
        'live entry point': (2, -4, 6), 'wide camera': (4, 0, 0),
        'too tilted': (10, 0, 0), 'loses alignment': (4, 0, 0),
    }.get(scenario, (0, 0, 0))
    correction_scenarios = {'roll 2', 'roll -4', 'pitch 4', 'live entry point', 'wide camera'}
    jams = {'short move', 'controller error', 'controller unavailable', 'blocked slot', 'unchanged'}
    recoveries = {'short move', 'controller error', 'seating declined'}
    view = original.moved(dz=400.)

    class SlotRobot(fake.FakeRobot):
        contacts = 0
        lowerings = 0
        released_at = None
        angles = (roll, pitch, yaw)
        offset = np.array([3., -2., .4]) if scenario == 'live entry point' else np.zeros(3)

        def paver(self, tool_pose):
            tool_xyz = np.array([tool_pose.x, tool_pose.y, tool_pose.z])
            change = stack.quat_to_R(tool_pose.q) @ original_axes.T
            center = tool_xyz + change @ (nominal_top + self.offset - original_xyz)
            return center, change @ paver_rotation(*self.angles)

        def side_overhang(self, tool_pose):
            center, axes = self.paver(tool_pose)
            points = corners @ axes.T + center
            return float(np.max(np.abs(points[:, :2] - nominal_top[:2]) - size / 2))

        def state(self):
            if self.contacts and scenario == 'controller unavailable':
                return RobotState('motoroff', 'AUTO', False)
            return super().state()

        def move(self, pose, **kwargs):
            approach_z = original.z + target['guarded_descent_mm']
            if self._vacuum and scenario == 'slips at approach' and abs(pose.z - approach_z) < .01:
                self.angles = (2, 0, 0)
            first_lower = (self._vacuum and kwargs['speed'] == 5 and
                           original.z + 20 < pose.z < original.z + 40)
            if first_lower:
                self.lowerings += 1
                if self.lowerings == 1 and scenario in jams - {'unchanged', 'controller unavailable'}:
                    self.angles = (2, 0, 8)
                    self.offset = np.array([6., -4., 0.])
                if self.side_overhang(pose) > gap or (self.lowerings == 1 and scenario in jams):
                    self.contacts += 1
                    super().move(pose.moved(dz=original.z + 78 - pose.z), **kwargs)
                    if scenario == 'controller error':
                        raise RobotError('program stopped during descent')
                    return
            super().move(pose, **kwargs)

        def vacuum(self, on):
            if not on and self._vacuum:
                if scenario == 'vacuum error':
                    raise RobotError('vacuum command failed')
                self.released_at = self.pose()
            super().vacuum(on)

    robot = SlotRobot(start=view, time_scale=0., verbose=False)
    if scenario in correction_scenarios:
        assert robot.side_overhang(original) > gap

    def capture(name, *, wide=False):
        pose = robot.pose()
        if not name.startswith('held_alignment'):
            return object()
        if scenario == 'loses alignment' and '_verified' in name:
            robot.angles = (7, 0, 0)
        center, axes = robot.paver(pose)
        points = face_grid @ axes.T + center
        if scenario == 'too wide':
            points[:, 1] += face_grid[:, 1] / size[1] * 2.6
        points[:, 2] += np.random.default_rng(4).normal(0, .16, len(points))
        if scenario == 'clipped view' or (scenario == 'wide camera' and not wide):
            points = points[face_grid[:, 0] >= -40]
        if scenario == 'blocked slot' and robot.contacts:
            points = np.vstack((points, nominal_top))
        return SimpleNamespace(B=points, tool=(pose.x, pose.y, pose.z), q=pose.q)

    def confirm(question):
        seating_question = question.startswith('Initial placement') and 'Release suction?' in question
        if scenario == 'seating declined' and seating_question:
            robot.angles = (2, 0, 8)
            return False
        return True

    monkeypatch.setattr('builtins.input', lambda _: 'y')
    monkeypatch.setattr(fake, 'LIMITS', planner.box)
    monkeypatch.setattr(run3.run.time, 'sleep', lambda _: None)
    monkeypatch.setattr(run3, 'stable_capture', lambda _r, _s, _h, name, _d: capture(name))
    monkeypatch.setattr(run3, 'wide_capture', lambda _w, name, _d: capture(name, wide=True))
    monkeypatch.setattr(run3, 'ask', confirm)
    report = {'views': []}

    if scenario in {'live entry point', 'outside camera path', 'wide camera'}:
        from src.paving.__main__ import main

        positions = tmp_path / 'positions.json'
        positions.write_text('{"row_pick":{"x":0,"y":0,"z":0,"q":[1,0,0,0],"conf":[0,0,0,0]}}')
        handeye = tmp_path / 'handeye.json'
        lens = {'K': [[550., 0., 640.], [0., 550., 400.], [0., 0., 1.]],
                'D': [0., 0., 0., 0.], 'image_size': [1280, 800]}
        camera_axes = np.diag([1., -1., -1.])
        camera_relative_to_tool = [30., 0., 300. if scenario == 'live entry point' else -60.]
        handeye.write_text(json.dumps({'T_tool0_cam': {'R': (original_axes.T @ camera_axes).tolist(),
                                                      't_m': (original_axes.T @ camera_relative_to_tool / 1000).tolist()},
                                       'lens_fisheye': lens}))
        wide_args = []
        if scenario == 'wide camera':
            camera = tmp_path / 'wide.json'
            camera.write_text(json.dumps({'T_base_cam': {'R': camera_axes.tolist(), 't_m': [-.47, -.2, .6]},
                                          'lens_fisheye': lens}))
            wide_args = ['--wide-calibration', str(camera)]
        monkeypatch.setattr(run3, 'connect', lambda **_: robot)
        monkeypatch.setattr(run3.plan, 'load_plan', lambda _: {})
        monkeypatch.setattr(run3, 'choose_inspection_reference', lambda *_: (reference, view))

        def discover(live_planner, _views, _acquire, _directory, _limit, live_report, _save, **_kwargs):
            live_planner.target, live_planner.frame = target, planner.frame
            live_report['target'] = {'stone': 143}

        monkeypatch.setattr(run3, 'discover', discover)
        code = main(['run3', '--live', '--execute', '--view', 'bed=bed_view', '--inspection-view', 'bed_view',
                     '--pile-model', 'geometry', '--marker-xy', '0', '0', '--joint-mm', str(gap),
                     '--positions', str(positions), '--handeye', str(handeye), '--output', str(tmp_path),
                     *wide_args])
        report = json.loads(next(tmp_path.glob('live-*/report.json')).read_text())
    else:
        code = run3.execute_placement(robot, planner, reference, view, {}, (2., 1., 5.), tmp_path, report, lambda: None)

    if scenario == 'outside camera path':
        assert code == 2 and 'outside the camera view' in report['error']
        assert not robot.log
        return

    event, = report['placement_attempts']
    suction = [entry[1] for entry in robot.log if entry[0] == 'vacuum']
    if scenario in correction_scenarios | recoveries | {'flat'}:
        assert code == 0 and suction == [False, True, False]
        assert report['inspection']['status'] == 'verified'
        assert robot.contacts == int(scenario in {'short move', 'controller error'})
        center, axes = robot.paver(robot.released_at)
        assert np.linalg.norm(center - nominal_top) < .12
        assert math.degrees(math.acos(np.clip(axes[2, 2], -1, 1))) < .12
        assert robot.side_overhang(robot.released_at) < gap
        if scenario in recoveries:
            recovered, = event['descent_retries']
            assert recovered['released'] and not event['suction_left_on']
            moves = [op[1] for op in robot.log if op[0] == 'move']
            blocked = original if scenario == 'seating declined' else original.moved(dz=78.)
            assert moves[moves.index(blocked) + 1] == original.moved(dz=target['carry_z'] - original.z)
        elif scenario in correction_scenarios:
            before, verified, approach = event['held_alignment']
            assert before['tilt_deg'] == pytest.approx(math.hypot(roll, pitch), abs=.12)
            assert before['xy_corner_error_mm'] > gap
            assert verified['xy_corner_error_mm'] < .12 and approach['xy_corner_error_mm'] < .12
            assert before['source'] == ('wide' if scenario == 'wide camera' else 'wrist')
            assert 'descent_retries' not in event
    else:
        assert code == 2 and suction == [False, True] and robot.released_at is None
        if scenario in {'clipped view', 'too tilted', 'too wide', 'loses alignment', 'slips at approach'}:
            assert report['result'] == 'held alignment stopped'
            assert robot.lowerings == 0
            assert event['suction_left_on']
        elif scenario == 'vacuum error':
            assert 'descent_retries' not in event
        elif scenario == 'blocked slot':
            assert 'obstruction' in report['error']
        elif scenario == 'unchanged':
            assert 'no meaningful' in report['error']
        else:
            assert robot.pose() == original.moved(dz=78.)
