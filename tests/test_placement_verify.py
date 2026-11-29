"""Offline tests for paired placement inspection and supervised retries."""

import json
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.paving import placement_verify, plan2, run2, run4, stack
from src.paving.robot import Pose, RobotError, fake
from src.paving.run import LAST_REAL_BOX


STONE = dict(x_mm=100, y_mm=100, length_mm=195, width_mm=95, angle_deg=0, height_mm=78, laying_order=7)
FRAME = plan2.BedFrame(np.zeros(3), np.eye(3), 0)


def scan(stone, *, offset=(0, 0), yaw=0, height=0, present=True, occluded=False, camera_shift=0,
         name='observation', ray_spacing=(2.5, 2.5)):
    k = np.array([[620., 0, 400], [0, 620., 300], [0, 0, 1]])
    d = np.zeros(4)
    rotation = np.diag([1., -1., -1.])
    camera = np.array([100. + camera_shift, 100., 400.])
    pixels = np.stack(np.meshgrid(np.arange(800.), np.arange(600.)), -1)
    rays = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), k, d).reshape(pixels.shape)
    xy = camera[:2] + 400 * rays * [1, -1]
    x, y = xy[..., 0], xy[..., 1]
    gray = 97 + 11 * np.sin(.8 * x) + 10 * np.cos(.8 * y) + 8 * np.sin(.2 * x + .37 * y)
    if present:
        c, s = np.cos(np.deg2rad(stone['angle_deg'] + yaw)), np.sin(np.deg2rad(stone['angle_deg'] + yaw))
        local = (xy - [stone['x_mm'], stone['y_mm']] - offset) @ [[c, -s], [s, c]]
        inside = np.all(np.abs(local) < [stone['length_mm'] / 2, stone['width_mm'] / 2], axis=2)
        if occluded:
            inside &= np.abs(local[..., 0]) > 28
        gray[inside] += 80
    ray = np.stack(np.meshgrid(*(np.arange(-185., 186., step) for step in ray_spacing)), -1).reshape(-1, 2)
    ground = camera[:2] + ray * (478 / 400)
    top = camera[:2] + ray * ((400 - height) / 400)
    points = np.column_stack((ground, np.full(len(ray), -78.)))
    if present:
        local = (top - [stone['x_mm'], stone['y_mm']] - offset) @ [[c, -s], [s, c]]
        hit = np.all(np.abs(local) < np.array([stone['length_mm'], stone['width_mm']]) / 2, axis=1)
        points[hit] = np.column_stack((top[hit], np.full(hit.sum(), height)))
        if occluded:
            points = points[~(hit & (np.abs(local[:, 0]) < 35))]

    return stack.Scan(cv2.cvtColor(np.uint8(gray), cv2.COLOR_GRAY2BGR), points, rotation, camera,
                      k, d, camera, (0., 1., 0., 0.), np.zeros(3), name)


@pytest.mark.parametrize(('angle', 'change', 'expected'), [
    (0, {}, 'verified'),
    (90, {'camera_shift': 3}, 'verified'),
    (0, {'offset': (6, -3)}, 'out of tolerance'),
    (90, {'yaw': 4}, 'out of tolerance'),
    (0, {'offset': (2, 0)}, 'inconclusive'),
    (0, {'occluded': True}, 'inconclusive'),
    (0, {'present': False}, 'inconclusive'),
    (0, {'camera_shift': 10}, 'inconclusive'),
])
def test_compare_rectifies_matched_views(angle, change, expected):
    stone = {**STONE, 'angle_deg': angle}
    before = scan(stone, present=False)
    reference = placement_verify.prepare(before, FRAME, stone, 0)
    result, comparison = placement_verify.compare(reference, scan(stone, **change))
    assert result['status'] == expected
    if expected != 'inconclusive':
        assert comparison is not None
        assert result['offset_xy_mm'] == pytest.approx(change.get('offset', (0, 0)), abs=.9)
        assert result['offset_yaw_deg'] == pytest.approx(change.get('yaw', 0), abs=.5)


@pytest.mark.parametrize(('change', 'status'), [
    ({}, 'verified'),
    ({'offset': (9, -5), 'yaw': 6, 'height': 8}, 'out of tolerance'),
    ({'height': 8}, 'out of tolerance'),
    ({'occluded': True}, 'inconclusive'),
    ({'present': False}, 'inconclusive'),
    ({'camera_shift': 10}, 'inconclusive'),
])
def test_depth_inspection_ignores_rgb_and_requires_a_complete_top(change, status):
    before = scan(STONE, present=False)
    after = scan(STONE, **change)
    before.img = after.img = None
    result = plan2.PlacementReference(before, FRAME, STONE, -78).measure(after, 2, 1, 5)
    assert result['status'] == status
    if status != 'inconclusive':
        assert result['offset_xy_mm'] == pytest.approx(change.get('offset', (0, 0)), abs=1.5)
        assert result['offset_yaw_deg'] == pytest.approx(change.get('yaw', 0), abs=.5)
        assert result['offset_height_mm'] == pytest.approx(change.get('height', 0))


def sensor_scan(observation, extra):
    base = np.vstack((observation.B, extra))
    points = (base - observation.tbc) @ observation.Rbc / 1000
    calibration = {'T_tool0_cam': {'R': np.eye(3), 't_m': np.zeros(3)},
                   'lens_fisheye': {'K': observation.K, 'D': observation.D}}
    return stack.make_scan(observation.img, points, observation.tool, observation.q, calibration)


def test_placement_ignores_isolated_depth_spikes_but_keeps_a_small_obstruction():
    before = scan(STONE, present=False)
    planner = plan2.Planner({}, (0, 0), Pose(*before.tool, before.q), stack.SITE, 3, LAST_REAL_BOX,
                            frame=FRAME, target={'stone': 7}, slots=[(STONE, -78)])
    noisy = sensor_scan(before, [[110, 110, -58], [120, 120, 65], [121, 122, 65], [122, 120, 65]])
    reference = planner.placement_reference(noisy)
    assert reference.ground == pytest.approx(-78)

    # A 5 mm raised patch spans four depth samples across the 20 mm cell borders.
    obstacle = [[x, y, -43] for x in (118, 122) for y in (118, 122)]
    blocked = sensor_scan(before, obstacle)
    assert not np.any(blocked.B[:, 2] > -66)  # the pile median alone would erase it
    with pytest.raises(ValueError, match='slot and its margin are empty'):
        planner.placement_reference(blocked)


@pytest.mark.parametrize(('change', 'tilt', 'expected'), [
    ({}, False, 'verified'),
    ({'offset': (6, 0)}, False, 'out of tolerance'),
    ({'height': 8}, False, 'out of tolerance'),
    ({}, True, 'out of tolerance'),
    ({'occluded': True}, False, 'inconclusive'),
    ({'present': False}, False, 'inconclusive'),
])
def test_placement_depth_filter_preserves_real_errors_and_missing_evidence(change, tilt, expected):
    before = scan(STONE, present=False)
    after = scan(STONE, **change)
    if tilt:
        brick = after.B[:, 2] == 0
        after.B[brick, 2] = (after.B[brick, 0] - STONE['x_mm']) / 10
    after = sensor_scan(after, [[100, 160, 12], [110, 170, -13], [90, 165, 120]])
    reference = plan2.PlacementReference(before, FRAME, STONE, -78)
    result = reference.measure(after, 2, 1, 5)
    assert result['status'] == expected
    assert result['depth_samples_removed'] >= 3
    if tilt:
        assert result['tilt_deg'] == pytest.approx(np.degrees(np.arctan(.1)))


def test_top_plane_excludes_a_stray_cluster_before_fitting_the_outline():
    before = scan(STONE, present=False)
    after = sensor_scan(scan(STONE), [[100, 160, 12], [103, 160, 12], [102, 163, 12]])
    result = plan2.PlacementReference(before, FRAME, STONE, -78).measure(after, 2, 1, 5)
    assert result['status'] == 'verified'
    assert result['top_plane_outliers'] == 3


def test_invalid_returns_cannot_fill_missing_depth_coverage():
    before = scan(STONE, present=False)
    after = scan(STONE)
    missing = replace(after, B=np.full_like(after.B, np.nan))
    reference = plan2.PlacementReference(before, FRAME, STONE, -78)
    result = reference.measure(missing, 2, 1, 5)
    assert result['status'] == 'inconclusive'
    assert result['depth_samples_removed'] == len(missing.B)


@pytest.mark.parametrize(('bias', 'reason'), [
    ([3., 0., 0.], 'stationary image features shifted'),
    ([0., 0., 4.], 'surrounding bedding moved'),
])
def test_stationary_scene_rejects_false_robot_pose_shift(bias, reason):
    before = scan(STONE, present=False)
    after = scan(STONE)
    after = replace(after, B=after.B + bias, tool=after.tool + bias, tbc=after.tbc + bias)
    result = plan2.PlacementReference(before, FRAME, STONE, -78).measure(after, 2, 1, 5)
    assert result['status'] == 'inconclusive'
    assert reason in result['reason']


def test_small_real_viewpoint_change_keeps_normal_placement_verifiable():
    before = scan(STONE, present=False)
    result = plan2.PlacementReference(before, FRAME, STONE, -78).measure(scan(STONE, camera_shift=3), 2, 1, 5)
    assert result['status'] == 'verified'


@pytest.mark.parametrize('change', [{'offset': (2.25, 0)}, {'yaw': .5}, {'height': 5.1}])
def test_near_tolerance_depth_estimates_remain_inconclusive(change):
    before = scan(STONE, present=False)
    result = plan2.PlacementReference(before, FRAME, STONE, -78).measure(scan(STONE, **change), 2, 1, 5)
    assert result['status'] == 'inconclusive'
    assert 'tolerance boundary' in result['reason']


def test_nominal_depth_stays_verifiable_with_unequal_ray_spacing_and_spikes():
    rng = np.random.default_rng(9)

    def noisy(present):
        view = scan(STONE, present=present, ray_spacing=(2.1, 2.6))
        raw = view.B.copy()
        ids = rng.choice(len(raw), len(raw) // 10, replace=False)
        rays = raw[ids] - view.tbc
        spikes = rng.uniform(100, 250, size=len(ids))
        raw[ids] = view.tbc + rays * (1 + spikes[:, None] / rays[:, 2, None])
        return replace(view, B=stack.clean_depth(raw), raw_B=raw)

    before = noisy(False)
    planner = plan2.Planner({}, (0, 0), Pose(*before.tool, before.q), stack.SITE, 3, LAST_REAL_BOX,
                            frame=FRAME, target={'stone': 7}, slots=[(STONE, -78)])
    result = planner.placement_reference(before).measure(noisy(True), 2, 1, 5)
    assert result['status'] == 'verified'


def test_unknown_strips_cannot_pass_the_slot_or_top_inspection():
    before = scan(STONE, present=False)
    after = scan(STONE)
    a = replace(before, B=before.B[np.abs(before.B[:, 0] - 125) > 7.5])
    b = replace(after, B=after.B[(np.abs(after.B[:, 0] - 125) > 7.5) | (after.B[:, 2] < -50)])
    planner = plan2.Planner({}, (0, 0), Pose(*before.tool, before.q), stack.SITE, 3, LAST_REAL_BOX,
                            frame=FRAME, target={'stone': 7}, slots=[(STONE, -78)])
    with pytest.raises(ValueError, match='holes across the planned placement slot'):
        planner.placement_reference(a)
    result = planner.placement_reference(before).measure(b, 2, 1, 5)
    assert result['status'] == 'inconclusive'
    assert 'holes across the brick top' in result['reason']


def test_inspection_rejects_mixed_handeye_calibrations():
    before = scan(STONE, present=False)
    after = scan(STONE)
    after.tbc = after.tbc + [2., 0., 0.]
    result = plan2.PlacementReference(before, FRAME, STONE, -78).measure(after, 2, 1, 5)
    assert result['status'] == 'inconclusive'
    assert 'different wrist calibrations' in result['reason']


def test_auto_inspection_pose_places_the_optical_center_over_the_slot():
    angle = np.deg2rad(3)
    axes = cv2.Rodrigues(np.array([angle, 0., 0.]))[0]
    frame = plan2.BedFrame(np.array([-220., 40., -160.]), axes, 0)
    original = Pose(0, 0, 0, (.5, .5, .5, .5), (1, 2, 3, 0))
    planner = plan2.Planner({}, (0, 0), original, stack.SITE, 3, LAST_REAL_BOX,
                            frame=frame, target={'stone': 7, 'place': original}, slots=[(STONE, -80)])
    mount = cv2.Rodrigues(np.array([0., -1.4, 0.]))[0]
    offset = np.array([-.018, -.047, .125])
    he = {'T_tool0_cam': {'R': mount, 't_m': offset}}
    pose = run2.close_inspection_pose(planner, he, 400)
    rotation = stack.quat_to_R(pose.q)
    center = np.array([pose.x, pose.y, pose.z]) + rotation @ (offset * 1000)
    focus = frame.to_base([100, 100, -2])
    assert center == pytest.approx(focus + 400 * axes[:, 2])
    assert (rotation @ mount)[:, 2] == pytest.approx(-axes[:, 2])
    assert pose.conf == original.conf


@pytest.mark.parametrize(('after_changes', 'motion_failure', 'expected_status', 'motions'), [
    ([{'offset': (8, 0)}, {'offset': (-7, 0)}, {}], None, 'depth inspection; verified', 3),
    ([{'offset': (8, 0)}, {'offset': (-7, 0)}, {'offset': (9, 0)}, {}],
     None, 'depth inspection; verified', 4),
    ([{'offset': (8, 0)}] * 4, None, 'correction limit reached', 4),
    ([{'offset': (8, 0)}, {'occluded': True}], None, 'depth inspection; inconclusive', 2),
    ([{'offset': (8, 0)}], 'not held', 'motion incomplete', 2),
    ([{'offset': (8, 0), 'blocked': True}], None, 'correction withheld', 1),
])
def test_correction_regrips_latest_measured_brick_and_stops(tmp_path, monkeypatch, after_changes,
                                                          motion_failure, expected_status, motions):
    before = scan(STONE, present=False)
    before.cam_in_tool = np.array([0., 0., 125.])
    ref_pose = Pose(0, 0, 300, (.5, .5, .5, .5))
    yaw = -90
    place = Pose(*stack.tool_xy([100, 100], yaw, stack.SITE), 62, stack.turn_z(ref_pose.q, yaw))
    initial = {'stone': 7, 'pick': Pose(-350, 100, -100), 'place': place,
               'column': 0, 'layer': 0, 'carry_z': 250, 'guarded_descent_mm': 108}
    planner = plan2.Planner({}, (0, 0), ref_pose, stack.SITE, 3, LAST_REAL_BOX,
                            frame=FRAME, target=initial, slots=[(STONE, -78)])
    reference = planner.placement_reference(before)
    queue = iter(after_changes + (after_changes[-1:] if after_changes[-1].get('occluded') else []))
    issued = []

    def capture(*args):
        change = dict(next(queue))
        blocked = change.pop('blocked', False)
        after = scan(STONE, **change)
        after.cam_in_tool = before.cam_in_tool
        if blocked:
            after.B = np.vstack([after.B, [108, -15, 10]])
        return after

    def move(robot, targets, held_check, confirm, log_path, raise_after):
        assert held_check is run2.run.held_ask
        assert not raise_after
        assert confirm('path free? [y/N] ')
        issued.extend(targets)
        if motion_failure and len(issued) == 2:
            return {'result': motion_failure}
        return {'result': 'done'}

    monkeypatch.setattr(run2, 'stable_capture', capture)
    monkeypatch.setattr(run2, 'reviewed_move', lambda *args: None)
    monkeypatch.setattr(run2, 'ask', lambda _: True)
    monkeypatch.setattr(run2.run, 'run', move)
    robot = SimpleNamespace(state=lambda: SimpleNamespace(ready_to_move=True))
    report = {'views': []}
    code = run2.execute_placement(robot, planner, reference, ref_pose, {}, (2, 1, 5), tmp_path, report, lambda: None)
    assert code == (0 if expected_status.endswith('verified') else 2)
    assert report['result'] == expected_status
    attempts = report['placement_attempts']
    assert len(issued) == motions == len(attempts)
    assert [event['attempt'] for event in attempts] == list(range(1, motions + 1))
    inspections = [event['inspection'] for event in attempts if 'inspection' in event]
    assert len(inspections) == len(after_changes)
    assert report['inspection'] == inspections[-1]
    assert issued[0]['pick'] == initial['pick']
    for attempt, target in enumerate(issued[1:]):
        expected_x = 100 + after_changes[attempt]['offset'][0]
        assert target['pick'].x == pytest.approx(expected_x, abs=1.5)
        assert target['pick'].z == pytest.approx(45)
        assert target['place'] == place
        assert target['guarded_descent_mm'] == initial['guarded_descent_mm']


@pytest.mark.parametrize('entrypoint', [run2, run4])
@pytest.mark.parametrize('capture_error', [False, True])
def test_live_uses_fresh_seat_and_repeats_an_unclear_scan_without_moving(entrypoint, capture_error, tmp_path, monkeypatch):
    before = scan(STONE, present=False)
    before.B[:, 2] += 5
    view = Pose(*before.tool, before.q)
    place = Pose(100, 100, 62)
    target = {'stone': 7, 'pick': Pose(-350, 100, -100), 'place': place,
              'column': 0, 'layer': 0, 'carry_z': 250, 'guarded_descent_mm': 108}
    planner = plan2.Planner({}, (0, 0), view, stack.SITE, 3, LAST_REAL_BOX,
                            frame=FRAME, target=target, slots=[(STONE, -78)])
    reference = planner.placement_reference(before)
    motion, views, captures = [], [], []

    def capture(_robot, _settings, _he, name, _directory):
        captures.append(name)
        if capture_error and len(captures) == 1:
            raise RuntimeError('no frame from the wrist depth camera')
        after = scan(STONE, height=5, occluded=len(captures) == 1)
        after.B[after.B[:, 2] < -50, 2] += 5
        return after

    def execute(_robot, targets, **_kwargs):
        motion.extend(targets)
        return {'result': 'done'}

    monkeypatch.setattr(entrypoint, 'stable_capture', capture)
    monkeypatch.setattr(entrypoint, 'reviewed_move', lambda *args: views.append(args[1]))
    monkeypatch.setattr(entrypoint.run, 'run', execute)
    robot = SimpleNamespace(state=lambda: SimpleNamespace(ready_to_move=True))
    report = {'views': []}
    assert entrypoint.execute_placement(robot, planner, reference, view, {}, (2, 1, 5), tmp_path, report, lambda: None) == 0
    assert [t['place'].z for t in motion] == [67]
    assert target['place'].z == 62
    assert views == [view]
    assert captures == ['00_inspect', '00_inspect_repeat']
    inspections = report['placement_attempts'][0]['inspection_captures']
    assert [c['status'] for c in inspections] == ['inconclusive', 'verified']
    if capture_error:
        assert 'no frame from' in inspections[0]['reason']
        assert 'scan' not in inspections[0]


def test_run2_replays_same_view_without_robot(tmp_path, monkeypatch):
    positions = tmp_path / 'positions.json'
    positions.write_text('{"row_pick":{"x":0,"y":0,"z":0,"q":[1,0,0,0],"conf":[0,0,0,0]}}')
    calibration = tmp_path / 'calibration.json'
    calibration.write_text('{}')
    before = scan(STONE, present=False, name='before')
    after = scan(STONE, offset=(6, 0), name='after')
    snapshots = {'before.npz': before, 'after.npz': after}
    monkeypatch.setattr(run2, 'load_recording', lambda path, *_args, **_kw: snapshots[path.name])
    monkeypatch.setattr(run2, 'connect', lambda **kw: pytest.fail('replay connected to the robot'))

    def discover(planner, views, acquire, directory, limit, report, save, **kwargs):
        planner.target = {'stone': 7}
        planner.frame = FRAME
        planner.slots = [(STONE, -78)]
        report['target'] = planner.target

    monkeypatch.setattr(run2, 'discover', discover)
    monkeypatch.setattr(run2.plan, 'load_plan', lambda path: {})
    assert run2.main(['--view', 'bed=before.npz', '--marker-xy', '0', '0', '--joint-mm', '3',
                      '--positions', str(positions), '--handeye', str(calibration), '--output', str(tmp_path),
                      '--before-inspection-scan', 'before.npz', '--inspection-scan', 'after.npz']) == 2
    report_path = next(tmp_path.glob('replay-*/report.json'))
    report = json.loads(report_path.read_text())
    assert report['inspection_reference']['scan'] == 'before.npz'
    assert report['inspection']['status'] == 'out of tolerance'
    assert report['inspection']['offset_xy_mm'] == pytest.approx([6, 0], abs=1.5)


def test_run2_selects_empty_wrist_reference():
    before = scan(STONE, present=False)
    occupied = scan(STONE)
    pose = Pose(*before.tool, before.q)
    planner = plan2.Planner({}, (0, 0), pose, stack.SITE, 3, {}, frame=FRAME,
                            target={'stone': 7}, slots=[(STONE, -78)])
    observations = [(('bed', 'bed_view'), before, pose), (('bed', 'wrong_view'), occupied, pose)]
    reference, repeat = run2.choose_inspection_reference(planner, observations, 'auto')
    assert reference.scan is before
    assert repeat is pose
    assert run2.choose_inspection_reference(planner, observations, 'wrong_view') is None


@pytest.mark.parametrize(('scenario', 'motion_result'), [
    ('normal', 'done'),
    ('within_position_tolerance', 'done'),
    ('decline_descent', 'stopped by operator'),
    ('decline_release', 'stopped by operator'),
    ('no_release_confirmation', 'stopped by operator'),
    ('controller_stop', 'robot error'),
    ('short_approach', 'robot error'),
    ('short_move', 'robot error'),
])
def test_run2_guarded_placement_releases_only_after_seating(tmp_path, monkeypatch, scenario, motion_result):
    before = scan(STONE, present=False)
    after = scan(STONE)
    view = Pose(*before.tool, before.q)
    pickup = stack.Stone(-450., -100., 0., True, -145., 0, -145., 1., yaw=0.)
    planner = plan2.Planner({}, (0, 0), view, stack.SITE, 3, LAST_REAL_BOX,
                            frame=FRAME, slots=[(STONE, -78)], pickup=pickup)
    planner.target = planner.build_target()
    reference = planner.placement_reference(before)
    seat = planner.target['place']
    final_approach = seat.moved(dz=30)

    class PlacementRobot(fake.FakeRobot):
        def move(self, target, **kwargs):
            if self._vacuum and target == final_approach:
                if scenario == 'controller_stop':
                    raise RobotError('controller stopped during descent')
                if scenario == 'short_approach':
                    target = target.moved(dz=8)
            if self._vacuum and target == seat and scenario in ('short_move', 'within_position_tolerance'):
                target = target.moved(dz=8 if scenario == 'short_move' else 1)
            super().move(target, **kwargs)

    robot = PlacementRobot(start=Pose(-600., -100., 300.), time_scale=0., verbose=False)
    questions = []

    def ask(message):
        questions.append((message, robot.pose().z))
        if 'Lower?' in message:
            return scenario != 'decline_descent'
        if 'Release suction?' in message:
            assert robot.log[-1][0] == 'move'
            if scenario == 'no_release_confirmation':
                raise EOFError
            return scenario != 'decline_release'
        return True

    inspection = []

    def capture(*args):
        inspection.append(after)
        return after

    monkeypatch.setattr(fake, 'LIMITS', LAST_REAL_BOX)
    monkeypatch.setattr(run2.run.time, 'sleep', lambda *_: None)
    monkeypatch.setattr(run2.run, 'held_ask', lambda *_: True)
    monkeypatch.setattr(run2, 'ask', ask)
    monkeypatch.setattr(run2, 'reviewed_move', lambda *_: None)
    monkeypatch.setattr(run2, 'stable_capture', capture)
    report = {'views': []}

    code = run2.execute_placement(robot, planner, reference, view, {}, (2, 1, 5), tmp_path, report, lambda: None)

    assert report['motion_result'] == motion_result
    assert len(report['placement_attempts']) == 1
    guarded_height = seat.z + STONE['height_mm'] + 30
    assert next(z for message, z in questions if 'Lower?' in message) == pytest.approx(guarded_height)
    motion = json.loads((tmp_path / 'motion.json').read_text())
    vacuum_commands = [event[1] for event in robot.log if event[0] == 'vacuum']
    if motion_result == 'done':
        assert code == 0 and report['inspection']['status'] == 'verified'
        assert vacuum_commands == [False, True, False]
        assert motion['stones'][0]['seating'] is True
        assert len(inspection) == 1
    else:
        assert code == 2 and report['result'] == 'motion incomplete'
        assert vacuum_commands == [False, True]
        assert motion['suction_left_on']
        assert not inspection
        if scenario in ('decline_descent', 'controller_stop', 'short_approach', 'short_move'):
            assert not any('Release suction?' in message for message, _ in questions)
        if scenario in ('decline_descent', 'controller_stop', 'short_approach'):
            assert not any(event[0] == 'move' and event[1] == seat for event in robot.log)


@pytest.mark.parametrize(('edge_distance', 'empty'), [(2., False), (4., True)])
def test_run2_depth_checks_neighbor_overlap_before_pickup(edge_distance, empty):
    before = scan(STONE, present=False)
    neighbor_y = STONE['y_mm'] + STONE['width_mm'] / 2 + edge_distance
    before = sensor_scan(before, [[STONE['x_mm'], neighbor_y, 0.]])
    view = Pose(*before.tool, before.q)
    planner = plan2.Planner({}, (0, 0), view, stack.SITE, 3, LAST_REAL_BOX,
                            frame=FRAME, target={'stone': 7}, slots=[(STONE, -78)])
    if empty:
        assert planner.placement_reference(before).ground == -78
    else:
        with pytest.raises(ValueError, match='slot and its margin are empty'):
            planner.placement_reference(before)


@pytest.mark.parametrize('source', ['auto', 'bed_view'])
@pytest.mark.parametrize('new_obstacle', [False, True])
def test_run2_inspects_at_close_pose_with_the_session_calibration(tmp_path, monkeypatch, source, new_obstacle):
    positions = tmp_path / 'positions.json'
    positions.write_text('{"row_pick":{"x":0,"y":0,"z":0,"q":[1,0,0,0],"conf":[0,0,0,0]}}')
    calibration = tmp_path / 'calibration.json'
    he = {'T_tool0_cam': {'R': np.eye(3).tolist(), 't_m': [0, 0, 0]}}
    calibration.write_text(json.dumps(he))
    before = scan(STONE, present=False, name='01_before_place')
    after = scan(STONE, camera_shift=1, name='01_inspect')
    observed_pose = Pose(*before.tool, before.q, (1, 2, 3, 0))
    events = []

    def acquire(view, *_args):
        assert view == ('bed', 'bed_view')
        events.append('discovery depth')
        return before

    def discover(planner, views, acquire, directory, limit, report, save, **kwargs):
        acquire(views[0], 0)
        planner.frame = FRAME
        planner.slots = [(STONE, -78)]
        place_pose = Pose(100, 100, 62, observed_pose.q, observed_pose.conf)
        planner.target = {'stone': 7, 'pick': Pose(10, 20, 30), 'place': place_pose, 'carry_z': 250}
        report['target'] = {'stone': 7}
        report['views'].append({'view': list(views[0])})

    def place(*_args, **_kwargs):
        report = json.loads(next(tmp_path.glob('live-*/report.json')).read_text())
        assert report['inspection_reference']['scan'] == '01_before_place.npz'
        assert report['inspection_reference']['camera_standoff_mm'] == pytest.approx(400)
        assert report['handeye']['file'] == str(calibration)
        events.append('placement')
        return {'result': 'done'}

    def return_to_view(robot, pose, box, purpose):
        assert [pose.x, pose.y, pose.z] == pytest.approx(before.tool)
        assert pose.q == pytest.approx(observed_pose.q)
        assert pose.conf == observed_pose.conf
        events.append(purpose)

    def capture(robot, settings, handeye, name, directory):
        assert handeye == he
        if name.endswith('_before_place'):
            events.append('empty-slot depth')
            if new_obstacle:
                return replace(before, B=np.vstack((before.B, [[100, 149, 0]])))
            return before
        events.append('post-placement depth')
        return after

    robot = SimpleNamespace(pose=lambda: observed_pose, state=lambda: SimpleNamespace(ready_to_move=True),
                            close=lambda: None)
    monkeypatch.setattr(run2, 'connect', lambda **kw: robot)
    monkeypatch.setattr(run2, 'ask', lambda _: True)
    monkeypatch.setattr(run2, 'discover', discover)
    monkeypatch.setattr(run2, 'acquire_live', acquire)
    monkeypatch.setattr(run2, 'reviewed_move', return_to_view)
    monkeypatch.setattr(run2, 'stable_capture', capture)
    monkeypatch.setattr(run2.plan, 'load_plan', lambda path: {})
    monkeypatch.setattr(run2.run, 'workspace_box', lambda robot: {axis: [-1000, 1000] for axis in 'xyz'})
    monkeypatch.setattr(run2.run, 'run', place)
    code = run2.main(['--view', 'bed=bed_view', '--marker-xy', '0', '0', '--joint-mm', '3',
                      '--positions', str(positions), '--handeye', str(calibration), '--output', str(tmp_path),
                      '--live', '--execute', '--inspection-view', source])
    report = json.loads(next(tmp_path.glob('live-*/report.json')).read_text())
    initial_events = ['discovery depth', 'close empty-slot depth observation', 'empty-slot depth']
    if new_obstacle:
        assert code == 2 and events == initial_events
        assert 'slot_recheck_failed' in report
    else:
        assert code == 0 and events == initial_events + ['placement', 'return to depth inspection view', 'post-placement depth']
        assert report['inspection']['status'] == 'verified'
