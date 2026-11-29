"""Camera planning regressions. These tests never open a controller connection."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.paving import plan2, run2, stack
from src.paving.robot import Pose
from src.paving.run import LAST_REAL_BOX


HANDEYE = str(stack.HANDEYE_CANDIDATES[-1])


def test_bed_survey_moves_without_prompt_but_keeps_motion_checks(monkeypatch, tmp_path):
    start = Pose(0, 0, 10)
    targets = (start.moved(dx=5), start.moved(dx=-5))
    moves = []
    state = SimpleNamespace(ready_to_move=True)
    robot = SimpleNamespace(pose=lambda: start, state=lambda: state,
                            move=lambda target, **kwargs: moves.append(target))
    planner = SimpleNamespace(survey_poses=targets, box={k: (-20, 20) for k in 'xyz'}, settings={})
    context = robot, {'named': vars(start)}, {}, None
    monkeypatch.setattr(run2, 'ask', lambda _: False)
    monkeypatch.setattr(run2, 'stable_capture', lambda *args: SimpleNamespace(
        tool=[moves[-1].x, moves[-1].y, moves[-1].z], q=moves[-1].q))
    for i, source in enumerate(('survey-a', 'survey-b')):
        run2.acquire_live(('bed', source), planner, context, tmp_path, i)
    with pytest.raises(RuntimeError, match='declined'):
        run2.acquire_live(('bed', 'named'), planner, context, tmp_path, 2)
    state.ready_to_move = False
    with pytest.raises(run2.RobotError, match='not ready'):
        run2.acquire_live(('bed', 'survey-a'), planner, context, tmp_path, 3)
    state.ready_to_move = True
    planner.box['x'] = (-2, 2)
    with pytest.raises(ValueError, match='outside live workspace'):
        run2.acquire_live(('bed', 'survey-a'), planner, context, tmp_path, 4)
    assert moves == list(targets)


def scene():
    # Center a 100 mm marker under a downward-facing camera at z=400 mm.
    image = np.full((600, 800, 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.GridBoard((2, 2), 40, 20, dictionary)
    side = 150
    image[225:375, 325:475] = cv2.cvtColor(board.generateImage((side, side)), cv2.COLOR_GRAY2BGR)
    scan = SimpleNamespace(img=image, K=np.array([[600., 0, 400], [0, 600, 300], [0, 0, 1]]),
                           D=np.zeros(4), Rbc=np.diag([1., -1., -1.]),
                           tbc=np.array([50., 50., 400.]), tool=np.array([50., 50., 400.]),
                           q=(0., 1., 0., 0.))
    stones = []
    for i in range(2):
        stones.append(dict(type='rectangular', laying_order=i + 1, length_mm=195, width_mm=95,
                           height_mm=78, angle_deg=0, x_mm=100, y_mm=50 + i * 106,
                           cx0=0, cy0=i, wc=2, hc=1, ellipse_status='lay'))
    points = []
    for stone, z in zip(stones, [0., -78.]):
        x, y = np.meshgrid(np.arange(0, 201, 2), stone['y_mm'] + np.arange(-52, 53, 2))
        points.append(np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z))))
    scan.B = np.vstack(points)
    layout = dict(stones=stones, by_order={s['laying_order']: s for s in stones},
                  parameters={'real_interior_size_mm': 2435})
    return scan, layout


def test_marker_pose_and_depth_slot():
    scan, layout = scene()
    frame = plan2.locate_board(scan, (0, 0))
    assert frame.origin == pytest.approx([0, 0, 0], abs=5)
    assert frame.axes == pytest.approx(np.eye(3), abs=.02)
    slots = plan2.capture_bed(scan, frame, layout, 3)
    assert [s['laying_order'] for s, _ in slots] == [2]
    assert slots[0][1] == pytest.approx(-78, abs=5)
    shifted = plan2.locate_board(scan, (100, 200))
    assert shifted.to_base([100, 200, 0]) == pytest.approx(frame.origin)
    scan.img[:] = 255
    assert plan2.locate_board(scan, (0, 0)) is None


def test_a3_bed_pose_from_a_rotated_fisheye_view():
    scan, layout = scene()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((9, 6), 42, 31, dictionary)
    pattern = board.generateImage((756, 504))
    # A real fisheye pixel represents a ray. Paint this ray's known intersection
    # with the printed page, independently of the pose solver.
    ys, xs = np.indices(scan.img.shape[:2], dtype=np.float64)
    pixels = np.stack((xs, ys), axis=-1).reshape(-1, 1, 2)
    scan.D = np.array([.02, -.003, .001, 0.])
    rays = cv2.fisheye.undistortPoints(pixels, scan.K, scan.D).reshape(-1, 2)
    marker_xy = np.array([85., 125.])
    scan.tbc = np.r_[marker_xy + [189., 126.], 550.]
    turn = cv2.Rodrigues(np.array([0., 0., .32]))[0]
    scan.Rbc = turn @ np.diag([1., -1., -1.])
    base = np.column_stack([rays, np.ones(len(rays))]) @ scan.Rbc.T
    xy = (scan.tbc[:2] - scan.tbc[2] * base[:, :2] / base[:, 2, None]) - marker_xy
    uv = np.column_stack((2 * xy[:, 0], 2 * (252 - xy[:, 1]))).astype(np.float32)
    uv = uv.reshape(*xs.shape, 2)
    img = cv2.remap(pattern, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    scan.img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    planner = plan2.Planner(layout, marker_xy, Pose(0, 0, 0), dict(stack.SITE), 3, LAST_REAL_BOX)
    planner.observe(scan, 'bed')
    assert planner.frame.board_type == 'charuco-A3'
    assert planner.frame.origin == pytest.approx([0, 0, 0], abs=3)
    assert planner.frame.axes == pytest.approx(np.eye(3), abs=.01)
    assert [stone['laying_order'] for stone, _ in planner.slots] == [2]


def test_smaller_charuco_sheet_is_not_an_a3_bed_reference():
    scan, _ = scene()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    a4 = cv2.aruco.CharucoBoard((7, 5), 35, 26, dictionary)
    image = np.full((600, 800), 255, np.uint8)
    image[100:500, 120:680] = a4.generateImage((560, 400))
    scan.img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    assert plan2.locate_board(scan, (0, 0)) is None


def test_planner_chooses_views_and_builds_one_target(tmp_path, monkeypatch):
    scan, layout = scene()
    ref = Pose(999, 999, 999, (.5, .5, .5, .5))
    planner = plan2.Planner(layout, (0, 0), ref, dict(stack.SITE), 3, LAST_REAL_BOX)
    cand = dict(x=-350., y=50., angle=0., long_y=True)
    monkeypatch.setattr(stack, 'far_candidates', lambda *args: [cand])
    monkeypatch.setattr(stack, 'examine', lambda *args: stack.Stone(-350, 50, 0, True, -145,
                                                                    0, -145, 80, yaw=0, ok=True))
    other = SimpleNamespace(**vars(scan))
    other.B = np.tile([-350., 50., -145.], (200, 1))
    views = [('overview', 'first'), ('bed', 'unused'), ('close', 'second')]
    report = {'views': []}
    run2.discover(planner, views, lambda view, i: scan if i == 0 else other,
                  tmp_path, 3, report, lambda: None)
    assert [v['view'][0] for v in report['views']] == ['overview', 'close']
    assert report['result'] == 'target preview'
    assert report['views'][-1]['pile_stone_in_base'] == {
        'center_xy_mm': [-350, 50], 'top_z_mm': -145, 'long_axis_deg_from_x_mod_180': 90}
    assert planner.target['stone'] == 2
    assert planner.target['pick'].z == pytest.approx(-100)
    assert planner.target['place'].z == pytest.approx(62, abs=5)
    reference = planner.placement_reference(scan)
    assert reference.measure(scan, 2, 1, 5)['status'] == 'inconclusive'


def test_replay_refuses_missing_bed_and_unsafe_grip(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    raw = root / 'tests/data/stack'
    if not all((raw / f'scan{i}.npz').exists() for i in (1, 2)):
        pytest.skip('local depth recordings unavailable')
    poses = tmp_path / 'poses.json'
    poses.write_text('{"row_pick":{"x":0,"y":0,"z":0,"q":[0.5,0.5,0.5,0.5],"conf":[0,0,0,0]}}')
    monkeypatch.setattr(run2, 'connect', lambda **kw: pytest.fail('replay connected to robot'))
    rc = run2.main(['--view', f'pile={raw}/scan1.npz', '--view', f'close={raw}/scan2.npz',
                    '--handeye', str(raw/'handeye.json'), '--marker-xy', '0', '0', '--joint-mm', '3',
                    '--positions', str(poses), '--output', str(tmp_path)])
    assert rc == 2
    report = json.loads(next(tmp_path.glob('replay-*/report.json')).read_text())
    assert report['missing'] == ['bed', 'close']
    assert report['views'][-1]['rejections']


def test_execution_requires_live_observations():
    with pytest.raises(SystemExit):
        run2.main(['--view', 'overview=old.npz', '--marker-xy', '0', '0',
                   '--joint-mm', '3', '--execute', '--inspection-view', 'current'])


def test_discovery_retries_in_place_then_stops(tmp_path):
    scan, layout = scene()
    scan.img[:] = 255
    planner = plan2.Planner(layout, (0, 0), Pose(0, 0, 0), dict(stack.SITE), 3, LAST_REAL_BOX)
    report = {'views': []}
    run2.discover(planner, [('bed', 'look')], lambda view, i: scan, tmp_path, 4,
                  report, lambda: None, stationary_retry=True)
    assert [v['view'] for v in report['views']] == [['bed', 'look'], ['bed', 'current']]
    assert report['result'] == 'insufficient evidence'


def test_camera_only_trial_never_enters_motion_runner(tmp_path, monkeypatch):
    scan, layout = scene()
    monkeypatch.setattr(run2.plan, 'load_plan', lambda p: layout)
    robot = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(run2, 'connect', lambda sim: robot)
    monkeypatch.setattr(run2.run, 'workspace_box', lambda robot: LAST_REAL_BOX)
    monkeypatch.setattr(run2, 'acquire_live', lambda *args: scan)
    monkeypatch.setattr(run2.run, 'run', lambda *args, **kwargs: pytest.fail('unexpected motion'))
    poses = tmp_path / 'poses.json'
    poses.write_text(json.dumps({'row_pick': {'x': 0, 'y': 0, 'z': 0, 'q': [.5]*4, 'conf': [0]*4}}))
    code = run2.main(['--positions', str(poses), '--handeye', HANDEYE, '--live', '--view', 'bed=current', '--marker-xy', '0', '0',
                      '--joint-mm', '3', '--output', str(tmp_path), '--max-views', '1'])
    assert code == 2


def test_displaced_bed_updates_placement_and_obstacle_withholds_slot():
    scan, layout = scene()
    frame_a = plan2.locate_board(scan, (0, 0))
    delta = np.array([-280., 125., 0.])
    scan.tbc += delta
    scan.B += delta
    frame_b = plan2.locate_board(scan, (0, 0))
    assert frame_b.origin - frame_a.origin == pytest.approx(delta)
    assert len(plan2.capture_bed(scan, frame_b, layout, 3)) == 1
    scan.B = np.vstack((scan.B, frame_b.to_base([100., 156., -20.])))
    assert plan2.capture_bed(scan, frame_b, layout, 3) == []


def test_supervised_executor_records_motion_and_post_release_view(tmp_path, monkeypatch):
    from src.paving.robot import fake
    from src.paving import run
    scan, layout = scene()
    poses = tmp_path / 'poses.json'
    poses.write_text(json.dumps({'row_pick': {'x': 0, 'y': 0, 'z': 0, 'q': [.5]*4, 'conf': [0]*4}}))
    camera = SimpleNamespace(**vars(scan))
    camera.B = np.tile([-350., 50., -145.], (200, 1))
    seen = []
    def acquire(view, _planner, _context, _directory, index):
        seen.append(view[0])
        sample = camera if view[0] == 'close' else scan
        return SimpleNamespace(**vars(sample), name=f'{index:02d}_{view[0]}')
    def capture(_robot, _settings, _handeye, name, _directory):
        seen.append('inspect')
        return SimpleNamespace(**vars(scan), name=name)
    monkeypatch.setattr(run2, 'acquire_live', acquire)
    monkeypatch.setattr(run2, 'stable_capture', capture)
    monkeypatch.setattr(run2.plan, 'load_plan', lambda path: layout)
    monkeypatch.setattr(stack, 'far_candidates', lambda *args: [dict(x=-350., y=50., angle=0, long_y=True)])
    monkeypatch.setattr(stack, 'examine', lambda *args: stack.Stone(-350, 50, 0, True, -145, 0, -145, 80,
                                                                    yaw=0, ok=True))
    robot = fake.FakeRobot(start=Pose(0, 0, 400), time_scale=0, verbose=False)
    monkeypatch.setattr(fake, 'LIMITS', dict(LAST_REAL_BOX))
    monkeypatch.setattr(run2, 'connect', lambda sim: robot)
    monkeypatch.setattr(run.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr('builtins.input', lambda prompt: 'y')
    code = run2.main(['--live', '--execute', '--pile-model', 'geometry', '--inspection-view', 'current',
                      '--view', 'overview=current', '--view', 'close=candidate', '--handeye', HANDEYE,
                      '--marker-xy', '0', '0', '--joint-mm', '3', '--positions', str(poses),
                      '--output', str(tmp_path)])
    assert code == 2 and seen == ['overview', 'close', 'before_place', 'inspect', 'inspect']
    report = json.loads(next(tmp_path.glob('live-*/report.json')).read_text())
    assert report['motion_result'] == 'done'
    assert report['inspection_reference']['scan'] == '02_before_place.npz'
    assert report['inspection']['status'] == 'inconclusive'
    assert len(report['placement_attempts']) == 1
