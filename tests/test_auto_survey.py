"""Automatic wrist view planning and the measured-bed/pile boundary."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.paving import pile_runtime, plan2, run2, stack
from src.paving.robot import Pose

from test_plan2 import scene


def test_two_oblique_views_aim_through_calibrated_camera():
    _, layout = scene()
    planner = plan2.Planner(layout, (0, 0), Pose(0, 0, 400), dict(stack.SITE), 3,
                            {k: [-1500, 1500] for k in 'xyz'})
    planner.frame = plan2.BedFrame(np.zeros(3), np.eye(3), 0)
    he = {'T_tool0_cam': {'R': np.eye(3), 't_m': [.045, -.08, .11]}}
    poses = run2.bed_survey_poses(planner, he, Pose(0, 0, 400, (0, 1, 0, 0)))
    axes = []
    for p in poses:
        rt = stack.quat_to_R(p.q)
        camera = [p.x, p.y, p.z] + rt @ (1000*np.asarray(he['T_tool0_cam']['t_m']))
        direction = rt[:, 2]
        hit = camera - direction * camera[2]/direction[2]
        assert hit == pytest.approx([100, 50, 0], abs=.001)
        axes.append(direction)
    assert axes[0] @ axes[1] < .85


def test_easy_slots_require_two_adjacent_observed_free_sides():
    coords = [(1, 1), (0, 1), (1, 0), (2, 1), (1, 2)]
    stones = [dict(cx0=x, cy0=y, wc=1, hc=1, laying_order=i, ellipse_status='lay')
              for i, (x, y) in enumerate(coords)]
    layout = {'by_order': dict(enumerate(stones))}
    evidence = {i: ('empty', -78) for i in range(5)}
    evidence[1] = ('filled', 0)
    options = [(stones[0], -78)]
    assert plan2.easy_slots(layout, evidence, options) == options
    evidence[3] = ('unknown', None)
    assert plan2.easy_slots(layout, evidence, options) == []


def test_auto_cli_confirms_slot_before_pile_and_aims_own_close(tmp_path, monkeypatch):
    scan, layout = scene()
    pile = SimpleNamespace(**vars(scan))
    pile.tbc = np.array([-350., 50., 600.])
    pile.B = np.tile([-350., 50., -145.], (200, 1))
    close = SimpleNamespace(**vars(pile))
    close.tbc = pile.tbc - [0, 0, 200]
    candidate = dict(id=6, x=-350., y=50., angle=0., long_y=True, search_z=-145.)
    class Detector:
        def propose(self, s, z):
            assert s is pile
            return [candidate]
        def match(self, far, near, candidates):
            assert far is pile and near is close and candidates == [candidate]
            return [dict(id=6, reason='ambiguous depth')]

    def open_detector(folder, kind, *, cup_offset):
        assert kind == 'depth-first'
        assert cup_offset == {'out_mm': 30.0, 'along_mm': 0.0}
        return Detector()

    monkeypatch.setattr(pile_runtime, 'open_detector', open_detector)
    monkeypatch.setattr(stack, 'site', lambda: pytest.fail('Run2 read legacy site settings'))
    monkeypatch.setattr(run2.plan, 'load_plan', lambda path: layout)
    monkeypatch.setattr(run2, 'connect', lambda sim: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(run2.run, 'workspace_box', lambda robot: {k: [-1500, 1500] for k in 'xyz'})
    monkeypatch.setattr(run2.run, 'run', lambda *a, **kw: pytest.fail('preview attempted pickup'))
    seen = []
    def acquire(view, planner, ctx, folder, index):
        seen.append(view)
        if view[1] == 'adaptive-survey':
            angled = SimpleNamespace(**vars(scan))
            angled.img = np.zeros_like(scan.img)
            angled.tbc = scan.tbc + [300, 0, 0]
            return angled
        return {'bed': scan, 'pile': pile, 'close': close}[view[0]]
    monkeypatch.setattr(run2, 'acquire_live', acquire)
    poses = tmp_path/'poses.json'
    poses.write_text(json.dumps({k: {'x': 0, 'y': 0, 'z': 0, 'q': [1,0,0,0], 'conf': [0]*4}
                                 for k in ('row_pick', 'stack_view_high')}))
    assert run2.main(['--live', '--positions', str(poses), '--handeye', str(stack.first_file(stack.HANDEYE_CANDIDATES)),
                      '--marker-xy', '0', '0', '--joint-mm', '3',
                      '--bed-survey-goal', 'slot', '--slot-policy', 'open', '--max-views', '4', '--output', str(tmp_path)]) == 2
    assert seen == [('bed','current'), ('bed','adaptive-survey'),
                    ('pile','stack_view_high'), ('close','candidate')]
    report = json.loads(next(tmp_path.glob('live-*/report.json')).read_text())
    assert report['settings']['camera_room_mm'] == 30
    assert report['inputs']['positions.json']['file'] == str(poses)
    assert (next(tmp_path.glob('live-*')) / 'inputs' / 'positions.json').read_bytes() == poses.read_bytes()
    assert report['views'][-1]['rejections'] == ['pile #6: ambiguous depth']
    assert report['bed_model']['views'] == 2
    assert report['bed_survey']['confirmed_orders'] == [2]
    model = np.load(next(tmp_path.glob('live-*/bed-model.npz')))
    assert np.isnan(model['top_z_mm'][model['sample_count'] == 0]).all()
    assert model['sample_count'].sum() > 0


def test_map_choose_view_over_missing_depth_and_stop_at_actual_coverage(tmp_path):
    from src.paving.bed_survey import BedSurvey

    scan, layout = scene()
    planner = plan2.Planner(layout, (0, 0), Pose(0, 0, 400), dict(stack.SITE), 3,
                            {k: [-4000, 4000] for k in 'xyz'})
    planner.frame = plan2.BedFrame(np.zeros(3), np.eye(3), 0)
    he = {'T_tool0_cam': {'R': np.eye(3), 't_m': np.zeros(3)}}
    survey = BedSurvey(he, 'map', .90)
    grid = tmp_path/'grid.npz'
    counts = np.ones((244, 244), int)
    counts[:, 160:] = 0
    np.savez(grid, sample_count=counts)
    decision = survey.decide(planner, scan, grid, 3, run2.aimed_wrist_pose)
    assert decision['action'] == 'capture'
    assert decision['focus_bed_xy_mm'][0] >= 1600
    assert survey.decide(planner, scan, grid, 0, run2.aimed_wrist_pose)['action'] == 'stop'
    counts[:, 160:] = 1
    np.savez(grid, sample_count=counts)
    assert survey.decide(planner, scan, grid, 0, run2.aimed_wrist_pose)['action'] == 'complete'


@pytest.mark.parametrize('covered, expected', [(False, 'stop'), (True, 'complete')])
def test_twentieth_bed_photo_scored_with_oversized_budget(tmp_path, covered, expected):
    from src.paving.bed_survey import BedSurvey

    scan, layout = scene()
    planner = plan2.Planner(layout, (0, 0), Pose(0, 0, 400), dict(stack.SITE), 3,
                            {k: [-4000, 4000] for k in 'xyz'})
    grid = tmp_path/'grid.npz'
    survey = BedSurvey({}, 'map', .90)
    # Count the failed initial marker photo and its successful retry in this run.
    assert survey.decide(planner, scan, grid, 99, None)['action'] == 'retry_marker'
    planner.observe(scan, 'bed')
    np.savez(grid, sample_count=np.ones((2, 2), int) * covered)
    survey.cameras.extend([scan.tbc] * 18)
    decision = survey.decide(planner, scan, grid, 80, None)
    assert (decision['photos'], decision['action']) == (20, expected)
    if not covered:
        assert 'hard limit' in decision['reason']


def test_stale_depth_or_same_direction_cannot_confirm_slot(tmp_path):
    from src.paving.bed_survey import BedSurvey

    scan, layout = scene()
    planner = plan2.Planner(layout, (0, 0), Pose(0, 0, 400), dict(stack.SITE), 3,
                            {k: [-2000, 2000] for k in 'xyz'})
    planner.observe(scan, 'bed')
    planner.save_bed_model(tmp_path)
    survey = BedSurvey({'T_tool0_cam': {'R': np.eye(3), 't_m': np.zeros(3)}}, 'slot', .9)
    def observe():
        return survey.decide(planner, scan, tmp_path/'bed-model.npz', 2, run2.aimed_wrist_pose)
    assert observe()['action'] == 'capture'
    assert observe()['confirmed_orders'] == []
    scan.B = scan.B[:100]
    scan.tbc += [300, 0, 0]
    assert observe()['confirmed_orders'] == []


def test_session_map_reused_after_anchor_check_and_failed_motion_invalidates_slot(tmp_path):
    from src.paving.bed_survey import BedSurvey
    scan, layout = scene()
    layout['parameters']['real_interior_size_mm'] = 215
    def planner():
        obj = plan2.Planner(layout, (0, 0), Pose(0, 0, 400), dict(stack.SITE), 3,
                            {k: [-2000, 2000] for k in 'xyz'})
        obj.observe(scan, 'bed')
        return obj
    first = planner()
    source = tmp_path/'live-first'
    source.mkdir()
    key = 'test session'
    session = BedSurvey({}, 'session', .5, session_key=key)
    checkpoint = session.checkpoint(first, source)
    log = dict(started_at=0, bed_session_key=key, survey_checkpoint=checkpoint)
    (source/'report.json').write_text(json.dumps(log))
    next_dir = tmp_path/'live-next'
    next_dir.mkdir()
    # Marker alone on subsequent runs returns no depth on the paving front.
    scan.B = scan.B[:0]
    second = planner()
    resume = BedSurvey({}, 'session', .5, session_key=key)
    decision = resume.decide(second, scan, next_dir/'bed-model.npz', 0, None)
    assert decision['action'] == 'complete' and decision['confirmed_orders'] == [2]
    assert decision['reused_map'] == source.name
    log.update(target={'stone': 2}, placement_attempts=[{'started_at': checkpoint['time']+1}])
    (source/'report.json').write_text(json.dumps(log))
    third = planner()
    BedSurvey({}, 'session', .5, session_key=key).restore(third, next_dir)
    assert third.bed_evidence[2][0] == 'unknown'
    fourth = planner()
    fourth.frame.origin[0] += 20
    BedSurvey({}, 'session', .5, session_key=key).restore(fourth, next_dir)
    assert not fourth.bed_evidence


def test_run2_profile_missing_stops_before_controller(tmp_path, monkeypatch):
    monkeypatch.setattr(run2, 'connect', lambda **kw: pytest.fail('connected with a missing Run2 profile'))
    assert run2.main(['--live', '--view', 'bed=current', '--config-dir', str(tmp_path / 'missing'),
                      '--output', str(tmp_path), '--marker-xy', '0', '0', '--joint-mm', '3']) == 2
    report = json.loads(next(tmp_path.glob('live-*/report.json')).read_text())
    assert report['result'] == 'stopped'
    assert 'stack.json' in report['error']


def test_mac_depth_worker_receives_run2_offset_and_camera_geometry(tmp_path, monkeypatch):
    from src.paving import pile_depth_first

    offset = {'out_mm': 33, 'along_mm': 4}
    scan, _ = scene()
    scan.cam_in_tool = np.array([0., 20., 30.])
    monkeypatch.setattr(pile_depth_first.pile_model, 'Detector', lambda device: None)

    def match(detector, far, close, candidates):
        assert detector.cup_offset == offset
        np.testing.assert_array_equal(close.cam_in_tool, scan.cam_in_tool)
        return []

    def worker_call(command, **kwargs):
        operation, folder, kind = command[-3:]
        pile_runtime.worker(operation, Path(folder), kind)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pile_depth_first.DepthFirstDetector, 'match', match)
    monkeypatch.setattr(pile_runtime.subprocess, 'run', worker_call)
    detector = pile_runtime.MacDetector(tmp_path, 'python', 'depth-first', offset)
    assert detector.match(scan, scan, []) == []
