"""Replay Plan 2 camera decisions or acquire live views for one supervised stone."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import plan, plan2, run, stack
from .bed_survey import BedSurvey
from .config import REPO
from .robot import Pose, RobotError, connect


CONFIG_DIR = Path(__file__).resolve().with_name('run2_config')


def validate_settings(settings):
    numeric = ('out_mm', 'along_mm', 'layer_top_z', 'pressed_z', 'layer_pitch', 'camera_room_mm',
               'cup_diameter_mm', 'cup_spacing_mm', 'close_tool_z_above_top')
    for key in numeric:
        value = settings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'Run2 settings require a finite number for {key}')
    for key in ('layer_pitch', 'cup_diameter_mm', 'cup_spacing_mm', 'close_tool_z_above_top'):
        if settings[key] <= 0:
            raise ValueError(f'Run2 settings require a positive {key}')
    for key in ('ref_pose', 'scan_pose', 'camera_ip', 'port_2d', 'port_3d'):
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError(f'Run2 settings require a value for {key}')


def view_spec(value):
    role, sep, source = value.partition('=')
    if role not in ('overview', 'pile', 'bed', 'close') or not sep or not source:
        raise argparse.ArgumentTypeError('expected overview|bed|pile|close=SOURCE')
    return role, source


def ask(message):
    return input(message + ' [y/N] ').strip().lower() == 'y'


def stable_capture(robot, settings, handeye, name, directory):
    before = robot.pose()
    scan = stack.grab_scan(robot, settings, handeye, name, directory, lens_info=Path(settings['wrist_lens_file']))
    after = robot.pose()
    for pose in (before, after):
        drift = math.dist((pose.x, pose.y, pose.z), scan.tool)
        rotation = abs(float(np.dot(pose.q, scan.q))) / (np.linalg.norm(pose.q) * np.linalg.norm(scan.q))
        if not math.isfinite(drift) or not math.isfinite(rotation) or drift > 1 or rotation < math.cos(math.radians(0.5)):
            raise ValueError('wrist moved during capture; discard observation')
    (directory / f'{name}.camera.json').write_text(json.dumps(
        {'camera': 'wrist', 'calibration': handeye, 'captured_at': time.time()}))
    return scan


def require_observation_pose(scan, target, role):
    xyz = [target.x, target.y, target.z]
    alignment = abs(np.dot(target.q, scan.q)) / (np.linalg.norm(target.q) * np.linalg.norm(scan.q))
    if not (math.dist(scan.tool, xyz) <= 2 and alignment >= math.cos(math.radians(.5))):
        raise ValueError(f'{role} view did not reach its requested pose')


def load_recording(path, handeye, wrist_only=False, *, lens_info=CONFIG_DIR / 'wrist_rgb.json'):
    if path.is_dir():
        meta = json.loads((path/'meta.json').read_text())
        moved = meta.get('moved_during_shot_mm')
        if meta.get('camera_error') or moved is None or not 0 <= moved <= 1:
            raise ValueError(f'failed or moving capture: {path}')
        calibration = Path(handeye).read_bytes()
        recorded = (meta.get('handeye') or {}).get('sha1')
        if recorded and hashlib.sha1(calibration).hexdigest()[:12] != recorded:
            raise ValueError(f'capture needs the original hand-eye calibration: {path}')
        pose = meta['robot_before']['pose']
        after = meta['robot_after']['pose']
        qa, qb = np.asarray(pose['q'], dtype=float), np.asarray(after['q'], dtype=float)
        if any(q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8 for q in (qa, qb)):
            raise ValueError(f'invalid wrist orientation: {path}')
        if abs(qa @ qb) / (np.linalg.norm(qa)*np.linalg.norm(qb)) < math.cos(math.radians(0.5)):
            raise ValueError(f'wrist rotated during capture: {path}')
        image = cv2.imread(str(path/'port0_O3R222_rgb.jpg'))
        points = stack.colour_points(np.load(path/'port2_O3R222_xyz.npy'), np.load(path/'port2_O3R222_distance.npy'), lens_info)
        return stack.make_scan(image, points, [pose[k] for k in ('x','y','z')], pose['q'],
                               json.loads(calibration), path.name)
    sidecar = path.with_suffix('.camera.json')
    if not sidecar.exists():
        return stack.load_scan(path, handeye)
    record = json.loads(sidecar.read_text())
    if wrist_only and record['camera'] != 'wrist':
        raise ValueError('close pickup and inspection require wrist recordings')
    image = cv2.imread(str(path.with_suffix('.png')))
    if image is None:
        raise ValueError(f'missing image for {path}')
    with np.load(path) as saved:
        return stack.make_scan(image, saved['P'], saved['tool'], saved['q'], record['calibration'], path.stem)


def wide_capture(config_path, name, directory, *, lens_info=None):
    """Fixed camera extrinsics in the arm base; T_base_cam.t_m is in metres."""
    cfg = json.loads(config_path.read_text())
    he = {'lens_fisheye': cfg['lens_fisheye'], 'T_tool0_cam': cfg['T_base_cam']}
    identity = Pose(0, 0, 0, (1, 0, 0, 0))
    scan = stack.grab_scan(None, cfg, he, name, directory, fixed_pose=identity,
                           lens_info=lens_info or config_path.parent / cfg['rgb_lens_info'])
    (directory / f'{name}.camera.json').write_text(json.dumps(
        {'camera': 'wide', 'calibration': he, 'captured_at': time.time()}))
    return scan


def reviewed_move(robot, target, box, purpose, *, confirm=True):
    here = robot.pose()
    for p in (here, target):
        if not np.isfinite(p.q).all() or abs(np.linalg.norm(p.q) - 1) > .001:
            raise ValueError(f'{purpose}: invalid tool orientation')
        for key in ('x', 'y', 'z'):
            lo, hi = box[key]
            if not lo <= getattr(p, key) <= hi:
                raise ValueError(f'{purpose}: {key} outside live workspace')
    if not robot.state().ready_to_move:
        raise RobotError('controller is not ready')
    print(f'{purpose}: tool from {here} to {target}')
    if confirm and not ask('Operator confirms empty gripper, clear full arm/tool sweep and reachable wrist path?'):
        raise RuntimeError('observation path declined')
    robot.move(target, speed=30, linear=True)


def aimed_wrist_pose(camera, focus, reference, handeye):
    """Place the calibrated optical centre at camera, aiming its +Z axis at focus."""
    extrinsic = handeye['T_tool0_cam']
    rc = np.asarray(extrinsic['R'])
    forward = focus - camera
    forward = forward / np.linalg.norm(forward)
    # Keep the wrist roll close to the taught observation orientation.
    right = (stack.quat_to_R(reference.q) @ rc)[:, 0]
    right = right - forward * (right @ forward)
    if np.linalg.norm(right) < .01:
        raise ValueError('degenerate wrist orientation for observation')
    right /= np.linalg.norm(right)
    camera_rotation = np.column_stack([right, np.cross(forward, right), forward])
    tool_rotation = camera_rotation @ rc.T
    rv = cv2.Rodrigues(tool_rotation)[0].ravel()
    angle = np.linalg.norm(rv)
    q = (1., 0., 0., 0.) if angle < 1e-8 else (math.cos(angle/2), *(rv * (math.sin(angle/2)/angle)))
    tool = camera - tool_rotation @ (1000 * np.asarray(extrinsic['t_m']))
    return Pose(*map(float, tool), tuple(q), reference.conf)


def bed_survey_poses(planner, handeye, here):
    """Two overlapping, oblique wrist views of the laying front at this parking position."""
    frame = planner.frame
    if frame is None:
        raise ValueError('a bed marker observation is required before the bed survey')
    stones = planner.layout['stones']
    # Use the edge of the existing paving as a survey target. No occupancy is
    # inferred from the drawing. Only camera observations qualify a slot.
    frontier = [s for s in stones if not s.get('already_laid') and s.get('ellipse_status') == 'lay']
    frontier.sort(key=lambda s: s['laying_order'])
    for stone in frontier:
        focus = frame.to_base([stone['x_mm'], stone['y_mm'], 0.])
        poses = []
        directions = []
        for sign_x, sign_y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            camera = focus + frame.axes @ np.array([sign_x*300, sign_y*300, 650])
            target = aimed_wrist_pose(camera, focus, here, handeye)
            if all(planner.box[k][0] <= getattr(target, k) <= planner.box[k][1] for k in ('x', 'y', 'z')):
                poses.append(target)
                directions.append(camera-focus)
        if len(poses) >= 2:
            a, b = min(((i, j) for i in range(len(poses)) for j in range(i)),
                       key=lambda ij: directions[ij[0]] @ directions[ij[1]])
            return poses[a], poses[b]
    raise ValueError('no pair of bed survey viewpoints within the current workspace')


def acquire_live(view, planner, context, directory, index):
    role, source = view
    robot, poses, handeye, wide = context
    name = f'{index:02d}_{role}'
    if source == 'wide':
        return wide_capture(wide, name, directory, lens_info=planner.settings.get('wide_lens_file'))
    if source != 'current':
        if source == 'adaptive-survey':
            target = planner.survey_target
            if role != 'bed' or target is None:
                raise ValueError('adaptive survey requires a generated bed viewpoint')
            target.conf = robot.pose().conf
        elif source in ('survey-a', 'survey-b'):
            if not planner.survey_poses:
                planner.survey_poses = bed_survey_poses(planner, handeye, robot.pose())
            target = planner.survey_poses[0 if source == 'survey-a' else 1]
        elif source == 'candidate':
            if not planner.candidates:
                raise ValueError('close view requested before finding a pile candidate')
            if planner.detector is not None:
                candidate = next(c for c in planner.candidates if c['id'] not in planner.attempted_close)
                planner.attempted_close.add(candidate['id'])
                focus = np.array([candidate['x'], candidate['y'], candidate['search_z']])
                camera = focus + [0, 0, planner.settings['close_tool_z_above_top']]
                target = aimed_wrist_pose(camera, focus, planner.reference, handeye)
            else:
                candidate = planner.candidates[0]
                he_offset = np.asarray(handeye['T_tool0_cam']['t_m']) * 1000
                target = stack.close_look_pose(candidate, planner.reference, planner.settings, he_offset)
                target.z = candidate['search_z'] + planner.settings['close_tool_z_above_top']
        else:
            if source not in poses:
                raise ValueError(f'unknown observation pose: {source}')
            target = run.load_pose(poses, source)
        bed_survey = role == 'bed' and source in ('survey-a', 'survey-b', 'adaptive-survey')
        reviewed_move(robot, target, planner.box, f'{role} observation', confirm=not bed_survey)
    scan = stable_capture(robot, planner.settings, handeye, name, directory)
    if source != 'current':
        require_observation_pose(scan, target, role)
    return scan


MAX_CORRECTION_RETRIES = 3
INSPECTION_HEIGHT_MM = 400.0  # optical centre to the expected brick top along the bed normal


def close_inspection_pose(planner, handeye, height_mm):
    stone, ground = planner.placement_slot()
    focus = planner.frame.to_base([stone['x_mm'], stone['y_mm'], ground + stone['height_mm']])
    camera = focus + planner.frame.axes[:, 2] * height_mm
    return aimed_wrist_pose(camera, focus, planner.target['place'], handeye)


def choose_inspection_reference(planner, observations, source):
    for view, scan, pose in reversed(observations):
        if source != 'auto' and view[1] != source:
            continue
        try:
            reference = planner.placement_reference(scan)
        except ValueError:
            continue
        return reference, pose
    return None


def execute_placement(robot, planner, reference, view_pose, handeye, tolerances, directory, report, save,
                      *, ask_user=None, move_to_view=None, capture=None):
    ask_user = ask if ask_user is None else ask_user
    move_to_view = reviewed_move if move_to_view is None else move_to_view
    capture = stable_capture if capture is None else capture
    target = planner.initial_placement_target(reference)
    attempts = report['placement_attempts'] = []
    for attempt in range(MAX_CORRECTION_RETRIES + 1):
        name = 'motion' if attempt == 0 else f'motion_retry_{attempt}'
        event = {'attempt': attempt + 1, 'started_at': time.time(), 'motion_log': f'{name}.json',
                 'pick': asdict(target['pick']), 'place': asdict(target['place'])}
        attempts.append(event)
        report['result'] = 'placing' if attempt == 0 else 'correcting'
        save()
        prompt = 'Initial placement' if attempt == 0 else f'Correction {attempt}/{MAX_CORRECTION_RETRIES}'
        if not robot.state().ready_to_move:
            raise RobotError('controller is not ready for placement')
        log = run.run(robot, [target], held_check=run.held_ask, raise_after=False,
                      confirm=lambda message: ask_user(f"{prompt}. {message.removesuffix(' [y/N] ')}"),
                      log_path=directory / event['motion_log'])
        event['motion_result'] = report['motion_result'] = log['result']
        if 'suction_left_on' in log:
            event['suction_left_on'] = log['suction_left_on']
        if log['result'] != 'done':
            report['result'] = 'motion incomplete'
            return 130 if log['result'] == 'interrupted' else 2

        report['result'] = 'placed; awaiting depth inspection'
        save()
        move_to_view(robot, view_pose, planner.box, 'return to depth inspection view')
        name = f"{len(report['views']):02d}_inspect" + (f'_retry_{attempt}' if attempt else '')
        captures = event['inspection_captures'] = []
        for suffix in ('', '_repeat'):
            frame_name = name + suffix
            try:
                scan = capture(robot, planner.settings, handeye, frame_name, directory)
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                result = {'order': reference.stone['laying_order'], 'status': 'inconclusive',
                          'reason': f'inspection capture failed: {exc}'}
            else:
                result = reference.measure(scan, *tolerances)
                result['scan'] = f'{frame_name}.npz'
            captures.append(result)
            save()
            if result['status'] != 'inconclusive':
                break
        event['inspection'] = report['inspection'] = result
        report['result'] = 'depth inspection; ' + result['status']
        save()
        print(json.dumps(result, indent=1))
        if result['status'] == 'verified':
            return 0
        if result['status'] == 'inconclusive':
            return 2
        if attempt == MAX_CORRECTION_RETRIES:
            report['result'] = 'correction limit reached'
            return 2
        try:
            target = planner.correction_target(reference, scan, result)
        except ValueError as exc:
            report.update(result='correction withheld', error=str(exc))
            print(f'Correction withheld: {exc}')
            return 2
    return 2


def overlay(scan, planner, directory, index):
    image = scan.img.copy()
    def mark(xyz, label, color):
        pc = (np.asarray(xyz) - scan.tbc) @ scan.Rbc
        if pc[2] <= 0:
            return
        uv = cv2.fisheye.projectPoints(pc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), scan.K, scan.D)[0].ravel()
        if np.all(np.isfinite(uv)) and np.all(uv >= 0) and np.all(uv < [image.shape[1], image.shape[0]]):
            pixel = tuple(uv.astype(int))
            cv2.circle(image, pixel, 6, color, 2)
            cv2.putText(image, label, pixel, cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    if planner.frame:
        for stone, ground in planner.slots:
            center = planner.frame.to_base([stone['x_mm'], stone['y_mm'], ground])
            mark(center, str(stone['laying_order']), (0, 200, 255))
    for c in planner.candidates:
        mark([c['x'], c['y'], c['search_z']], 'pile', (255, 200, 0))
    path = directory / f'{index:02d}_overlay.jpg'
    if not cv2.imwrite(str(path), image):
        raise OSError(f'could not write {path}')
    return path.name


def discover(planner, views, acquire, directory, limit, report, save, stationary_retry=False, survey=None):
    remaining = list(views)
    retry = None
    for index in range(limit):
        repeated = retry is not None
        pending_survey = next((v for v in remaining if v[1] in ('survey-a', 'survey-b')), None)
        if pending_survey and planner.frame is None:
            # Do not leave the bed to hunt piles if we failed to locate the marker.
            choices = [v for v in remaining if v[0] in ('bed', 'overview') and v[1] not in ('survey-a', 'survey-b')]
        else:
            choices = remaining
        view = retry or (pending_survey if planner.frame is not None and pending_survey else planner.next_view(choices))
        retry = None
        if view is None:
            break
        if not repeated:
            remaining.remove(view)
        before = planner.missing()
        scan = acquire(view, index)
        if scan.img is None or not len(scan.B) or not np.isfinite(scan.B).all():
            raise ValueError('invalid RGB or depth scan')
        planner.observe(scan, view[0])
        frame = planner.frame
        event = {'view': list(view), 'needed_before': before, 'missing': planner.missing(),
                 'processed_at': time.time(), 'tool_xyz': scan.tool.tolist(), 'q': list(scan.q),
                 'bed_origin_mm': frame.origin.tolist() if frame else None,
                 'bed_axes': frame.axes.tolist() if frame else None,
                 'marker_fit_px': frame.reprojection_px if frame else None,
                 'bed_board_type': frame.board_type if frame else None,
                 'empty_orders': [s['laying_order'] for s, _ in planner.slots],
                 'close_candidates_visited': sorted(planner.attempted_close),
                 'bed_slots_observed': {str(k): state for k, (state, _) in planner.bed_evidence.items()},
                 'pile_models': planner.modeled if view[0] == 'close' else [],
                 'pile_candidates': len(planner.candidates), 'rejections': list(planner.reasons),
                 'overlay': overlay(scan, planner, directory, index)}
        if view[0] == 'close' and planner.pickup is not None:
            stone = planner.pickup
            event['pile_stone_in_base'] = {
                'center_xy_mm': [float(stone.x), float(stone.y)],
                'top_z_mm': float(stone.top_z),
                'long_axis_deg_from_x_mod_180': float((stone.angle + (90 if stone.long_y else 0)) % 180),
            }
        if view[0] in ('overview', 'bed') and planner.bed_depth_views:
            report['bed_model'] = planner.save_bed_model(directory)
        report['views'].append(event)
        if survey is not None and view[0] == 'bed':
            reserve = 0 if survey.goal == 'map' else 2
            decision = survey.decide(planner, scan, directory/'bed-model.npz',
                                     limit-index-1-reserve, aimed_wrist_pose)
            if 'restored_model' in decision:
                report['bed_model'] = decision.pop('restored_model')
            if survey.goal in ('session', 'map') and planner.frame is not None and decision['action'] in ('complete', 'stop'):
                report['survey_checkpoint'] = survey.checkpoint(planner, directory)
            event['survey_decision'] = decision
            report['bed_survey'] = decision
            save()
            if decision['action'] == 'stop':
                report.update(result='incomplete bed survey', missing=[decision['reason']])
                save()
                return
            if decision['action'] == 'capture':
                planner.survey_target = survey.target
                retry = ('bed', 'adaptive-survey')
                continue
            if decision['action'] == 'retry_marker':
                retry = ('bed', 'current')
                continue
            if survey.goal == 'map':
                report['result'] = 'bed map complete'
                save()
                return
            planner.slots = [(s,z) for s,z in planner.slots
                             if s['laying_order'] in decision['confirmed_orders']]
            survey = None
            continue
        save()
        if planner.target and not any(v[1] in ('survey-a', 'survey-b') for v in remaining):
            break
        # One extra stationary frame for a transient obstruction. It consumes a view.
        anchor_found = view[0] == 'bed' and planner.frame is not None and pending_survey is not None
        if (stationary_retry and not repeated and not anchor_found
                and view[1] not in ('survey-a', 'survey-b', 'candidate') and planner.missing() == before):
            retry = (view[0], 'wide' if view[1] == 'wide' else 'current')
    report['missing'] = planner.missing()
    if planner.target:
        t = planner.target
        report['target'] = {**t, 'pick': asdict(t['pick']), 'place': asdict(t['place'])}
        report['result'] = 'target preview'
    else:
        report['result'] = 'insufficient evidence'
    save()


def command(argv=None, planning_only=False):
    parser = argparse.ArgumentParser(prog='plan2' if planning_only else 'run2', description=__doc__)
    parser.add_argument('--view', type=view_spec, action='append',
                        help='repeat ROLE=scan.npz for replay; live sources: current, wide, a taught look pose, or close=candidate')
    parser.add_argument('--marker-xy', type=float, nargs=2, required=True, metavar=('X', 'Y'),
                        help='plan X Y in mm of the bottom-left of the A3 checkerboard or four-tag pattern')
    parser.add_argument('--pile-model', choices=('paired', 'geometry', 'depth-first'),
                        help='depth-first (default for live runs: highest flat pile area from depth, camera over it, then '
                             'the model picks the stone; paving.pile_depth_first), paired two-view learned wrist model, or '
                             'legacy geometry (default for replays)')
    parser.add_argument('--slot-policy', choices=('easy', 'open'),
                        help='easy requires two adjacent observed free sides and prefers three')
    parser.add_argument('--pile-view', default='stack_view_high',
                        help='rough taught pile overview for automatic live discovery at this parking')
    parser.add_argument('--joint-mm', type=float, required=True, help='required free margin around the stone')
    parser.add_argument('--plan', type=Path, default=REPO / 'plan' / 'paving_plan.json')
    parser.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Run2 settings folder in the shared checkout')
    parser.add_argument('--positions', type=Path, help='explicit taught poses, overriding the Run2 profile')
    parser.add_argument('--handeye', type=Path, help='wrist calibration JSON; use the newly solved file for this session')
    parser.add_argument('--wide-calibration', type=Path,
                        help='fixed camera JSON: T_base_cam (R, t_m), lens_fisheye, rgb_lens_info, camera_ip, port_2d, port_3d')
    parser.add_argument('--bed-survey-goal', choices=('session', 'slot', 'map'), default='session',
                        help='automatic discovery: survey and reuse the bed, focus on one slot, or map only')
    parser.add_argument('--bed-coverage', type=float, default=.90,
                        help='fraction of 10 mm cells to measure for the map goal (default .90)')
    parser.add_argument('--max-views', type=int, help='total exposure limit (session: 22, map: 20, other: 8)')
    parser.add_argument('--output', type=Path, default=REPO / 'data' / 'runs' / 'run2', help='parent for a new unique run directory')
    if not planning_only:
        parser.add_argument('--live', action='store_true', help='capture live views; generated bed survey moves run automatically')
        parser.add_argument('--execute', action='store_true', help='supervised live placement with up to three depth-guided corrections')
        parser.add_argument('--inspection-view', default='auto',
                            help='auto aims a close wrist view over the slot; or select a taught pose or current')
        parser.add_argument('--inspection-height-mm', type=float, default=INSPECTION_HEIGHT_MM,
                            help='distance from camera to brick top for auto inspection (default: 400 mm)')
    parser.add_argument('--inspection-scan', type=Path, help='post-placement recorded depth scan for replay')
    parser.add_argument('--before-inspection-scan', type=Path, help='matching empty-slot depth scan for replay')
    parser.add_argument('--position-tolerance-mm', type=float, default=2.0, help='planar center error limit')
    parser.add_argument('--yaw-tolerance-deg', type=float, default=1.0, help='planar angle error limit')
    parser.add_argument('--height-tolerance-mm', type=float, default=5.0, help='top height error limit across the brick')
    a = parser.parse_args(argv)
    live, execute = getattr(a, 'live', False), getattr(a, 'execute', False)
    automatic = not a.view
    if a.max_views is None:
        a.max_views = {'session': 22, 'map': 20, 'slot': 8}[a.bed_survey_goal] if automatic else 8
    if automatic:
        if not live:
            parser.error('replay requires --view ROLE=SCAN')
        a.view = [('bed', 'current')]
        if a.bed_survey_goal != 'map':
            if a.max_views < 4:
                parser.error('reserve at least two bed and two pile views for automatic placement discovery')
            a.view += [('pile', a.pile_view)] + [('close', 'candidate')] * (a.max_views - 2)
    if a.bed_survey_goal == 'map' and (not automatic or execute):
        parser.error('map survey requires automatic live preview')
    if not 0 < a.bed_coverage <= 1:
        parser.error('bed coverage must be greater than zero and at most one')
    method = a.pile_model or ('depth-first' if live else 'geometry')
    policy = a.slot_policy or ('easy' if automatic else 'open')
    if method in ('paired', 'depth-first') and any(source == 'wide' for _, source in a.view):
        parser.error(f'{method} discovery uses wrist views only')
    if not all(map(math.isfinite, [*a.marker_xy, a.joint_mm])) or a.joint_mm < 0 or a.max_views < 1:
        parser.error('supply finite marker coordinates, a nonnegative joint and a positive view limit')
    if execute and not live:
        parser.error('--execute requires --live')
    if live and (not math.isfinite(a.inspection_height_mm) or a.inspection_height_mm <= 0):
        parser.error('inspection height must be positive and finite')
    if live and (a.inspection_scan or a.before_inspection_scan):
        parser.error('live inspection requires a fresh capture')
    if a.before_inspection_scan and not a.inspection_scan:
        parser.error('--before-inspection-scan requires --inspection-scan')
    tolerances = (a.position_tolerance_mm, a.yaw_tolerance_deg, a.height_tolerance_mm)
    if any(not math.isfinite(v) or v <= 0 for v in tolerances):
        parser.error('inspection tolerances must be positive and finite')
    if live and any(source == 'wide' for _, source in a.view) and not a.wide_calibration:
        parser.error('wide view requires --wide-calibration')
    if live and any(source == 'wide' and role != 'overview' for role, source in a.view):
        parser.error('the fixed wide camera supplies overview observations')
    if execute and a.inspection_view in ('wide', 'candidate'):
        parser.error('inspection requires a wrist pose or current')
    if live and any(source == 'candidate' and role != 'close' for role, source in a.view):
        parser.error('candidate source is for close views')
    a.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='live-' if live else 'replay-', dir=a.output))
    print(f'Run directory: {directory}')
    report = {'mode': 'live' if live else 'replay', 'result': 'starting', 'pile_model': method, 'automatic_views': automatic, 'slot_policy': policy, 'views': []}
    def save():
        tmp = directory / 'report.tmp'
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(directory / 'report.json')
    robot = None
    try:
        # Freeze inputs once. In particular, a laptop site edit during a run cannot change a later capture.
        sources = {
            'stack.json': a.config_dir / 'stack.json',
            'handeye.json': a.handeye or a.config_dir / 'handeye.json',
            'positions.json': a.positions or a.config_dir / 'positions.json',
            'wrist_rgb.json': a.config_dir / 'wrist_rgb.json',
            'plan.json': a.plan,
        }
        if a.wide_calibration:
            sources['wide.json'] = a.wide_calibration
        inputs = directory / 'inputs'
        inputs.mkdir()
        report['inputs'] = {}
        for name, path in sources.items():
            content = path.read_bytes()
            (inputs / name).write_bytes(content)
            report['inputs'][name] = {'file': str(path.resolve()), 'sha256': hashlib.sha256(content).hexdigest()}
        if a.wide_calibration:
            wide = json.loads((inputs / 'wide.json').read_text())
            path = a.wide_calibration.parent / wide['rgb_lens_info']
            content = path.read_bytes()
            (inputs / 'wide_lens.json').write_bytes(content)
            report['inputs']['wide_lens.json'] = {'file': str(path.resolve()), 'sha256': hashlib.sha256(content).hexdigest()}
        settings = json.loads((inputs / 'stack.json').read_text())
        validate_settings(settings)
        run_lens = json.loads((inputs / 'wrist_rgb.json').read_text())['extrinsic_optic_to_user']
        if not all(math.isfinite(run_lens[k]) for k in ('rot_x', 'rot_y', 'rot_z', 'trans_x', 'trans_y', 'trans_z')):
            raise ValueError('invalid Run2 wrist lens transform')
        report['settings'] = dict(settings)
        print(f"Run2 settings: {sources['stack.json'].resolve()}  "
              f"cup offsets {settings['out_mm']}, {settings['along_mm']} mm; camera clearance {settings['camera_room_mm']} mm")
        settings['wrist_lens_file'] = str(inputs / 'wrist_rgb.json')
        if a.wide_calibration:
            settings['wide_lens_file'] = inputs / 'wide_lens.json'
        poses = json.loads((inputs / 'positions.json').read_text())
        handeye_path = inputs / 'handeye.json'
        he = json.loads(handeye_path.read_bytes())
        report['handeye'] = report['inputs']['handeye.json']
        if settings['ref_pose'] not in poses:
            raise ValueError(f"missing reference tool orientation {settings['ref_pose']} in {sources['positions.json']}")
        detector = None
        if method in ('paired', 'depth-first') and any(role in ('pile', 'close', 'overview') for role, _ in a.view):
            # Fail before moving the arm if the analysis runtime is unavailable.
            from .pile_runtime import open_detector
            detector = open_detector(directory) if method == 'paired' else open_detector(
                directory, method, cup_offset={k: settings[k] for k in ('out_mm', 'along_mm')})
        if automatic and a.bed_survey_goal != 'map' and a.pile_view not in poses:
            raise ValueError(f'rough pile observation pose {a.pile_view!r} missing for this parking')
        box = run.LAST_REAL_BOX
        if live:
            robot = connect(sim=False)
            box = run.workspace_box(robot)
            if not box:
                raise ValueError('live workspace unavailable')
        planner = plan2.Planner(plan.load_plan(inputs / 'plan.json'), a.marker_xy, run.load_pose(poses, settings['ref_pose']),
                                settings, a.joint_mm, box, detector=detector, stationary_bed=automatic, slot_policy=policy)
        observations = []

        def acquire(view, index):
            if live:
                scan = acquire_live(view, planner, (robot, poses, he, inputs / 'wide.json'), directory, index)
                if execute and view[0] in ('overview', 'bed') and view[1] != 'wide':
                    observations.append((view, scan, Pose(*scan.tool, scan.q, robot.pose().conf)))
                return scan
            return load_recording(Path(view[1]), handeye_path, wrist_only=method in ('paired', 'depth-first') or view[0] == 'close',
                                  lens_info=inputs / 'wrist_rgb.json')
        session_identity = ['run2', {name: entry['sha256'] for name, entry in report['inputs'].items()},
                            planner.layout.get('stones', []), a.marker_xy, a.joint_mm]
        key = hashlib.sha256(json.dumps(session_identity, sort_keys=True).encode()).hexdigest()
        report.update(started_at=time.time(), bed_session_key=key)
        survey = BedSurvey(he, a.bed_survey_goal, a.bed_coverage, session_key=key) if automatic else None
        discover(planner, a.view, acquire, directory, a.max_views, report, save, stationary_retry=live, survey=survey)
        if report['result'] == 'bed map complete':
            print(f"Bed depth coverage: {report['bed_survey']['measured_percent']}%")
            return 0
        if not planner.target:
            print(f"Insufficient evidence: {', '.join(report['missing'])}.")
            return 2
        print(json.dumps(report['target'], indent=1))
        if execute:
            if not robot.state().ready_to_move or not ask(
                    'Reviewed overlay against independent bed references, measured grip/seat heights, slot fit and full carry path?'):
                raise RuntimeError('physical cycle declined or controller unavailable')
            source = a.inspection_view
            index = len(report['views'])
            try:
                target = None
                if source == 'auto':
                    target = close_inspection_pose(planner, he, a.inspection_height_mm)
                elif source != 'current':
                    selected = choose_inspection_reference(planner, observations, source)
                    if selected is not None:
                        _, target = selected
                if target is None:
                    before = acquire_live(('before_place', source), planner, (robot, poses, he, None), directory, index)
                else:
                    reviewed_move(robot, target, planner.box, 'close empty-slot depth observation')
                    before = stable_capture(robot, settings, he, f'{index:02d}_before_place', directory)
                    require_observation_pose(before, target, 'empty-slot')
                reference = planner.placement_reference(before)
                view_pose = Pose(*before.tool, before.q, robot.pose().conf)
            except (ValueError, OSError, RuntimeError, cv2.error):
                report['slot_recheck_failed'] = time.time()
                raise
            report['inspection_reference'] = {'scan': f'{reference.scan.name}.npz', 'tool_pose': asdict(view_pose),
                                              'bedding_height_mm': reference.ground,
                                              'camera_standoff_mm': reference.standoff_mm()}
            save()
            return execute_placement(robot, planner, reference, view_pose, he, tolerances, directory, report, save)
        if a.inspection_scan:
            after = load_recording(a.inspection_scan, handeye_path, wrist_only=True, lens_info=inputs / 'wrist_rgb.json')
            if a.before_inspection_scan:
                before = load_recording(a.before_inspection_scan, handeye_path, wrist_only=True, lens_info=inputs / 'wrist_rgb.json')
                reference = planner.placement_reference(before)
                report['inspection_reference'] = {'scan': str(a.before_inspection_scan),
                                                  'bedding_height_mm': reference.ground}
                result = reference.measure(after, *tolerances)
            else:
                stone, _ = planner.placement_slot()
                height = plan2.surface(planner.frame.local_points(after), stone, -8)
                result = {'order': stone['laying_order'], 'status': 'inconclusive',
                          'observed_top_relative_to_marker_mm': height,
                          'reason': 'empty-slot depth reference is needed to isolate the brick footprint'}
            report['inspection'] = {**result, 'scan': str(a.inspection_scan)}
            report['result'] = 'depth replay; ' + result['status']
            print(json.dumps(report['inspection'], indent=1))
            return 0 if result['status'] == 'verified' else 2
        return 0
    except SystemExit as exc:
        report.update(result='stopped', error=str(exc))
        print(f'Stopped: {exc}')
        return 2
    except KeyboardInterrupt:
        report['result'] = 'interrupted'
        return 130
    except (ImportError, OSError, ValueError, KeyError, RuntimeError, EOFError, cv2.error) as exc:
        report.update(result='stopped', error=str(exc))
        print(f'Stopped: {exc}')
        return 2
    finally:
        save()
        if robot is not None:
            robot.close()


def main(argv=None):
    return command(argv)


if __name__ == '__main__':
    raise SystemExit(main())
