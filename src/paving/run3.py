"""Run 3 uses the depth-first pickup from the 29 Nov 2026 night slot.

Depth-first pile pickup (Vlad) with that night's fixes in depth_first3.py: noise-proof top layer, closest stone
to the robot first, grip decided by stack.check_grip. Uses the shared stack.py (clean_depth). Run with the laptop's
~/paving-ml python. Live execution supports supervised correction during descent.

Replay Plan 2 camera decisions or acquire live views for one supervised stone."""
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

from . import held_paver, plan, plan2, run, stack
from .bed_survey import BedSurvey
from .config import POSITIONS, REPO, RUNS
from .robot import Pose, RobotError, connect


def view_spec(value):
    role, sep, source = value.partition('=')
    if role not in ('overview', 'pile', 'bed', 'close') or not sep or not source:
        raise argparse.ArgumentTypeError('expected overview|bed|pile|close=SOURCE')
    return role, source


def ask(message):
    return input(message + ' [y/N] ').strip().lower() == 'y'


def stable_capture(robot, settings, handeye, name, directory):
    before = robot.pose()
    scan = stack.grab_scan(robot, settings, handeye, name, directory)
    after = robot.pose()
    for pose in (before, after):
        drift = math.dist((pose.x, pose.y, pose.z), scan.tool)
        rotation = abs(float(np.dot(pose.q, scan.q))) / (np.linalg.norm(pose.q) * np.linalg.norm(scan.q))
        if drift > 1 or rotation < math.cos(math.radians(0.5)):
            raise ValueError('wrist moved during capture; discard observation')
    (directory / f'{name}.camera.json').write_text(json.dumps(
        {'camera': 'wrist', 'calibration': handeye, 'captured_at': time.time()}))
    return scan


def load_recording(path, handeye, wrist_only=False):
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
        points = stack.colour_points(np.load(path/'port2_O3R222_xyz.npy'), np.load(path/'port2_O3R222_distance.npy'))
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


def wide_capture(config_path, name, directory):
    """Fixed camera extrinsics in the arm base; T_base_cam.t_m is in metres."""
    cfg = json.loads(config_path.read_text())
    he = {'lens_fisheye': cfg['lens_fisheye'], 'T_tool0_cam': cfg['T_base_cam']}
    identity = Pose(0, 0, 0, (1, 0, 0, 0))
    scan = stack.grab_scan(None, cfg, he, name, directory, fixed_pose=identity,
                           lens_info=config_path.parent / cfg['rgb_lens_info'])
    (directory / f'{name}.camera.json').write_text(json.dumps(
        {'camera': 'wide', 'calibration': he, 'captured_at': time.time()}))
    return scan


def reviewed_move(robot, target, box, purpose, *, confirm=True, speed=30):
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
    robot.move(target, speed=speed, linear=True)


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
        return wide_capture(wide, name, directory)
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
        xyz = [target.x, target.y, target.z]
        alignment = abs(np.dot(target.q, scan.q)) / (np.linalg.norm(target.q) * np.linalg.norm(scan.q))
        if math.dist(scan.tool, xyz) > 2 or alignment < math.cos(math.radians(.5)):
            raise ValueError(f'{role} view did not reach its requested pose')
    return scan


MAX_CORRECTION_RETRIES = 3
MAX_DESCENT_RETRIES = 3
MAX_ALIGNMENT_SHIFT_MM = 30.0
MAX_ALIGNMENT_TURN_DEG = 15.0
MAX_ALIGNMENT_TILT_DEG = 8.0
MAX_ALIGNMENT_HEIGHT_MM = 10.0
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


def capture_inspection_reference(robot, planner, handeye, directory, report, save, height, try_next_slot):
    index = len(report['views'])
    for check in range(len(planner.slots)):
        try:
            target = close_inspection_pose(planner, handeye, height)
            reviewed_move(robot, target, planner.box, 'close empty-slot depth observation')
            name = f'{index:02d}_before_place' + (f'_{check}' if check else '')
            before = stable_capture(robot, planner.settings, handeye, name, directory)
            return planner.placement_reference(before), Pose(*before.tool, before.q, robot.pose().conf)
        except ValueError as exc:
            report['slot_recheck_failed'] = time.time()
            if not try_next_slot:
                raise
            order = planner.target['stone']
            print(f'Skipping slot {order}: {exc}')
            report.setdefault('slot_rejections', []).append({'order': order, 'reason': str(exc)})
            planner.slots = [(stone, z) for stone, z in planner.slots if stone['laying_order'] != order]
            planner.target = planner.build_target()
            if planner.target is None:
                raise ValueError('no remaining easy slot with a verified entry path') from exc
            t = planner.target
            report.pop('slot_recheck_failed')
            report['target'] = {**t, 'pick': asdict(t['pick']), 'place': asdict(t['place'])}
            save()
    raise ValueError('no eligible slot for close inspection')


def require_recovery_pose(actual, target, purpose, *, position_mm=2., rotation_deg=1.):
    distance = math.dist((actual.x, actual.y, actual.z), (target.x, target.y, target.z))
    rotation = abs(float(np.dot(actual.q, target.q))) / (np.linalg.norm(actual.q) * np.linalg.norm(target.q))
    if not (distance <= position_mm and rotation >= math.cos(math.radians(rotation_deg / 2))):
        raise RobotError(f'{purpose}: tool is outside the expected pose')


def inspect_held_paver(robot, planner, handeye, wide, directory, name, hover, top, axes, size):
    """Read a fresh wrist view, falling back to a calibrated fixed view if available."""
    here = robot.pose()
    require_recovery_pose(here, hover, 'held paver inspection', position_mm=.5, rotation_deg=.25)
    errors = []
    for source in ('wrist', 'wide') if wide else ('wrist',):
        capture_name = name if source == 'wrist' else name + '_wide'
        try:
            if source == 'wrist':
                scan = stable_capture(robot, planner.settings, handeye, capture_name, directory)
                require_recovery_pose(Pose(*scan.tool, scan.q), here, 'held wrist capture',
                                      position_mm=.5, rotation_deg=.25)
            else:
                scan = wide_capture(wide, capture_name, directory)
            face = held_paver.measure(scan.B, top, axes, size)
        except (KeyError, ValueError, RuntimeError, OSError, cv2.error) as exc:
            errors.append(f'{source}: {exc}')
            continue
        require_recovery_pose(robot.pose(), here, 'held depth capture', position_mm=.5, rotation_deg=.25)
        return face, here, scan, {'source': source, 'scan': f'{capture_name}.npz'}
    raise ValueError('cannot verify held paver pose from depth (' + ', '.join(errors) + ')')


def held_slot_geometry(planner, reference):
    stone = reference.stone
    bed = planner.frame
    top = bed.to_base([stone['x_mm'], stone['y_mm'], reference.ground + stone['height_mm']])
    axes = np.column_stack((bed.axes[:, :2] @ plan2.stone_axes(stone['angle_deg']), bed.axes[:, 2]))
    return top, axes, np.array([stone['length_mm'], stone['width_mm']])


def require_held_camera_view(planner, reference, handeye, wide):
    """Check that each planned stop has a camera with a view before picking up the paver."""
    top, axes, size = held_slot_geometry(planner, reference)
    target = planner.target
    seat = target['place']
    tool_axes = stack.quat_to_R(seat.q)
    wrist = handeye['T_tool0_cam']
    wrist_axes = tool_axes @ np.asarray(wrist['R'])
    wrist_at_seat = np.array([seat.x, seat.y, seat.z]) + tool_axes @ (1000 * np.asarray(wrist['t_m']))
    if held_paver.outline_in_view(top, axes, size, wrist_at_seat, wrist_axes, handeye['lens_fisheye']):
        return
    if wide:
        config = json.loads(wide.read_text())
        fixed = config['T_base_cam']
        camera = 1000 * np.asarray(fixed['t_m'])
        camera_axes = np.asarray(fixed['R'])
        carry = target['carry_z'] - seat.z
        slide = target.get('slide')
        approach = (*slide[:2], carry) if slide else (0., 0., target['guarded_descent_mm'])
        offsets = ((0., 0., carry), approach)
        if all(held_paver.outline_in_view(top + offset, axes, size, camera, camera_axes, config['lens_fisheye'])
               for offset in offsets):
            return
    raise ValueError('planned held-paver outline is outside the camera view at carry or approach height; '
                     'use a calibrated fixed depth view of both heights with --wide-calibration')


def align_held_paver(robot, planner, reference, handeye, wide, directory, name, target, seat, record, save,
                    *, after_contact=False, verify_only=False):
    stone = reference.stone
    height = stone['height_mm']
    bed = planner.frame
    seat_top, axes, size = held_slot_geometry(planner, reference)
    original, carry_z = target['place'], target['carry_z']
    observation_z = seat.z + target['guarded_descent_mm'] if verify_only else carry_z
    corner_tolerance = min(.75, max(.35, planner.joint / 2))

    def inspect(current_seat, suffix):
        dz = observation_z - current_seat.z
        hover = current_seat.moved(dz=dz)
        expected = seat_top + [0., 0., dz]
        face, tool, scan, entry = inspect_held_paver(robot, planner, handeye, wide, directory,
                                                     name + suffix, hover, expected, axes, size)
        fit = held_paver.alignment(face, expected, axes, size, height)
        record.setdefault('held_alignment', []).append({**entry, **fit, 'corner_tolerance_mm': corner_tolerance})
        save()
        if np.any(face.size_mm > size + 2 * corner_tolerance):
            raise ValueError('held paver is too large for the verified slot clearance')
        if after_contact:
            local = (plan2.raw_depth(scan) - bed.origin) @ bed.axes
            uv = (local[:, :2] - [stone['x_mm'], stone['y_mm']]) @ plan2.stone_axes(stone['angle_deg'])
            inside = np.all(np.abs(uv) <= size / 2 + planner.joint, axis=1)
            raised = local[:, 2] > reference.ground + 12
            below_held = local[:, 2] < (expected - bed.origin) @ bed.axes[:, 2] - height - 32
            if np.any(inside & raised & below_held):
                raise ValueError('fresh depth shows an obstruction in the target slot or its margin')
        return face, tool, fit

    def fits(fit):
        return fit['xy_corner_error_mm'] <= corner_tolerance and fit['height_error_mm'] <= 1.5

    face, tool, fit = inspect(seat, '')
    if fits(fit):
        if after_contact and not verify_only:
            raise ValueError('no meaningful held paver alignment correction was measured after contact')
        return seat
    if verify_only:
        raise ValueError('held paver moved out of alignment at the guarded approach')
    if fit['tilt_deg'] > MAX_ALIGNMENT_TILT_DEG:
        raise ValueError(f"held paver tilt {fit['tilt_deg']:.1f} deg exceeds the 8 degree correction limit")

    adjusted = held_paver.corrected_seat(face, tool, seat_top, axes)
    if math.hypot(adjusted.x - original.x, adjusted.y - original.y) > MAX_ALIGNMENT_SHIFT_MM:
        raise ValueError('realigned flange would move more than 30 mm from the original target')
    if abs(adjusted.z - original.z) > MAX_ALIGNMENT_HEIGHT_MM:
        raise ValueError('realigned flange would change seat height by more than 10 mm')
    if abs(float(np.dot(adjusted.q, original.q))) < math.cos(math.radians(MAX_ALIGNMENT_TURN_DEG / 2)):
        raise ValueError('realigned flange would turn more than 15 degrees from the original target')
    problems = run.check_plan([{**target, 'place': adjusted}], planner.box, run.Recipe())
    if problems:
        raise ValueError(', '.join(problems))

    print(f"Held paver tilt {fit['tilt_deg']:.2f} deg, maximum XY corner error {fit['xy_corner_error_mm']:.2f} mm.")
    if not ask('Confirm suction is steady and the corrected wrist pose and full path are clear. Align at carry height?'):
        raise run.Stopped('held paver alignment declined')
    require_recovery_pose(robot.pose(), tool, 'held paver alignment confirmation', position_mm=.5, rotation_deg=.25)
    reviewed_move(robot, adjusted.moved(dz=carry_z - adjusted.z), planner.box, 'held paver realignment',
                  confirm=False, speed=10)
    _, _, verified = inspect(adjusted, '_verified')
    if not fits(verified):
        raise ValueError('held paver is still misaligned after correction')
    record['place'] = asdict(adjusted)
    save()
    return adjusted


def retry_held_descent(robot, planner, reference, handeye, directory, target, error, event, report, save,
                       *, seat, wide=None, seating_declined=False):
    """Recover a confirmed obstruction without starting another pickup."""
    descent = target['guarded_descent_mm']
    retries = event['descent_retries'] = []
    for index in range(MAX_DESCENT_RETRIES):
        here = robot.pose()
        require_recovery_pose(here, seat.moved(dz=here.z - seat.z), 'blocked descent')
        tolerance = run.SET_DOWN_POSITION_TOL_MM
        low = seat.z - tolerance if seating_declined else seat.z + tolerance
        if not low < here.z < seat.z + descent - tolerance:
            raise ValueError('tool is outside the expected blocked descent path')
        retry = {'attempt': index + 1, 'error': error, 'blocked_pose': asdict(here)}
        retries.append(retry)
        report['result'] = 'descent blocked; suction on'
        save()
        print(f'Descent blocked: {error}. Suction remains on.')
        if not ask('Confirm the brick caught on a neighbour, is still held, and a straight lift is clear. '
                   'If the controller stopped, restore it at the pendant before confirming. Lift vertically?'):
            raise run.Stopped('blocked descent recovery declined')
        state = robot.state()
        if not state.ready_to_move or state.op_mode.upper() != 'AUTO':
            raise RobotError('controller must be ready in Auto for blocked descent recovery')
        require_recovery_pose(robot.pose(), here, 'blocked descent confirmation')
        lift = here.moved(dz=target['carry_z'] - here.z)
        reviewed_move(robot, lift, planner.box, 'vertical lift with held brick', confirm=False, speed=10)
        name = f"held_alignment_{event['attempt']}_{index + 1}"
        seat = align_held_paver(robot, planner, reference, handeye, wide, directory, name, target, seat,
                                retry, save, after_contact=True)
        descent_confirmed = release_confirmed = False
        seating_declined = False

        def confirm_lower():
            nonlocal descent_confirmed
            align_held_paver(robot, planner, reference, handeye, wide, directory, name + '_at_approach',
                             target, seat, retry, save, verify_only=True)
            descent_confirmed = ask('Brick level and aligned over a clear slot? Retry slow lower?')
            if not descent_confirmed:
                raise run.Stopped('retry descent declined')

        def confirm_release():
            nonlocal release_confirmed, seating_declined
            release_confirmed = ask('Brick seated flat and clear of neighbours? Release suction?')
            seating_declined = not release_confirmed
            if not release_confirmed:
                raise run.Stopped('retry release declined')

        try:
            run.set_down(robot, seat.x, seat.y, seat.z - run.FIRST_TOUCH_ABOVE_PRESSED, seat.q, seat.conf,
                         slow_descent_mm=descent, before_descent=confirm_lower, before_release=confirm_release)
        except (RobotError, run.Stopped) as exc:
            if not (seating_declined or (isinstance(exc, RobotError) and descent_confirmed and not release_confirmed)):
                raise
            error = str(exc)
            retry['descent_error'] = error
            save()
            continue
        retry['released'] = True
        event['suction_left_on'] = False
        save()
        recipe = run.Recipe()
        reviewed_move(robot, seat.moved(dz=recipe.retreat), planner.box, 'vertical lift after release',
                      confirm=False, speed=recipe.lift_speed)
        return
    raise RobotError('blocked descent retry limit reached')


def execute_placement(robot, planner, reference, view_pose, handeye, tolerances, directory, report, save,
                      *, wide=None):
    target = planner.target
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
        seat = target['place']

        def inspect_placement(planned_seat, *, verify_only=False):
            nonlocal seat
            phase = 'at_approach' if verify_only else 'before_descent'
            try:
                seat = align_held_paver(robot, planner, reference, handeye, wide, directory,
                                       f'held_alignment_{attempt + 1}_{phase}', target, planned_seat, event, save,
                                       verify_only=verify_only)
            except (ValueError, RuntimeError, OSError, EOFError, cv2.error) as exc:
                event['held_alignment_error'] = str(exc)
                raise run.Stopped(str(exc)) from exc
            return seat

        log = run.run(robot, [target], held_check=run.held_ask, raise_after=False,
                      confirm=lambda message: ask(f"{prompt}. {message.removesuffix(' [y/N] ')}"),
                      log_path=directory / event['motion_log'], prepare_placement=inspect_placement,
                      verify_descent=lambda pose: inspect_placement(pose, verify_only=True))
        event['motion_result'] = report['motion_result'] = log['result']
        record = next(iter(log.get('stones', [])), {})
        blocked = log['result'] == 'robot error' and 'seating' not in record
        seating_declined = log['result'] == 'stopped by operator' and record.get('seating') is False
        if log.get('suction_left_on') and record.get('descent') and (blocked or seating_declined):
            event['suction_left_on'] = True
            try:
                retry_held_descent(robot, planner, reference, handeye, directory, target,
                                   log['error'], event, report, save, seat=seat, wide=wide,
                                   seating_declined=seating_declined)
            except (ValueError, RuntimeError, OSError, EOFError, cv2.error) as exc:
                report.update(result='descent recovery stopped', error=str(exc))
                save()
                print(f'Descent recovery stopped: {exc}')
                return 2
            event['motion_result'] = report['motion_result'] = 'done'
        elif log['result'] != 'done':
            if 'held_alignment_error' in event:
                report.update(result='held alignment stopped', error=event['held_alignment_error'])
                event['suction_left_on'] = bool(log.get('suction_left_on'))
            else:
                report['result'] = 'motion incomplete'
            save()
            return 130 if log['result'] == 'interrupted' else 2

        report['result'] = 'placed; awaiting depth inspection'
        save()
        reviewed_move(robot, view_pose, planner.box, 'return to depth inspection view')
        name = f"{len(report['views']):02d}_inspect" + (f'_retry_{attempt}' if attempt else '')
        scan = stable_capture(robot, planner.settings, handeye, name, directory)
        result = reference.measure(scan, *tolerances)
        result['scan'] = f'{name}.npz'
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
        for stone, ground, color in planner.overlay_slots():
            center = planner.frame.to_base([stone['x_mm'], stone['y_mm'], ground])
            mark(center, str(stone['laying_order']), color)
    for c in planner.candidates:
        mark([c['x'], c['y'], c['search_z']], 'pile', (255, 200, 0))
    path = directory / f'{index:02d}_overlay.jpg'
    if not cv2.imwrite(str(path), image):
        raise OSError(f'could not write {path}')
    return path.name


def discover(planner, views, acquire, directory, limit, report, save, stationary_retry=False, survey=None,
             find_pickup=None):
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
            reserve = 0 if survey.goal == 'map' or find_pickup else 2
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
    if find_pickup and survey is None and planner.frame is not None and planner.slots:
        pose, stone = find_pickup()
        if pose is not None:
            if not planner.outside_bed((stone.x, stone.y)):
                raise ValueError('camera pickup overlaps the bed')
            planner.pickup, planner.camera_pick_pose = stone, pose
            planner.target = planner.build_target()
        else:
            report.update(result='insufficient evidence', missing=['no pickable stone from the pile'])
            save()
            return
    report['missing'] = planner.missing()
    if planner.target:
        t = planner.target
        report['target'] = {**t, 'pick': asdict(t['pick']), 'place': asdict(t['place'])}
        report['result'] = 'target preview'
    else:
        report['result'] = 'insufficient evidence'
    save()


def command(argv=None, planning_only=False, *, program='run3', description=__doc__, planner_type=plan2.Planner,
            slot_policies=('easy', 'open'), placement_runner=None, try_next_slot=False, slot_orders=(),
            wrist_only=False, check_held_view=True, defaults=None, field_pickup=False):
    defaults = defaults or {}
    parser = argparse.ArgumentParser(prog=program, description=description)
    parser.add_argument('--view', type=view_spec, action='append',
                        help='repeat ROLE=scan.npz for replay; live sources: current, wide, a taught look pose, or close=candidate')
    parser.add_argument('--marker-xy', type=float, nargs=2, required='marker_xy' not in defaults, metavar=('X', 'Y'),
                        help='plan X Y in mm of the bottom-left of the A3 checkerboard or four-tag pattern')
    parser.add_argument('--pile-model', choices=('paired', 'geometry', 'depth-first'),
                        help='depth-first (default for live runs: highest flat pile area from depth, camera over it, then '
                             'the model picks the stone; paving.pile_depth_first), paired two-view learned wrist model, or '
                             'legacy geometry (default for replays)')
    parser.add_argument('--slot-policy', choices=slot_policies,
                        help='easy requires two adjacent observed free sides and prefers three')
    if slot_orders:
        parser.add_argument('--slot', type=int, choices=slot_orders, help='limit discovery to one candidate slot')
    parser.add_argument('--bed-view', default='current',
                        help='initial marker view for automatic survey: current or a taught wrist pose')
    parser.add_argument('--pile-view', default='stack_view_high',
                        help='rough taught pile overview for automatic live discovery at this parking')
    parser.add_argument('--joint-mm', type=float, required='joint_mm' not in defaults,
                        help='required free margin around the stone')
    parser.add_argument('--plan', type=Path, default=REPO / 'plan' / 'paving_plan.json')
    parser.add_argument('--positions', type=Path, default=POSITIONS)
    parser.add_argument('--handeye', type=Path, help='wrist calibration JSON; use the newly solved file for this session')
    parser.add_argument('--wide-calibration', type=Path,
                        help='fixed overview/held-paver camera: T_base_cam (R, t_m), lens_fisheye, '
                             'rgb_lens_info, camera_ip, port_2d, port_3d')
    parser.add_argument('--bed-survey-goal', choices=('session', 'slot', 'map'), default='session',
                        help='automatic discovery: survey and reuse the bed, focus on one slot, or map only')
    parser.add_argument('--bed-coverage', type=float, default=.90,
                        help='fraction of 10 mm cells to measure for the map goal (default .90)')
    view_limit = 'bed survey exposure limit' if field_pickup else 'total exposure limit'
    parser.add_argument('--max-views', type=int, help=f'{view_limit} (session: 22, map: 20, other: 8)')
    parser.add_argument('--output', type=Path, default=RUNS / ('plan2' if program == 'run3' else program),
                        help='parent for a new unique run directory')
    if not planning_only:
        parser.add_argument('--live', action='store_true', help='capture live views; generated bed survey moves run automatically')
        execute_help = ('supervised live placement with depth-verified 3D alignment of the held paver'
                        if check_held_view else 'supervised live pickup and slide placement')
        parser.add_argument('--execute', action='store_true', help=execute_help)
        if field_pickup:
            parser.add_argument('--preview', dest='execute', action='store_false',
                                help='find the bed and pickup targets without gripping or placing a paver')
        parser.add_argument('--inspection-view', default='auto',
                            help='auto aims a close wrist view over the slot; or select a taught pose or current')
        parser.add_argument('--inspection-height-mm', type=float, default=INSPECTION_HEIGHT_MM,
                            help='distance from camera to brick top for auto inspection (default: 400 mm)')
    parser.add_argument('--inspection-scan', type=Path, help='post-placement recorded depth scan for replay')
    parser.add_argument('--before-inspection-scan', type=Path, help='matching empty-slot depth scan for replay')
    parser.add_argument('--position-tolerance-mm', type=float, default=2.0, help='planar center error limit')
    parser.add_argument('--yaw-tolerance-deg', type=float, default=1.0, help='planar angle error limit')
    parser.add_argument('--height-tolerance-mm', type=float, default=5.0, help='top height error limit across the brick')
    parser.set_defaults(**defaults)
    a = parser.parse_args(argv)
    if wrist_only and (getattr(a, 'wide_calibration', None) or any(source == 'wide' for _, source in a.view or [])):
        parser.error('this placement mode uses the wrist camera')
    live, execute = getattr(a, 'live', False), getattr(a, 'execute', False)
    field_pickup = live and field_pickup
    automatic = not a.view
    if a.max_views is None:
        a.max_views = {'session': 22, 'map': 20, 'slot': 8}[a.bed_survey_goal] if automatic else 8
    if automatic:
        if not live:
            parser.error('replay requires --view ROLE=SCAN')
        a.view = [('bed', a.bed_view)]
        if a.bed_survey_goal != 'map' and not field_pickup:
            if a.max_views < 4:
                parser.error('reserve at least two bed and two pile views for automatic placement discovery')
            a.view += [('pile', a.pile_view)] + [('close', 'candidate')] * (a.max_views - 2)
    if a.bed_survey_goal == 'map' and (not automatic or execute):
        parser.error('map survey requires automatic live preview')
    if not 0 < a.bed_coverage <= 1:
        parser.error('bed coverage must be greater than zero and at most one')
    method = a.pile_model or ('depth-first' if live else 'geometry')
    if field_pickup and method != 'depth-first':
        parser.error('this live run uses the field depth-first pickup')
    if field_pickup and any(role in ('pile', 'close') for role, _ in a.view):
        parser.error('use --pile-view to set the field pickup overview pose')
    policy = a.slot_policy or ('easy' if automatic or 'open' not in slot_policies else 'open')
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
        settings = stack.site()
        poses = json.loads(a.positions.read_text())
        handeye_path = a.handeye
        if handeye_path is None:
            if field_pickup:
                handeye_path = stack.live_handeye_path()
            else:
                handeye_path = stack.HANDEYE_CANDIDATES[0] if live else stack.first_file(stack.HANDEYE_CANDIDATES)
            if live and not handeye_path.is_file():
                raise ValueError('supply this session\'s new wrist calibration with --handeye FILE')
        calibration = handeye_path.read_bytes()
        he = json.loads(calibration)
        report['handeye'] = {'file': str(handeye_path), 'sha256': hashlib.sha256(calibration).hexdigest()}
        if field_pickup:
            capture_run = he.get('run')
            report['handeye']['run'] = capture_run
            print(f"Wrist calibration {handeye_path} (capture {capture_run or 'unrecorded'})")
            across, along = settings['out_mm'], settings['along_mm']
            report['gripper_offset_mm'] = {'across': across, 'along': along}
            print(f'Gripper offset {across:g} mm across, {along:+g} mm along')
        if settings['ref_pose'] not in poses:
            raise ValueError(f"missing reference tool orientation {settings['ref_pose']} in {a.positions}")
        detector = None
        if method in ('paired', 'depth-first') and any(role in ('pile', 'close', 'overview') for role, _ in a.view):
            # Fail before moving the arm if the analysis runtime is unavailable.
            from .pile_runtime import open_detector
            if method == 'depth-first':
                from .depth_first3 import DepthFirstDetector
                detector = DepthFirstDetector()
            else:
                detector = open_detector(directory)
        find_pickup = None
        if field_pickup and a.bed_survey_goal != 'map':
            from . import pick3
            pickup_detector = pick3.detector()
            report['pickup_pipeline'] = 'pick3'

            def find_pickup():
                return pick3.camera_pick(robot, poses, directory, s=settings, det=pickup_detector,
                                         scan_pose=a.pile_view, box=box,
                                         grab=lambda name: stable_capture(robot, settings, he, name, directory))

        if automatic:
            if a.bed_view != 'current' and a.bed_view not in poses:
                raise ValueError(f'initial marker pose {a.bed_view!r} missing for this parking')
        if (find_pickup or (automatic and a.bed_survey_goal != 'map')) and a.pile_view not in poses:
            raise ValueError(f'rough pile observation pose {a.pile_view!r} missing for this parking')
        box = run.LAST_REAL_BOX
        if live:
            robot = connect(sim=False)
            box = run.workspace_box(robot)
            if not box:
                raise ValueError('live workspace unavailable')
            if field_pickup and not ask(f'Marker at plan XY ({a.marker_xy[0]:g}, {a.marker_xy[1]:g}) mm, '
                                        f'joint margin {a.joint_mm:g} mm, gripper empty and observation paths clear? Start observations?'):
                raise run.Stopped('observation declined')
        planner_options = {'orders': (a.slot,) if a.slot else slot_orders} if slot_orders else {}
        planner = planner_type(plan.load_plan(a.plan), a.marker_xy, run.load_pose(poses, settings['ref_pose']),
                               settings, a.joint_mm, box, detector=detector, stationary_bed=automatic, slot_policy=policy,
                               **planner_options)
        observations = []

        def acquire(view, index):
            if live:
                scan = acquire_live(view, planner, (robot, poses, he, a.wide_calibration), directory, index)
                if execute and view[0] in ('overview', 'bed') and view[1] != 'wide':
                    observations.append((view, scan, Pose(*scan.tool, scan.q, robot.pose().conf)))
                return scan
            return load_recording(Path(view[1]), handeye_path,
                                  wrist_only=wrist_only or method in ('paired', 'depth-first') or view[0] == 'close')
        session_identity = [str(handeye_path.resolve()), report['handeye']['sha256'],
                            planner.layout.get('stones', []), a.marker_xy, a.joint_mm]
        if program != 'run3':
            session_identity.insert(0, program)
        key = hashlib.sha256(json.dumps(session_identity, sort_keys=True).encode()).hexdigest()
        report.update(started_at=time.time(), bed_session_key=key)
        survey = BedSurvey(he, a.bed_survey_goal, a.bed_coverage, session_key=key) if automatic else None
        discover(planner, a.view, acquire, directory, a.max_views, report, save, stationary_retry=live, survey=survey,
                 find_pickup=find_pickup)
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
            if source == 'auto':
                selected = capture_inspection_reference(robot, planner, he, directory, report, save,
                                                        a.inspection_height_mm, try_next_slot)
            else:
                selected = choose_inspection_reference(planner, observations, source) if source != 'current' else None
                if selected is None:
                    before = acquire_live(('before_place', source), planner, (robot, poses, he, None), directory, index)
                    selected = planner.placement_reference(before), Pose(*before.tool, before.q, robot.pose().conf)
            reference, view_pose = selected
            if check_held_view:
                require_held_camera_view(planner, reference, he, a.wide_calibration)
            report['inspection_reference'] = {'scan': f'{reference.scan.name}.npz', 'tool_pose': asdict(view_pose),
                                              'bedding_height_mm': reference.ground,
                                              'camera_standoff_mm': reference.standoff_mm()}
            save()
            return (placement_runner or execute_placement)(robot, planner, reference, view_pose, he, tolerances,
                                                            directory, report, save, wide=a.wide_calibration)
        if a.inspection_scan:
            after = load_recording(a.inspection_scan, handeye_path, wrist_only=True)
            if a.before_inspection_scan:
                before = load_recording(a.before_inspection_scan, handeye_path, wrist_only=True)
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
