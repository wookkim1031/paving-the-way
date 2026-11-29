"""Pick with Run 3 and slide into a taught demo seat."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import pick3, plan2, run, run3, stack
from .config import POSITIONS, RUNS, WRIST_PORT_2D, WRIST_PORT_3D
from .robot import Pose, RobotError, connect, fake

# Open sides for each taught seat in the recorded parking orientation.
SLOTS = {158: (1, 0), 157: (-1, -1), 147: (1, -1)}
DEMO_ORDER = (158, 157)
STAGE_MM = 25.
ABOVE_BEDDING_MM = 40.
LOW_SPEED = 12.   # 5 until 29 Nov 10:20 (Johan: faster for the demo)
REPLAY_BOX = {'x': (-1500., 1050.), 'y': (-800., 800.), 'z': (-320., 900.)}


def stage_offset(seat, signs):
    """Snap the selected open sides to the axes of the taught stone."""
    rotation = stack.quat_to_R(seat.q)
    if not np.isfinite(rotation).all() or rotation[2, 1] < math.cos(math.radians(8)):
        raise ValueError('taught demo seat must be level with the cups in their placement orientation')
    long_axis = rotation[:2, 0] / np.linalg.norm(rotation[:2, 0])
    cross_axis = np.array([-long_axis[1], long_axis[0]])
    x_axis = long_axis if abs(long_axis[0]) >= abs(cross_axis[0]) else cross_axis
    x_axis = x_axis * np.sign(x_axis[0])
    y_axis = np.array([-x_axis[1], x_axis[0]])
    return tuple(float(v) for v in STAGE_MM * (signs[0] * x_axis + signs[1] * y_axis))


def waypoints(seat, slide, carry_z):
    dx, dy, lift = slide
    above = seat.moved(dz=lift)
    stage = above.moved(dx, dy)
    if carry_z < stage.z + stack.H + 10.:
        raise ValueError('carry height must clear the whole paver before lateral staging')
    return (stage.moved(dz=carry_z - stage.z), stage.moved(dz=30.), stage, above, seat)


def demo_plan(store, orders):
    targets = []
    for order in orders:
        seat = run.load_pose(store, f'plan_{order}')
        slide = (*stage_offset(seat, SLOTS[order]), ABOVE_BEDDING_MM)
        targets.append({'stone': order, 'place': seat, 'slide': slide, 'carry_z': seat.z + 150.})
    return targets


def wrist_evidence(scan, target, settings):
    """Summarize wrist coverage over the stage and seat for operator review."""
    seat = target['place']
    rotation = stack.quat_to_R(seat.q)
    center = np.array([seat.x, seat.y, seat.z]) + rotation @ [settings['along_mm'], 0., settings['out_mm']]
    long_axis = rotation[:2, 0] / np.linalg.norm(rotation[:2, 0])
    axes = np.column_stack((long_axis, [-long_axis[1], long_axis[0]]))
    half = np.array([stack.L, stack.W]) / 2
    shift = np.array(target['slide'][:2]) @ axes
    low, high = np.minimum(0., shift) - half, np.maximum(0., shift) + half
    points = plan2.raw_depth(scan)
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] < seat.z)]
    uv = (points[:, :2] - center[:2]) @ axes
    inside = ((uv >= low) & (uv < high)).all(axis=1)
    bins = ((uv[inside] - low) / (high - low) * [6, 3]).astype(int)
    keys = bins[:, 0] * 3 + bins[:, 1]
    heights = points[inside, 2]
    medians = [float(np.median(heights[keys == i])) for i in range(18) if np.count_nonzero(keys == i) >= 6]
    return {'file': scan.name, 'samples_in_region': len(heights), 'supported_regions': len(medians),
            'total_regions': 18, 'status': 'for visual review' if len(medians) >= 12 else 'inconclusive',
            'median_surface_z_mm': float(np.median(medians)) if medians else None}


def place_paver(robot, seat, slide, box, confirm, capture=None, record=lambda *_: None):
    """Retry a confirmed, in-path short motion while the same paver remains held."""
    carry_z = robot.pose().z
    high, approach, stage, above, seat = waypoints(seat, slide, carry_z)
    aligned = seat.moved(dz=carry_z - seat.z)
    if any(not box[k][0] <= getattr(pose, k) <= box[k][1]
           for pose in (aligned, high, approach, stage, above, seat) for k in 'xyz'):
        raise RobotError('placement path is outside the workspace')
    run3.require_recovery_pose(robot.pose(), aligned, 'above taught demo seat', position_mm=.75)

    def move(goal, speed, label):
        run3.reviewed_move(robot, goal, box, label, confirm=False, speed=speed)
        run3.require_recovery_pose(robot.pose(), goal, label, position_mm=.75, rotation_deg=.5)
        record('reached', step=label, pose=asdict(robot.pose()))

    def check(prompt, pose):
        if not confirm(prompt):
            raise run.Stopped(prompt)
        run3.require_recovery_pose(robot.pose(), pose, 'pose during operator review', position_mm=.75, rotation_deg=.5)

    def review_stop(error, start, goal, label, attempt, *, guarded):
        details = {'attempt': attempt + 1, 'step': label, 'start': asdict(start),
                   'target': asdict(goal), 'error': str(error)}
        stopped_at = ''
        try:
            here = robot.pose()
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            reason = f'stopped pose unavailable ({exc})'
        else:
            details['pose'] = asdict(here)
            stopped_at = f' Stopped at ({here.x:.2f}, {here.y:.2f}, {here.z:.2f}) mm.'
            if guarded:
                a = np.array([start.x, start.y, start.z])
                axis = np.array([goal.x, goal.y, goal.z]) - a
                xyz = np.array([here.x, here.y, here.z])
                length = np.linalg.norm(axis)
                progress = (xyz - a) @ axis / length if length else 0.
                if .75 < progress < length - .75:
                    expected = a + progress * axis / length
                    try:
                        run3.require_recovery_pose(here, Pose(*expected, start.q, start.conf),
                                                   'blocked motion path', position_mm=.75, rotation_deg=.5)
                    except RobotError:
                        deviation = np.linalg.norm(xyz - expected)
                        reason = (f'{deviation:.2f} mm off path (limit 0.75 mm)' if deviation > .75
                                  else 'tool orientation outside 0.5° path tolerance')
                    else:
                        record('blocked', **details)
                        print(f'Placement blocked during {label}. Suction remains on. {error}')
                        return here
                else:
                    reason = f'stopped pose outside the recovery segment ({progress:.2f} of {length:.2f} mm along path)'
            else:
                reason = 'initial lowering is outside the guarded recovery moves'
        record('recovery withheld', reason=reason, **details)
        raise RobotError(f'{label}: {error}. Recovery withheld: {reason}.{stopped_at}') from error

    for attempt in range(run3.MAX_DESCENT_RETRIES + 1):
        move(high, 60., 'stage sideways while high')
        if capture:
            record('wrist', **capture('before' if attempt == 0 else f'retry_{attempt}'))
        check('Clear space on the open side? Lower to the slide height?', high)
        try:
            move(approach, 80., 'lower above open entry')
        except RobotError as exc:
            review_stop(exc, high, approach, 'lower above open entry', attempt, guarded=False)
        legs = ((approach, stage, None, 'lower to 40 mm above bedding'),
                (stage, above, 'Confirm clear horizontal path. Slide?', 'slide horizontally above the taught seat'),
                (above, seat, 'Confirm clear joints. Lower vertically the final 40 mm?', 'lower vertically to the taught seat'))
        for start, goal, prompt, label in legs:
            if prompt:
                check(prompt, start)
            try:
                move(goal, LOW_SPEED, label)
            except RobotError as exc:
                here = review_stop(exc, start, goal, label, attempt, guarded=True)
                if attempt == run3.MAX_DESCENT_RETRIES:
                    raise RobotError('Run 5 placement retry limit reached') from exc
                check('Confirm contact, paver still held and vertical withdrawal clear. Restore Auto and RAPID if stopped. Lift?', here)
                if robot.state().op_mode.upper() != 'AUTO':
                    raise RobotError('controller must be in Auto for recovery')
                apex = here.moved(dz=carry_z - here.z)
                move(apex, 10., 'vertical withdrawal with held paver')
                check('Confirm the obstruction is cleared, the paver remains centred and the taught seat is valid. Retry placement?', apex)
                break
        else:
            check('Confirm the paver is supported by the bedding. Release suction?', seat)
            robot.vacuum(False)
            return


def execute_held(robot, target, box, confirm, capture=None, save=lambda _: None, sleep=time.sleep):
    """Transfer a held paver, slide at constant Z, then lower and release at the taught seat."""
    seat = target['place']
    report = {'order': target['stone'], 'result': 'awaiting handoff', 'suction_left_on': True,
              'seat': asdict(seat), 'reached': [], 'wrist': []}

    def step(label, action):
        action()
        report['reached'].append({'step': label, 'pose': asdict(robot.pose())})
        save(report)

    def move(target, speed, label):
        def checked_move():
            robot.move(target, speed=speed, linear=True)
            run3.require_recovery_pose(robot.pose(), target, label, position_mm=.75, rotation_deg=.5)
        print(f'{label} to ({target.x:.1f}, {target.y:.1f}, {target.z:.1f}) at {speed:g} mm/s')
        step(label, checked_move)

    def check(question):
        if not confirm(question):
            raise run.Stopped(question)

    try:
        here = robot.pose()
        carry_z = max(here.z, target['carry_z'])
        high, approach, stage, above, seat = waypoints(seat, target['slide'], carry_z)
        aligned_high = seat.moved(dz=carry_z - seat.z)
        poses = (here, aligned_high, high, approach, stage, above, seat)
        if any(not box[k][0] <= getattr(pose, k) <= box[k][1] for pose in poses for k in 'xyz'):
            raise RobotError('held starting pose or placement path is outside the workspace')
        check(f"Confirm the paver is already held flat and centred, plan_{target['stone']} is empty, and the carry is clear. Start placement?")
        report['result'] = 'placing'
        save(report)
        if here.z < carry_z:
            move(here.moved(dz=carry_z - here.z), 20., 'lift the held paver before carry')
        if robot.pose() != aligned_high:
            run.go_above(robot, seat, carry_z, run.Recipe(), True, step)
        run3.require_recovery_pose(robot.pose(), aligned_high, 'above taught demo seat', position_mm=.75)
        def record(event, **entry):
            if event == 'wrist':
                report['wrist'].append(entry)
            else:
                report['reached'].append({'event': event, **entry})
            save(report)

        place_paver(robot, seat, target['slide'], box, confirm, capture, record)
        report['suction_left_on'] = False
        report['result'] = 'released'
        save(report)
        sleep(1.)
        move(aligned_high, 20., 'lift vertically after release')
        if capture is not None:
            move(high, 20., 'return to wrist observation pose')
            report['wrist'].append(capture('after'))
        report['result'] = 'done'
    except KeyboardInterrupt:
        report['result'] = 'interrupted'
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        report.update(result='stopped', error=str(exc))
    save(report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run5', description=__doc__)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument('--slot', type=int, choices=SLOTS, help='taught seat (default: 158)')
    targets.add_argument('--two', action='store_true', help='run the demo at 158 then 157')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='run the full pick-and-place cycle on the real robot')
    mode.add_argument('--simulate', action='store_true', help='rehearse a cycle on a simulated robot')
    parser.add_argument('--wrist-recording', type=Path, action='append', help='saved wrist RGB-D view for simulation review, repeat to add views')
    parser.add_argument('--held-only', action='store_true', help='start with a held paver for placement isolation')
    parser.add_argument('--live', action='store_true', help='use live wrist capture with --execute')
    parser.add_argument('--pile-view', default='pile_view')
    parser.add_argument('--positions', type=Path, default=POSITIONS)
    parser.add_argument('--handeye', type=Path, default=stack.HANDEYE_CANDIDATES[0])
    parser.add_argument('--output', type=Path, default=RUNS / 'run5' / 'demo')
    a = parser.parse_args(argv)
    if a.held_only and a.execute and a.two:
        parser.error('select one live seat per handoff of a held paver')
    if a.live and not a.execute:
        parser.error('--live requires --execute')
    if a.wrist_recording and not a.simulate:
        parser.error('--wrist-recording requires --simulate')
    orders = DEMO_ORDER if a.two else (a.slot or 158,)
    robot = None
    try:
        store = json.loads(a.positions.read_text())
        targets = demo_plan(store, orders)
        for target in targets:
            print(f"plan_{target['stone']}: taught seat {target['place']} | stage delta {target['slide']}")
        if not (a.execute or a.simulate):
            return 0
        a.output.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='live-' if a.execute else 'sim-', dir=a.output))
        print(f'Run directory: {directory}')
        settings = {**stack.site(), 'port_2d': WRIST_PORT_2D, 'port_3d': WRIST_PORT_3D}
        if a.execute:
            calibration = json.loads(a.handeye.read_text())
            robot = connect(sim=False)
            box = run.workspace_box(robot)
            if not box or not robot.state().ready_to_move:
                raise RobotError('live workspace or motion state unavailable')
        else:
            box = REPLAY_BOX
        detector = pick3.detector() if a.execute and not a.held_only else None
        recordings = [run3.load_recording(path, a.handeye, wrist_only=True) for path in a.wrist_recording or []]

        def confirm(question):
            if not a.execute:
                return True
            try:
                return run3.ask(question.removesuffix(' [y/N] '))
            except EOFError:
                return False

        for target in targets:
            folder = directory / f"plan_{target['stone']}"
            folder.mkdir()
            if a.simulate:
                seat = target['place']
                start = seat.moved(dx=20., dz=target['carry_z'] - seat.z + 20.)
                robot = fake.FakeRobot(start=start, time_scale=0., verbose=False, limits=box)
                if a.held_only:
                    robot.vacuum(True)
                    robot.log.clear()
                evidence = [wrist_evidence(scan, target, settings) for scan in recordings]
                (folder / 'archived-wrist.json').write_text(json.dumps(evidence, indent=2))

            def capture(name):
                try:
                    scan = run3.stable_capture(robot, settings, calibration, name, folder)
                    evidence = wrist_evidence(scan, target, settings)
                    print(f"Wrist {name}: {evidence['status']}. Photo {folder / (name + '.png')}")
                    return evidence
                except (ValueError, OSError, RuntimeError, ImportError, cv2.error) as exc:
                    print(f'Wrist {name} capture: {exc}')
                    return {'file': name, 'status': 'inconclusive', 'error': str(exc)}

            def save(report):
                pending = folder / 'motion.tmp'
                pending.write_text(json.dumps(report, indent=2))
                pending.replace(folder / 'motion.json')

            sleep = time.sleep if a.execute else lambda _: None
            if a.held_only:
                report = execute_held(robot, target, box, confirm, capture if a.execute else None, save, sleep)
            else:
                pick = run.load_pose(store, settings['ref_pose'])
                cycle = {**target, 'pick': pick, 'column': 0, 'layer': 0,
                         'carry_z': max(target['carry_z'], pick.z + run.FIRST_TOUCH_ABOVE_PRESSED + 150.)}
                errors = run.check_plan([cycle], box, run.Recipe())
                if errors or any(not box[k][0] <= getattr(p, k) <= box[k][1]
                                 for p in waypoints(target['place'], target['slide'], cycle['carry_z']) for k in 'xyz'):
                    raise ValueError(', '.join(errors) or 'placement path is outside workspace')
                events = []

                def record(event, **entry):
                    events.append({'event': event, **entry})
                    (folder / 'placement.json').write_text(json.dumps(events, indent=2))

                def camera_pick(rb, _):
                    return pick3.camera_pick(rb, store, folder, s=settings, det=detector, scan_pose=a.pile_view,
                                             box=box, grab=lambda name: run3.stable_capture(
                                                 rb, settings, calibration, name, folder))[0]

                def set_down(rb, x, y, touch_z, q, conf, *, slide):
                    seat = Pose(x, y, touch_z + run.FIRST_TOUCH_ABOVE_PRESSED, q, conf)
                    place_paver(rb, seat, slide, box, confirm, capture if a.execute else None, record)
                    sleep(1.)

                def held(rb, info):
                    return confirm(f"Is stone {info['stone']} flat, centred and held by both cups?") if a.execute else run.held_auto(rb, info)

                report = run.run(robot, [cycle], held_check=held, confirm=confirm, log_path=folder / 'motion.json',
                                 sleep=sleep, pick_provider=camera_pick if a.execute else None, box=box, place_held=set_down)
                if report['result'] == 'done' and a.execute:
                    record('wrist after', **capture('after'))
            if a.simulate:
                (folder / 'commands.json').write_text(json.dumps(robot.log, default=vars, indent=2))
            print(f"plan_{target['stone']}: {report['result']}")
            if report['result'] != 'done':
                if report.get('error'):
                    print(report['error'])
                if report.get('suction_left_on'):
                    print('Inspect and support the held paver. Suction has not been released by the program.')
                return 130 if report['result'] == 'interrupted' else 2
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, cv2.error) as exc:
        print(f'Demo stopped: {exc}')
        return 2
    finally:
        if robot is not None:
            robot.close()
