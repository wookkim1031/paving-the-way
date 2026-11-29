"""Place one paver against the open laying front using a depth-checked slide."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import held_paver, plan, plan2, run, run3, stack
from .robot import Pose

ENTRY_MM = 25.0                  # per open axis, in the bed frame
ENTRY_LIFT_MM = 8.0              # underside above the bedding at the start of the slide
SLIDE_SPEED = 5.0                # mm/s
SIDE_NORMALS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def entry_direction(stone, cells):
    """Move away from each laid edge to find the staging point."""
    states = plan2.edge_states(stone, cells)
    free = [side == {'empty'} for side in states]
    anchors = [i for i, side in enumerate(states) if 'filled' in side]
    if (not anchors or not any(free[i] and free[(i + 1) % 4] for i in range(4))
            or not all(free[(i + 2) % 4] for i in anchors)):
        return None
    return -np.sum(np.array(SIDE_NORMALS)[anchors], axis=0), anchors


def rectangle(stone, margin=0.):
    half = np.array([stone['length_mm'], stone['width_mm']]) / 2 + margin
    xy = [stone['x_mm'], stone['y_mm']]
    return xy + (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half) @ plan2.stone_axes(stone['angle_deg']).T


def corridor(stone, shift, joint):
    footprint = rectangle(stone, joint)
    return cv2.convexHull(np.vstack((footprint, footprint + shift)).astype(np.float32)).reshape(-1, 2)


def contains(polygon, points):
    edges = np.roll(polygon, -1, axis=0) - polygon
    rel = points[:, None, :] - polygon
    return np.all(edges[:, 0] * rel[:, :, 1] >= edges[:, 1] * rel[:, :, 0], axis=1)


def require_clear_corridor(reference, shift, joint, anchors):
    """Confirm continuous ground coverage, no raised returns and a fresh laid edge."""
    stone, frame, ground = reference.stone, reference.frame, reference.ground
    hull = corridor(stone, shift, joint)
    dims = np.array([stone['length_mm'], stone['width_mm']])
    axes = plan2.stone_axes(stone['angle_deg'])
    center = np.array([stone['x_mm'], stone['y_mm']])
    points = plan2.raw_depth(reference.scan)
    local = (points[np.isfinite(points).all(axis=1)] - frame.origin) @ frame.axes
    crossing = local[contains(hull, local[:, :2])]
    if np.any(crossing[:, 2] > ground + 12.):
        raise ValueError('depth shows an obstruction in the swept entry footprint')

    bedding = crossing[np.abs(crossing[:, 2] - ground) <= 8., :2]
    # Rasterize the convex sweep and measure distance to real bedding samples.
    step = 2.
    origin = np.floor(hull.min(axis=0))
    shape = np.ceil((hull.max(axis=0) - origin) / step).astype(int) + 1
    sweep = np.zeros(tuple(shape[::-1]), np.uint8)
    pixels = np.rint((hull - origin) / step).astype(np.int32)
    cv2.fillConvexPoly(sweep, pixels, 1)
    gaps = np.ones_like(sweep)
    x, y = np.rint((bedding - origin) / step).astype(int).T
    gaps[y, x] = 0
    distance = cv2.distanceTransform(gaps, cv2.DIST_L2, 5)
    if distance[sweep != 0].max() * step > plan2.MAX_UNOBSERVED_RADIUS_MM:
        raise ValueError('depth coverage has holes in the swept entry footprint')

    raised = reference.bed_points[np.abs(reference.bed_points[:, 2] - ground - stone['height_mm']) <= 12, :2]
    half_xy = np.abs(axes) @ (dims / 2)
    for side in anchors:
        normal = np.array(SIDE_NORMALS[side])
        along = np.abs(normal[::-1])
        gap = (raised - center) @ normal - half_xy @ np.abs(normal)
        on_edge = np.abs((raised - center) @ along) < half_xy @ along - 8.
        if np.count_nonzero(on_edge & (gap >= joint) & (gap <= joint + 25.)) < 8:
            raise ValueError('fresh depth does not confirm the laid edge for the slide')


class Planner(plan2.Planner):
    def refresh_slots(self):
        super().refresh_slots()
        cells = plan2.observed_cells(self.layout, self.bed_evidence)
        eligible = [(stone, z, plan.grid_bounds(stone)) for stone, z in self.slots
                    if entry_direction(stone, cells) is not None]

        def lost_entries(item):
            _, _, (x0, y0, x1, y1) = item
            after = {**cells, **{(x, y): 'filled' for x in range(x0, x1) for y in range(y0, y1)}}
            return sum(plan.share_edge(item[2], bounds) and entry_direction(other, after) is None
                       for other, _, bounds in eligible)

        # Keep the existing preference for three free sides within each score.
        self.slots = [(stone, z) for stone, z, _ in sorted(eligible, key=lost_entries)]

    def overlay_slots(self):
        green = {stone['laying_order'] for stone, _ in self.slots}
        for order, (state, z) in self.bed_evidence.items():
            stone = self.layout['by_order'][order]
            if state == 'empty' and stone['ellipse_status'] == 'lay':
                yield stone, z, (0, 190, 0) if order in green else (0, 200, 255)

    def placement_path(self, target, stone):
        cells = plan2.observed_cells(self.layout, self.bed_evidence)
        direction, anchors = entry_direction(stone, cells)
        shift = direction * ENTRY_MM
        hull = corridor(stone, shift, self.joint)
        size = self.layout['parameters']['real_interior_size_mm']
        if np.any((hull < 0.) | (hull > size)):
            raise ValueError('entry footprint leaves the paving bed')
        for other in self.layout['stones']:
            if other['ellipse_status'] != 'lay' and cv2.intersectConvexConvex(
                    hull, rectangle(other).astype(np.float32))[0] > 0.:
                raise ValueError('entry footprint crosses a cut or excluded slot')

        offset = self.frame.axes @ [*shift, ENTRY_LIFT_MM]
        path = {**target, 'slide': offset.tolist(), 'entry_shift_bed_mm': shift.tolist(), 'laid_edges': anchors}
        waypoints(path['place'], path, self.box)
        return path

    def placement_reference(self, scan):
        reference = super().placement_reference(scan)
        target = self.initial_placement_target(reference)
        require_clear_corridor(reference, target['entry_shift_bed_mm'], self.joint, target['laid_edges'])
        self.require_housing_clearance(reference, target['place'], target)
        return reference

    def require_housing_clearance(self, reference, seat, target):
        _, stage, _ = waypoints(seat, target, self.box)
        rotation = stack.quat_to_R(seat.q)
        relative = rotation @ stack.quat_to_R(self.reference.q).T
        yaw = np.degrees(np.arctan2(relative[1, 0], relative[0, 0]))
        camera_offset = (rotation @ reference.scan.cam_in_tool)[:2]
        top, _, _ = run3.held_slot_geometry(self, reference)
        for fraction in np.linspace(0., 1., 6):
            pose = seat.moved(*[fraction * value for value in target['slide']])
            top_z = float(top[2] + fraction * (stage.z - seat.z))
            camera_xy = np.array([pose.x, pose.y]) + camera_offset
            if not self.camera_room(reference.scan, pose, yaw, top_z, camera_center_xy=camera_xy):
                raise ValueError('depth does not confirm wrist camera housing clearance along the slide')


def waypoints(seat, target, box):
    stage = seat.moved(*target['slide'])
    carry = stage.moved(dz=target['carry_z'] - stage.z)
    if (carry.z - max(stage.z, seat.z) < run.STONE[2] + 10.
            or any(not box[key][0] <= getattr(pose, key) <= box[key][1]
                   for pose in (carry, stage, seat) for key in ('x', 'y', 'z'))):
        raise ValueError('slide waypoints exceed clearance or workspace limits')
    return carry, stage, seat


def execute_placement(robot, planner, reference, view_pose, handeye, tolerances, directory, report, save, *, wide=None):
    target = planner.initial_placement_target(reference)
    event = {'attempt': 1, 'started_at': time.time(), 'motion_log': 'motion.json',
             'waypoints_reached': [], 'seat_pose': asdict(target['place'])}
    report.update(result='placing', placement_attempts=[event])
    save()

    def confirm(message):
        try:
            return run3.ask(message.removesuffix(' [y/N] '))
        except EOFError:
            return False

    def held_check(robot, info):
        try:
            return run.held_ask(robot, info)
        except EOFError as exc:
            raise run.Stopped('held check input closed') from exc

    def prepare(seat):
        try:
            corrected = run3.align_held_paver(robot, planner, reference, handeye, wide, directory,
                                               'held_alignment', target, seat, event, save)
            if corrected != seat:
                planner.require_housing_clearance(reference, corrected, target)
            return corrected
        except (ValueError, OSError, RuntimeError, EOFError, cv2.error) as exc:
            raise run.Stopped(str(exc)) from exc

    def slide_in(robot, x, y, touch_z, q, conf, *, slide, slow_descent_mm, before_descent, before_release):
        seat = Pose(x, y, touch_z + run.FIRST_TOUCH_ABOVE_PRESSED, q, conf)
        try:
            carry, stage, seat = waypoints(seat, target, planner.box)
        except ValueError as exc:
            raise run.Stopped(str(exc)) from exc

        def move(pose, label, speed):
            try:
                run3.reviewed_move(robot, pose, planner.box, label, confirm=False, speed=speed)
            except ValueError as exc:
                raise run.Stopped(str(exc)) from exc
            run3.require_recovery_pose(robot.pose(), pose, label, position_mm=.75, rotation_deg=.5)
            event['waypoints_reached'].append({'stage': label, 'pose': asdict(pose)})
            save()

        start = seat.moved(dz=target['carry_z'] - seat.z)
        if not confirm('Confirm the open-side carry path and tool sweep. Move sideways at carry height?'):
            raise run.Stopped('high lateral staging declined')
        run3.require_recovery_pose(robot.pose(), start, 'check carry height before slide', position_mm=.75)
        move(carry, 'move to open side at carry height', 20.)
        try:
            top, axes, size = run3.held_slot_geometry(planner, reference)
            expected = top + [carry.x - seat.x, carry.y - seat.y, carry.z - seat.z]
            face, _, _, entry = run3.inspect_held_paver(robot, planner, handeye, wide, directory,
                                                       'held_at_entry', carry, expected, axes, size)
            fit = held_paver.alignment(face, expected, axes, size, reference.stone['height_mm'])
            tolerance = min(.75, max(.35, planner.joint / 2))
            event['entry_alignment'] = {**entry, **fit, 'corner_tolerance_mm': tolerance}
            save()
            if (fit['xy_corner_error_mm'] > tolerance or fit['height_error_mm'] > 1.5
                    or np.any(face.size_mm > size + 2 * tolerance)):
                raise ValueError('held paver moved out of alignment at the slide entry')
        except (ValueError, OSError, RuntimeError, cv2.error) as exc:
            raise run.Stopped(str(exc)) from exc
        before_descent()
        run3.require_recovery_pose(robot.pose(), carry, 'check staging pose before lowering', position_mm=.75)
        move(stage, 'lower in open space', SLIDE_SPEED)
        if not confirm('Confirm the underside and low entry path are clear and suction is steady. Slide to the seat?'):
            raise run.Stopped('low slide declined')
        run3.require_recovery_pose(robot.pose(), stage, 'check entry pose before sliding', position_mm=.75)
        move(seat, 'slide toward laid pavers', SLIDE_SPEED)
        before_release()
        run3.require_recovery_pose(robot.pose(), seat, 'check seating before release', position_mm=.75, rotation_deg=.5)
        robot.vacuum(False)
        time.sleep(1.)

    log = run.run(robot, [target], held_check=held_check, raise_after=False, confirm=confirm,
                  log_path=directory / event['motion_log'], prepare_placement=prepare, place_held=slide_in)
    report['motion_result'] = log['result']
    event['suction_left_on'] = bool(log.get('suction_left_on'))
    if log['result'] != 'done':
        report.update(result='slide motion incomplete', error=log['error'])
        save()
        return 130 if log['result'] == 'interrupted' else 2

    report['result'] = 'placed; awaiting depth inspection'
    save()
    run3.reviewed_move(robot, view_pose, planner.box, 'return to depth inspection view')
    name = f"{len(report['views']):02d}_inspect"
    scan = run3.stable_capture(robot, planner.settings, handeye, name, directory)
    result = {**reference.measure(scan, *tolerances), 'scan': f'{name}.npz'}
    report.update(inspection=result, result='depth inspection; ' + result['status'])
    save()
    print(json.dumps(result, indent=1))
    return 0 if result['status'] == 'verified' else 2


CAMERA_SLOTS = (147, 157)


@dataclass
class CameraPlanner(Planner):
    orders: tuple = CAMERA_SLOTS

    def refresh_slots(self):
        super().refresh_slots()
        eligible = {stone['laying_order']: (stone, z) for stone, z in self.slots}
        self.slots = [eligible[order] for order in self.orders if order in eligible]

    def placement_path(self, target, stone):
        from .run5_demo import ABOVE_BEDDING_MM
        path = super().placement_path(target, stone)
        path['slide'][2] = ABOVE_BEDDING_MM
        waypoints(path['place'], path, self.box)
        return path


def execute_camera_placement(robot, planner, reference, view_pose, handeye, tolerances, directory, report, save,
                             *, wide=None):
    from .run5_demo import place_paver

    target = planner.initial_placement_target(reference)
    events = []
    report.update(result='placing', placement_attempts=[{'started_at': time.time(), 'events': events}])
    save()

    def record(event, **values):
        events.append({'event': event, **values})
        save()

    def confirm(message):
        try:
            return run3.ask(message.removesuffix(' [y/N] '))
        except EOFError:
            return False

    def capture(name):
        try:
            scan = run3.stable_capture(robot, planner.settings, handeye, name, directory)
            return {'scan': f'{scan.name}.npz'}
        except (ValueError, OSError, RuntimeError, cv2.error) as exc:
            return {'status': 'inconclusive', 'error': str(exc)}

    def slide_in(rb, x, y, touch_z, q, conf, *, slide, **_checks):
        seat = Pose(x, y, touch_z + run.FIRST_TOUCH_ABOVE_PRESSED, q, conf)
        place_paver(rb, seat, slide, planner.box, confirm, capture, record)
        time.sleep(1.)

    log = run.run(robot, [target], held_check=run.held_ask, confirm=confirm, log_path=directory / 'motion.json',
                  place_held=slide_in, raise_after=False)
    report.update(motion_result=log['result'], suction_left_on=bool(log.get('suction_left_on')))
    if log['result'] != 'done':
        report.update(result='slide motion incomplete', error=log['error'])
        save()
        return 130 if log['result'] == 'interrupted' else 2

    report['result'] = 'placed; awaiting depth inspection'
    save()
    run3.reviewed_move(robot, view_pose, planner.box, 'return to depth inspection view')
    scan = run3.stable_capture(robot, planner.settings, handeye, 'inspect', directory)
    result = {**reference.measure(scan, *tolerances), 'scan': 'inspect.npz'}
    report.update(result='depth inspection; ' + result['status'], inspection=result)
    save()
    print(json.dumps(result, indent=1))
    return 0 if result['status'] == 'verified' else 2


def main(argv=None):
    argv = list(argv or ())
    if argv[:1] == ['auto']:
        return run3.command(argv[1:], program='run5', description=f'Automatic experiment, invoked as run5 auto. {__doc__}',
                            planner_type=Planner, slot_policies=('easy',), placement_runner=execute_placement,
                            try_next_slot=True)
    taught_demo = {'--execute', '--two', '--held-only', '--simulate', '--wrist-recording'}
    if argv[:1] == ['demo'] or (argv[:1] != ['camera'] and '--live' not in argv
                                and taught_demo.intersection(arg.split('=', 1)[0] for arg in argv)):
        from .run5_demo import main as demo
        return demo(argv[1:] if argv[:1] == ['demo'] else argv)

    replay = argv[:1] == ['camera'] and '--live' not in argv
    args = argv[1:] if argv[:1] == ['camera'] else argv
    defaults = None if replay else dict(live=True, execute='--live' not in args, marker_xy=(0., 0.), joint_mm=3.,
                                        bed_view='board_view', pile_view='pile_view', bed_survey_goal='slot')
    return run3.command(args, program='run5',
                        description='Pick with the field camera picker and slide into slot 147 or 157. '
                                    'Live defaults: marker XY (0, 0) mm and joint margin 3 mm.',
                        planner_type=CameraPlanner, slot_orders=CAMERA_SLOTS, wrist_only=True,
                        slot_policies=('easy',), placement_runner=execute_camera_placement, try_next_slot=True,
                        check_held_view=False, defaults=defaults, field_pickup=True)
