"""Choose wrist survey views from measured bed coverage in a stationary session."""
from dataclasses import dataclass, field
import math
import json
import time
from pathlib import Path

import numpy as np

from . import plan, plan2, stack
from .robot import Pose


MAX_BED_PHOTOS = 20


@dataclass
class BedSurvey:
    handeye: dict
    goal: str
    coverage_goal: float
    cameras: list = field(default_factory=list)
    witnesses: dict = field(default_factory=dict)
    target: Pose | None = None

    session_key: str = ''
    restored: bool = False
    cached_empty: set = field(default_factory=set)
    map_source: str | None = None
    previous_cameras: list = field(default_factory=list)

    def restore(self, planner, directory):
        """Resume the latest compatible map after observing the marker at this parking."""
        self.restored = True
        if not self.session_key:
            return
        records = []
        for path in directory.parent.glob('live-*/report.json'):
            if path.parent == directory:
                continue
            record = json.loads(path.read_text())
            if record.get('bed_session_key') == self.session_key:
                records.append((path.parent, record))
        maps = [(p, r) for p, r in records if 'survey_checkpoint' in r]
        if not maps:
            return
        source, record = max(maps, key=lambda item: item[1]['survey_checkpoint']['time'])
        checkpoint = record['survey_checkpoint']
        size = planner.layout['parameters']['real_interior_size_mm']
        corners = np.array([[0,0,0], [size,0,0], [0,size,0], [size,size,0]])
        anchor = planner.frame
        old = corners @ np.asarray(checkpoint['axes']).T + checkpoint['origin']
        fresh = corners @ anchor.axes.T + anchor.origin
        if checkpoint['board'] != anchor.board_type or np.max(np.linalg.norm(old-fresh, axis=1)) > 10:
            return
        with np.load(source/'survey-points.npz') as data:
            points = data['points']
        states = {int(k): v for k, v in checkpoint['slots'].items()}
        # Journal the target as unknown from motion start. Only a verified inspection
        # promotes it to filled. This also handles interrupted and failed cycles.
        self.previous_cameras = checkpoint.get('cameras', [])
        for folder, past in sorted(records, key=lambda item: item[1]['started_at']):
            attempts = past.get('placement_attempts') or []
            changed_at = attempts[-1]['started_at'] if attempts else past.get('slot_recheck_failed', 0)
            if changed_at < checkpoint['time']:
                continue
            order = past['target']['stone']
            stone = planner.layout['by_order'][order]
            radius = math.hypot(stone['width_mm'], stone['length_mm']) / 2 + planner.joint
            points = points[np.max(np.abs(points[:, :2]-[stone['x_mm'], stone['y_mm']]), axis=1) > radius]
            verified = past.get('inspection', {}).get('status') == 'verified'
            states[order] = ('filled' if verified else 'unknown', None)
            if attempts and not verified:
                bounds = plan.grid_bounds(stone)
                for other in planner.layout['stones']:
                    if plan.share_edge(bounds, plan.grid_bounds(other)):
                        states[other['laying_order']] = ('unknown', None)
            if verified:
                # Recover current depth inside the changed area from the inspected placement.
                capture = folder / past['inspection']['scan']
                if capture.is_file():
                    observed = stack.load_scan(capture, Path(past['handeye']['file']))
                    local = anchor.local_points(observed)
                    keep = np.max(np.abs(local[:, :2]-[stone['x_mm'], stone['y_mm']]), axis=1) <= radius
                    inside = ((local[:, :2] >= 0) & (local[:, :2] < size)).all(axis=1)
                    points = np.concatenate([points, local[keep & inside]])
        self.cached_empty = {o for o, (state, _) in states.items() if state == 'empty'}
        self.map_source = source.name
        planner.bed_evidence = {**states, **planner.bed_evidence}
        planner.bed_depth_views.insert(0, points)
        planner.refresh_slots()
        return planner.save_bed_model(directory)

    def checkpoint(self, planner, directory):
        np.savez_compressed(directory/'survey-points.npz', points=np.concatenate(planner.bed_depth_views))
        return dict(time=time.time(), origin=planner.frame.origin.tolist(), axes=planner.frame.axes.tolist(),
                    board=planner.frame.board_type, slots=planner.bed_evidence.copy(),
                    cameras=self.previous_cameras + [p.tolist() for p in self.cameras])

    def decide(self, planner, scan, grid_path, remaining, aim):
        """Evaluate actual returns first. Use predicted visibility only to choose a viewpoint."""
        frame = planner.frame
        self.cameras.append(np.asarray(scan.tbc))
        result = dict(goal=self.goal, photos=len(self.cameras), requested_coverage=self.coverage_goal)
        if frame is None:
            retry = len(self.cameras) == 1 and remaining > 0
            return dict(result, action='retry_marker' if retry else 'stop', reason='marker not located')
        if not self.restored:
            restored_model = self.restore(planner, grid_path.parent)
            if restored_model is not None:
                result['restored_model'] = restored_model
        if self.map_source:
            result['reused_map'] = self.map_source
        with np.load(grid_path) as model:
            measured = model['sample_count'] > 0
        coverage = measured.mean()
        result['measured_percent'] = round(100 * coverage, 2)
        observations = plan2.bed_observations(scan, frame, planner.layout, planner.joint)
        # A fresh unresolved/filled observation invalidates previous empty-slot evidence.
        for order, (state, _) in observations.items():
            if state != 'empty':
                self.witnesses.pop(order, None)
                self.cached_empty.discard(order)
        verified = {s['laying_order'] for s, _ in planner.slots if s['laying_order'] in self.cached_empty}
        for stone, ground in planner.slots:
            order = stone['laying_order']
            if observations.get(order, (None,))[0] != 'empty':
                continue
            focus = frame.to_base([stone['x_mm'], stone['y_mm'], ground])
            ray = scan.tbc - focus
            ray = ray / max(np.linalg.norm(ray), 1e-9)
            previous = self.witnesses.setdefault(order, [])
            if any(a @ ray < math.cos(math.radians(15)) and abs(z-ground) <= 12 for a, z in previous):
                verified.add(order)
            previous.append((ray, ground))
        result['confirmed_orders'] = sorted(verified)
        if self.goal == 'map' and coverage >= self.coverage_goal:
            return dict(result, action='complete', reason='measured coverage reached')
        if self.goal == 'session' and coverage >= self.coverage_goal and planner.slots:
            return dict(result, action='complete', reason='mapped bed has an eligible placement slot',
                        confirmed_orders=[s['laying_order'] for s, _ in planner.slots])
        if self.goal == 'slot' and verified:
            return dict(result, action='complete', reason='eligible mapped slot' if self.cached_empty & verified else 'empty slot confirmed from two directions')
        if len(self.cameras) >= MAX_BED_PHOTOS:
            return dict(result, action='stop', reason=f'hard limit of {MAX_BED_PHOTOS} bed photos reached')
        if remaining <= 0:
            return dict(result, action='stop', reason='survey photo budget exhausted')
        return self.next_pose(planner, scan, measured, aim, result)

    def next_pose(self, planner, scan, measured, aim, result):
        # Aggregate the exact 10 mm coverage into ~100 mm patches for scoring only.
        size = planner.layout['parameters']['real_interior_size_mm']
        ix = np.arange(0, measured.shape[1], 10)
        iy = np.arange(0, measured.shape[0], 10)
        counts = np.add.reduceat(np.add.reduceat(measured.astype(float), iy, axis=0), ix, axis=1)
        area = np.outer(np.diff(np.r_[iy, measured.shape[0]]), np.diff(np.r_[ix, measured.shape[1]]))
        x = (ix*10 + np.minimum((ix+10)*10, size)) / 2
        y = (iy*10 + np.minimum((iy+10)*10, size)) / 2
        xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        weights = (1-counts/area).ravel()
        stones = [s for s in planner.layout['stones'] if s.get('ellipse_status', 'lay') == 'lay']
        if self.goal == 'slot' or (self.goal == 'session' and measured.mean() >= self.coverage_goal):
            filled = [plan.grid_bounds(s) for s in stones
                      if planner.bed_evidence.get(s['laying_order'], ('unknown',))[0] == 'filled']
            frontier = [s for s in stones if s['type'] == 'rectangular'
                        and planner.bed_evidence.get(s['laying_order'], ('unknown',))[0] != 'filled']
            adjacent = [s for s in frontier if any(plan.share_edge(plan.grid_bounds(s), b) for b in filled)]
            focus_stones = [s for s, _ in planner.slots] or adjacent or sorted(
                frontier, key=lambda s: (bool(s.get('already_laid')), s['laying_order']))[:8]
            focuses = [(s['x_mm'], s['y_mm']) for s in focus_stones]
            if not focuses:
                return dict(result, action='stop', reason='no remaining rectangular slot')
            distance = np.min([np.sum((xy-f)**2, axis=1) for f in focuses], axis=0)
            # Already measured cells still matter when corroborating a slot from another side.
            weights = (weights + .5) * np.exp(-distance / (2*180**2))
        else:
            focuses = xy[weights > 0]
        # Nearby candidate aims overlap. Keep one per 250 mm square.
        grouped = {}
        for f in focuses:
            grouped.setdefault(tuple(np.floor_divide(f, 250)), []).append(f)
        frame = planner.frame
        points = np.column_stack([xy, np.zeros(len(xy))]) @ frame.axes.T + frame.origin
        # Estimate usable optical field from this depth frame, including colour/depth offset.
        rays = (scan.B-scan.tbc) @ scan.Rbc
        rays = rays[rays[:, 2] > 1]
        if len(rays) < 36:
            return dict(result, action='stop', reason='insufficient depth to estimate visible area')
        lo, hi = np.percentile(rays[:, :2]/rays[:, 2,None], [2, 98], axis=0)
        here = Pose(*scan.tool, tuple(scan.q), planner.reference.conf)
        best = None
        cameras = np.asarray(self.previous_cameras + self.cameras)
        for group in grouped.values():
            focus_xy = np.mean(group, axis=0)
            focus = frame.to_base([*focus_xy, 0])
            for height, offset in ((650, 300), (550, 400)):
                for dx, dy in ((offset, 0), (-offset, 0), (0, offset), (0, -offset)):
                    camera = focus + frame.axes @ [dx, dy, height]
                    # Aim from a different direction even when prior evidence was sparse.
                    direction = camera-focus
                    old = cameras-focus
                    cosines = (old @ direction) / np.maximum(np.linalg.norm(old, axis=1)*np.linalg.norm(direction), 1)
                    nearest_angle = math.degrees(math.acos(float(np.clip(max(cosines), -1, 1))))
                    if np.min(np.linalg.norm(camera-cameras, axis=1)) < 80 or nearest_angle < 12:
                        continue
                    try:
                        pose = aim(camera, focus, here, self.handeye)
                    except ValueError:
                        continue
                    if not all(planner.box[k][0] <= getattr(pose,k) <= planner.box[k][1] for k in 'xyz'):
                        continue
                    rotation = stack.quat_to_R(pose.q) @ self.handeye['T_tool0_cam']['R']
                    optical = (points-camera) @ rotation
                    uv = optical[:, :2] / np.maximum(optical[:, 2,None], 1)
                    visible = (optical[:,2] > 0) & ((uv >= lo) & (uv <= hi)).all(axis=1)
                    gain = float(weights[visible].sum())
                    if gain <= 0:
                        continue
                    score = gain * (1 + min(nearest_angle, 60)/120)
                    if best is None or score > best[0]:
                        best = score, pose, focus_xy, camera, nearest_angle, math.degrees(math.atan2(offset, height))
        if best is None:
            return dict(result, action='stop', reason='no unused in-bounds viewpoint with predicted coverage')
        _, self.target, focus_xy, camera, angle, tilt = best
        return dict(result, action='capture', focus_bed_xy_mm=focus_xy.tolist(),
                    camera_base_xyz_mm=camera.tolist(), separation_deg=round(angle, 1),
                    tilt_from_vertical_deg=round(tilt, 1),
                    flange_xyz_mm=[self.target.x, self.target.y, self.target.z], flange_q=self.target.q)
