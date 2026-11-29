"""Plan one stone from calibrated camera observations in the current parking position."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import cv2
import numpy as np

from . import pile_model, placement_verify, plan, stack
from .robot import Pose
from .run import FIRST_TOUCH_ABOVE_PRESSED, SET_DOWN_SLOW_MM, Recipe, check_plan

DEPTH_SUPPORT_MM = 7.0
TOP_PLANE_TOLERANCE_MM = 4.0
MAX_UNOBSERVED_RADIUS_MM = 7.0
MAX_STATIONARY_XY_DRIFT_MM = 1.5
MAX_STATIONARY_Z_DRIFT_MM = 2.5


@dataclass
class BedFrame:
    # Bottom-left plan origin at paver-top height and plan axes, all in base mm.
    origin: np.ndarray
    axes: np.ndarray
    reprojection_px: float
    board_type: str | None = None

    def to_base(self, xyz):
        return self.origin + self.axes @ xyz

    def local_points(self, scan):
        return (scan.B - self.origin) @ self.axes


def _grid_points(image):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.GridBoard((2, 2), 40, 20, dictionary)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if ids is None:
        return None
    if len(set(ids.ravel()).intersection(board.getIds().ravel())) < 2:
        return None
    objects, pixels = board.matchImagePoints(corners, ids)
    if objects is None or len(objects) < 8 or len(set(ids.ravel())) != len(ids):
        return None
    return objects, pixels


def _a3_points(image):
    # Geometry of the landscape charuco_A3.pdf, in millimetres.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((9, 6), 42, 31, dictionary)
    corners, ids, _, markers = cv2.aruco.CharucoDetector(board).detectBoard(image)
    if ids is None or len(ids) < 8 or board.checkCharucoCornersCollinear(ids):
        return None
    # The smaller A4 print shares IDs 0..16 but has a different scale.
    if markers is None or not np.any((markers >= 17) & (markers < 27)):
        return None
    return board.matchImagePoints(corners, ids)


def locate_board(scan, marker_xy):
    """Locate one supported sheet using the bottom-left of its active pattern."""
    fits = []
    for name, height, detect in (('grid-2x2', 100, _grid_points), ('charuco-A3', 252, _a3_points)):
        points = detect(scan.img)
        if points is not None:
            frame = _fit_board(scan, marker_xy, *points, height, name)
            if frame is not None:
                fits.append(frame)
    # One measured offset cannot describe two different sheets in the same view.
    return fits[0] if len(fits) == 1 else None


def _fit_board(scan, marker_xy, objects, pixels, height, name):
    objects = objects.reshape(-1, 3).astype(float)
    # Use marker-local right/up coordinates for PnP, then subtract the plan offset.
    objects[:, 1] = height - objects[:, 1]
    pixels = pixels.reshape(-1, 1, 2).astype(float)
    normalized = cv2.fisheye.undistortPoints(pixels, scan.K, scan.D)
    ok, rv, tv = cv2.solvePnP(objects, normalized, np.eye(3), None)
    if not ok:
        return None
    rotation = cv2.Rodrigues(rv)[0]
    camera_points = objects @ rotation.T + tv.ravel()
    projected = cv2.fisheye.projectPoints(objects[:, None, :], rv, tv, scan.K, scan.D)[0]
    error = float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=2))))
    axes = scan.Rbc @ rotation
    if (not np.isfinite(error) or error > 3 or camera_points[:, 2].min() <= 0
            or axes[2, 2] < math.cos(math.radians(6))):
        return None
    origin = scan.tbc + scan.Rbc @ tv.ravel() - axes @ np.array([*marker_xy, 0.0])
    return BedFrame(origin, axes, error, name)


def surface(points, stone, margin=0.0):
    """Return local surface height only when all nine footprint regions have depth."""
    xy = points[:, :2] - [stone['x_mm'], stone['y_mm']]
    angle = math.radians(stone['angle_deg'])
    c, s = math.cos(angle), math.sin(angle)
    # Axis-aligned precrop avoids rotating the full scene for every plan slot.
    length = stone['length_mm'] + 2 * margin
    width = stone['width_mm'] + 2 * margin
    near = np.max(np.abs(xy), axis=1) <= math.hypot(length, width) / 2
    uv = xy[near] @ np.array([[c, -s], [s, c]]) / [length, width] + 0.5
    inside = np.all((uv >= 0) & (uv < 1), axis=1)
    if inside.sum() < 36:
        return None
    bins = (uv[inside] * 3).astype(int)
    if np.min(np.bincount(bins[:, 0] * 3 + bins[:, 1], minlength=9)) < 2:
        return None
    z = points[near, 2][inside]
    low, high = np.percentile(z, [3, 97])
    if margin >= 0 and np.any(z > np.median(z) + 12):
        # A small obstruction at the edge can disappear in a percentile spread.
        return None
    if high - low > 12:
        return None
    return float(np.median(z))


def bed_observations(scan, frame, layout, joint):
    points = frame.local_points(scan)
    if not len(points):
        return {}
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    seen = {}
    for stone in layout['stones']:
        x, y = stone['x_mm'], stone['y_mm']
        if not (low[0] < x < high[0] and low[1] < y < high[1]):
            continue
        # Unknown evidence at a previously observed slot invalidates its old
        # verdict. A slot entirely outside this view keeps its previous evidence.
        half = math.hypot(stone['length_mm'], stone['width_mm']) / 2 + joint
        local = points[(abs(points[:, 0]-x) <= half) & (abs(points[:, 1]-y) <= half)]
        if not len(local) or not np.any(np.linalg.norm(local[:, :2] - [x, y], axis=1) < stone['width_mm']/2):
            continue
        z = surface(local, stone, -8)
        state = 'unknown'
        if z is not None and abs(z) <= 10:
            state = 'filled'
        elif z is not None and abs(z + stone['height_mm']) <= 12:
            z = surface(local, stone, joint)
            if z is not None and abs(z + stone['height_mm']) <= 12:
                state = 'empty'
        seen[stone['laying_order']] = (state, z)
    return seen


def bed_slots(layout, evidence):
    slots = [{**layout['by_order'][order], 'state': state} for order, (state, _) in evidence.items()]
    candidates = plan.local_candidates(layout, {'frame': 'vlad_bed_mm', 'slots': slots})
    return [(s, evidence[s['laying_order']][1]) for s in candidates]


def observed_cells(layout, evidence):
    cells = {}
    for order, (state, _) in evidence.items():
        stone = layout['by_order'][order]
        x0, y0, x1, y1 = plan.grid_bounds(stone)
        if stone.get('ellipse_status') == 'lay':
            for x in range(x0, x1):
                for y in range(y0, y1):
                    cells[x, y] = state
    return cells


def edge_states(stone, cells):
    """Observed cell states on the south, east, north and west sides of a plan stone."""
    x0, y0, x1, y1 = plan.grid_bounds(stone)
    sides = ([(x, y0-1) for x in range(x0, x1)], [(x1, y) for y in range(y0, y1)],
             [(x, y1) for x in range(x0, x1)], [(x0-1, y) for y in range(y0, y1)])
    return [set(cells.get(cell) for cell in side) for side in sides]


def easy_slots(layout, evidence, candidates):
    """Prefer three free sides, then two adjacent free sides, on the observed laying front."""
    cells = observed_cells(layout, evidence)
    eligible = []
    for stone, z in candidates:
        free = [states == {'empty'} for states in edge_states(stone, cells)]
        if any(free[i] and free[(i+1) % 4] for i in range(4)):
            eligible.append((-sum(free), stone['laying_order'], stone, z))
    return [(stone, z) for _, _, stone, z in sorted(eligible)]


def capture_bed(scan, frame, layout, joint):
    return bed_slots(layout, bed_observations(scan, frame, layout, joint))


def raw_depth(scan):
    # Synthetic and older in-memory scans can supply only the base-frame cloud.
    raw = getattr(scan, 'raw_B', None)
    return scan.B if raw is None else raw


def placement_depth(scan, frame, stone_height):
    """Reject isolated spikes, preserving locally supported steps and brick edges."""
    raw = raw_depth(scan)
    finite = np.isfinite(raw).all(axis=1)
    local = (raw[finite] - frame.origin) @ frame.axes
    keep = stack.depth_patch_inliers(local, cell=20.0, keep_mm=8.0, min_samples=8, min_fraction=.7)
    ordinary = stack.depth_patch_inliers(local, cell=20.0, keep_mm=stone_height + 12,
                                        min_samples=8, min_fraction=.5)
    keep &= ordinary
    if not keep.all():
        # An isolated height in a dense, consistent patch is likely noise. Use
        # the raw 3D neighbourhood so a narrow obstacle spanning two patches
        # can support itself even when the patch median is the bedding height.
        # Give height more weight so nearby but inconsistent spikes don't agree.
        points = local.astype(np.float32)
        points[:, 2] *= 2
        tree = cv2.flann_Index(points, {'algorithm': 1, 'trees': 1})
        _, squared_distances = tree.knnSearch(points[~keep], 8, params={'checks': -1})
        # Very large spikes sometimes form chance triples. Require stronger support
        # for points separated from the local surface by more than a brick height.
        support = np.where(ordinary[~keep], squared_distances[:, 2], squared_distances[:, 7])
        keep[~keep] = support <= DEPTH_SUPPORT_MM**2
    return local[keep], len(raw) - int(np.count_nonzero(keep))


def footprint_covered(points, dims):
    """Require a real sample near every part of the rectangle, including its edges."""
    if not len(points):
        return False
    step = 2.0
    size = np.ceil(dims / step).astype(int) + 1
    gap = np.ones(tuple(size[::-1]), np.uint8)
    x, y = np.clip(np.rint((points + dims / 2) / step).astype(int), 0, size - 1).T
    gap[y, x] = 0
    return cv2.distanceTransform(gap, cv2.DIST_L2, 5).max() * step <= MAX_UNOBSERVED_RADIUS_MM


@dataclass
class PlacementReference:
    scan: stack.Scan
    frame: BedFrame
    stone: dict
    ground: float

    @cached_property
    def bed_points(self):
        return placement_depth(self.scan, self.frame, self.stone['height_mm'])[0]

    @cached_property
    def image_reference(self):
        try:
            return placement_verify.prepare(self.scan, self.frame, self.stone, self.ground)
        except (ValueError, cv2.error):
            return None

    def standoff_mm(self):
        top = self.frame.to_base([self.stone['x_mm'], self.stone['y_mm'],
                                  self.ground + self.stone['height_mm']])
        return float((self.scan.tbc - top) @ self.frame.axes[:, 2])

    def measure(self, scan, position_mm, yaw_deg, height_mm):
        """Fit the raised surface in bed millimetres using paired depth captures."""
        result = {'order': self.stone['laying_order'], 'status': 'inconclusive',
                  'position_tolerance_mm': position_mm, 'yaw_tolerance_deg': yaw_deg,
                  'height_tolerance_mm': height_mm}
        before = self.scan
        if not same_wrist_calibration(before, scan):
            return {**result, 'reason': 'depth captures use different wrist calibrations'}
        if (math.dist(scan.tbc, before.tbc) > 5
                or np.trace(before.Rbc.T @ scan.Rbc) < 1 + 2 * math.cos(math.radians(1))):
            return {**result, 'reason': 'depth scan invalid or wrist view moved'}
        stone = self.stone
        xy = np.array([stone['x_mm'], stone['y_mm']])
        dims = np.array([stone['length_mm'], stone['width_mm']])
        expected_z = self.ground + stone['height_mm']
        local, removed = placement_depth(scan, self.frame, stone['height_mm'])
        result['depth_samples_removed'] = removed
        uv = (local[:, :2] - xy) @ stone_axes(stone['angle_deg'])
        near = np.all(np.abs(uv) <= dims / 2 + 40, axis=1)
        # Exclude bedding and keep relief around the nominal top plane.
        near &= np.abs(local[:, 2] - expected_z) < stone['height_mm'] / 2
        camera_bed = (before.tbc - self.frame.origin) @ self.frame.axes
        bed_to_camera = self.frame.axes.T @ before.Rbc
        after_pc = (local[near] - camera_bed) @ bed_to_camera
        front = after_pc[:, 2] > 0
        after = local[near][front]
        if len(after) < 60:
            return {**result, 'reason': 'too few depth samples near the expected brick top'}
        before_pc = (self.bed_points - camera_bed) @ bed_to_camera
        before_z = self.bed_points[:, 2]
        top_pc = (np.array([*xy, expected_z]) - camera_bed) @ bed_to_camera
        if top_pc[2] <= 0:
            return {**result, 'reason': 'slot is behind the reference camera'}

        # The arm pose alone cannot catch a shifted camera or moving bed. Use
        # the unchanged bedding and any reliable visual features as vetoes.
        ring = np.all(np.abs(uv) <= dims / 2 + 90, axis=1) & np.any(np.abs(uv) > dims / 2 + 40, axis=1)
        surround = local[ring & (np.abs(local[:, 2] - self.ground) <= 12)]
        surround_pc = (surround - camera_bed) @ bed_to_camera
        visible = surround_pc[:, 2] > 0
        surround = surround[visible]
        if len(surround) >= 60:
            z0 = depth_at_rays(surround_pc[visible], before_pc, before_z, top_pc[2])
            same_surface = np.abs(z0 - self.ground) <= 12
            if np.count_nonzero(same_surface) >= 60 and np.min(np.ptp(surround[same_surface, :2], axis=0)) >= 45:
                delta = surround[same_surface, 2] - z0[same_surface]
                drift = float(np.median(delta))
                if np.percentile(np.abs(delta - drift), 80) <= MAX_STATIONARY_Z_DRIFT_MM:
                    result['stationary_height_change_mm'] = drift
                    if abs(drift) > min(MAX_STATIONARY_Z_DRIFT_MM, height_mm):
                        return {**result, 'reason': 'surrounding bedding moved in depth between captures'}
        if self.image_reference is not None and scan.img is not None:
            try:
                drift = placement_verify.stationary_offset_mm(self.image_reference, scan)
            except (ValueError, cv2.error):
                drift = None
            if drift is not None:
                result['stationary_image_shift_mm'] = drift
                if drift > min(MAX_STATIONARY_XY_DRIFT_MM, position_mm):
                    return {**result, 'reason': 'stationary image features shifted between captures'}

        z0 = depth_at_rays(after_pc[front], before_pc, before_z, top_pc[2])
        top = after[after[:, 2] - z0 > stone['height_mm'] / 2]
        result['new_depth_points'] = len(top)
        if len(top) < 60:
            return {**result, 'reason': 'too little newly raised surface in the depth pair'}

        # Fit a first plane independently of the footprint so a stray return
        # cannot stretch the bounding rectangle before the plane is verified.
        top_z = top[:, 2]
        central = np.abs(top_z - np.median(top_z)) <= 15
        design = np.column_stack((top[:, :2] - xy, np.ones(len(top))))
        plane, _, rank, _ = np.linalg.lstsq(design[central], top_z[central], rcond=None)
        in_plane = np.abs(top_z - design @ plane) <= TOP_PLANE_TOLERANCE_MM
        plane_points = int(np.count_nonzero(in_plane))
        result['top_plane_outliers'] = len(top) - plane_points
        if rank < 3 or plane_points < max(60, .95 * len(top)):
            return {**result, 'reason': 'raised depth points do not form one reliable top plane'}
        top = top[in_plane]

        (x, y), (length, width), angle = cv2.minAreaRect(top[:, :2].astype(np.float32))
        if length < width:
            length, width, angle = width, length, angle + 90
        measured_dims = np.array([length, width])
        if np.any(measured_dims < dims - 8) or np.any(measured_dims > dims + 5):
            return {**result, 'reason': 'raised footprint is incomplete or matches more than one object'}
        center = np.array([x, y])
        aligned = (top[:, :2] - center) @ stone_axes(angle)
        if not footprint_covered(aligned, measured_dims):
            return {**result, 'reason': 'depth coverage has holes across the brick top'}
        a = np.column_stack((aligned, np.ones(len(top))))
        u, v, z = np.linalg.lstsq(a, top[:, 2], rcond=None)[0]
        plane_spread = float(np.percentile(np.abs(top[:, 2] - a @ [u, v, z]), 95))
        if plane_spread > TOP_PLANE_TOLERANCE_MM:
            return {**result, 'reason': 'raised depth points do not form one reliable top plane'}

        offset = center - xy
        yaw = (angle - stone['angle_deg'] + 90) % 180 - 90
        height = float(z - expected_z)
        max_height = abs(height) + float(np.abs([u, v]) @ (dims / 2))
        position = float(np.linalg.norm(offset))
        # The sampled outline can move by half a sample or rotate by one
        # sample across the long edge without the physical footprint changing.
        points = np.ascontiguousarray(aligned, dtype=np.float32)
        tree = cv2.flann_Index(points, {'algorithm': 1, 'trees': 1})
        neighbors, _ = tree.knnSearch(points, 6, params={'checks': -1})
        steps = np.abs(points[neighbors[:, 1:]] - points[:, None, :])
        directions = (steps >= steps[:, :, ::-1]) & (steps > .001)
        nearest = np.min(np.where(directions, steps, np.inf), axis=1)
        finite_pitch = [np.median(axis[np.isfinite(axis)]) for axis in nearest.T if np.isfinite(axis).any()]
        pitch = float(max(finite_pitch)) if finite_pitch else MAX_UNOBSERVED_RADIUS_MM
        errors = np.array([position, abs(yaw), max_height])
        limits = np.array([position_mm, yaw_deg, height_mm])
        guard = np.array([max(.5, pitch / 2), math.degrees(math.atan2(pitch, length)), max(.5, plane_spread)])
        if np.any(errors - guard > limits):
            result['status'] = 'out of tolerance'
        elif np.all(errors + guard <= limits):
            result['status'] = 'verified'
        else:
            result['reason'] = 'placement is too close to a tolerance boundary for this depth resolution'
        return {**result, 'measurement_guard': dict(position_mm=guard[0], yaw_deg=guard[1], height_mm=guard[2]),
                'center_xy_bed_mm': center.tolist(), 'yaw_bed_deg': angle % 180,
                'top_bed_mm': float(z), 'size_mm': measured_dims.tolist(),
                'offset_xy_mm': offset.tolist(), 'position_error_mm': position,
                'offset_yaw_deg': yaw, 'offset_height_mm': height, 'max_height_error_mm': max_height,
                'tilt_deg': math.degrees(math.atan(math.hypot(u, v)))}


def stone_axes(angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s], [s, c]])


def same_wrist_calibration(before, after):
    def extrinsic(scan):
        inverse = stack.quat_to_R(scan.q).T
        return inverse @ scan.Rbc, inverse @ (scan.tbc - scan.tool)

    r0, t0 = extrinsic(before)
    r1, t1 = extrinsic(after)
    return (np.allclose(r0, r1, atol=1e-6) and np.allclose(t0, t1, atol=.01)
            and np.allclose(before.K, after.K) and np.allclose(before.D.ravel(), after.D.ravel()))


def depth_at_rays(after, before_pc, before_z, standoff):
    """Look up the bed height along each ray in the reference camera's view."""
    def project(pc):
        return pc[:, :2] * (standoff / pc[:, 2, None])

    rays = project(after)
    origin = np.floor(rays.min(axis=0)) - 8
    size = (np.ceil(rays.max(axis=0)) + 9 - origin).astype(int)
    heights = np.full(len(after), np.nan)
    if np.any(size > 1000):
        return heights
    valid = np.isfinite(before_pc).all(axis=1) & (before_pc[:, 2] > 0)
    xy = np.rint(project(before_pc[valid]) - origin).astype(int)
    inside = np.all((xy >= 0) & (xy < size), axis=1)
    x, y = xy[inside].T
    if not len(x):
        return heights
    # One millimetre per cell at the nominal top plane. Keep the closest return
    # when samples share a cell, and leave holes beyond 6 mm unobserved.
    depths = np.full((size[1], size[0]), np.inf)
    camera_depth = before_pc[valid, 2][inside]
    np.minimum.at(depths, (y, x), camera_depth)
    grid = np.zeros_like(depths)
    nearest = camera_depth == depths[y, x]
    grid[y[nearest], x[nearest]] = before_z[valid][inside][nearest]
    seen = np.isfinite(depths)
    distance, labels = cv2.distanceTransformWithLabels(
        (~seen).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.empty(int(labels.max()) + 1)
    lookup[labels[seen]] = grid[seen]
    ax, ay = np.rint(rays - origin).astype(int).T
    matched = distance[ay, ax] <= 6
    heights[matched] = lookup[labels[ay[matched], ax[matched]]]
    return heights


@dataclass
class Planner:
    layout: dict
    marker_xy: tuple
    reference: Pose
    settings: dict
    joint: float
    box: dict
    frame: BedFrame | None = None
    slots: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    pickup: stack.Stone | None = None
    target: dict | None = None
    reasons: list = field(default_factory=list)

    detector: object | None = None
    bed_evidence: dict = field(default_factory=dict)
    far_scan: object | None = None
    modeled: list = field(default_factory=list)
    attempted_close: set = field(default_factory=set)
    survey_poses: tuple = ()
    survey_target: Pose | None = None
    stationary_bed: bool = False
    slot_policy: str = "open"
    bed_depth_views: list = field(default_factory=list)
    camera_pick_pose: Pose | None = None

    def refresh_slots(self):
        self.slots = bed_slots(self.layout, self.bed_evidence)
        if self.slot_policy == 'easy':
            self.slots = easy_slots(self.layout, self.bed_evidence, self.slots)

    def overlay_slots(self):
        return ((stone, z, (0, 200, 255)) for stone, z in self.slots)

    def record_bed_depth(self, scan):
        """Keep observed geometry from all bed views in this stationary survey."""
        points = self.frame.local_points(scan)
        size = self.layout['parameters']['real_interior_size_mm']
        inside = ((points[:, :2] >= 0) & (points[:, :2] < size)).all(axis=1)
        self.bed_depth_views.append(points[inside].astype(np.float32))

    def save_bed_model(self, directory):
        """Median measured Z per 10 mm cell, sample counts and unseen cells (NaN)."""
        size = self.layout['parameters']['real_interior_size_mm']
        n = math.ceil(size / 10)
        points = np.concatenate(self.bed_depth_views)
        # A later marker fit can move the reference by a few mm. Keep each
        # view in the original, stationary bed frame throughout a survey.
        xy = np.clip(np.floor(points[:, :2] / 10).astype(int), 0, n - 1)
        cell = xy[:, 1]*n + xy[:, 0]
        order = np.lexsort((points[:, 2], cell))
        cells, starts, counts = np.unique(cell[order], return_index=True, return_counts=True)
        height = np.full(n*n, np.nan, np.float32)
        samples = np.zeros(n*n, np.int32)
        z = points[order, 2]
        height[cells] = (z[starts + (counts-1)//2] + z[starts + counts//2]) / 2
        samples[cells] = counts
        np.savez_compressed(directory/'bed-model.npz', top_z_mm=height.reshape(n, n),
                            sample_count=samples.reshape(n, n), cell_mm=10.,
                            bed_origin_base_mm=self.frame.origin, bed_axes_base=self.frame.axes)
        return dict(file='bed-model.npz', measured_cells=len(cells), total_cells=n*n,
                    views=len(self.bed_depth_views))


    def outside_bed(self, xy):
        if self.frame is None:
            return True
        # XY projection of the bed plane (tilt is limited by locate_board).
        local = np.linalg.solve(self.frame.axes[:2, :2], np.asarray(xy) - self.frame.origin[:2])
        size = self.layout['parameters']['real_interior_size_mm']
        return bool(np.any((local < -stack.L / 2) | (local > size + stack.L / 2)))

    def observe(self, scan, role):
        """Ingest one fresh view. Only close wrist evidence can qualify a grip."""
        if role in ('overview', 'bed'):
            frame = locate_board(scan, self.marker_xy)
            if frame is not None:
                if self.frame is not None:
                    size = self.layout['parameters']['real_interior_size_mm']
                    # A displaced anchor changes every slot's physical location.
                    corners = ([0, 0, 0], [size, 0, 0], [0, size, 0], [size, size, 0])
                    shift = max(np.linalg.norm(frame.to_base(v)-self.frame.to_base(v)) for v in corners)
                    if self.stationary_bed and shift > 25:
                        raise ValueError(f'stationary bed anchor disagrees by {shift:.0f} mm across the plan')
                    if not self.stationary_bed and shift > 5:
                        self.bed_evidence.clear()
                        self.bed_depth_views.clear()
                        self.frame = frame
                else:
                    self.frame = frame
            if self.frame is not None:
                self.record_bed_depth(scan)
                self.bed_evidence.update(bed_observations(scan, self.frame, self.layout, self.joint))
                self.refresh_slots()
        if role in ('overview', 'pile') and len(scan.B) >= 200:
            # Estimate a search plane from this pile, without a taught pile location.
            z = float(np.percentile(scan.B[:, 2], 85))
            if self.detector is None:
                proposals = [{**c, 'search_z': z} for c in stack.far_candidates(scan, z)]
            else:
                proposals = self.detector.propose(scan, self.settings['layer_top_z'])
            found = [c for c in proposals if self.outside_bed([c['x'], c['y']])]
            if found or role == 'pile':
                self.far_scan = scan
                self.attempted_close.clear()
                self.modeled = []
                self.candidates = found
                self.pickup = None
        self.candidates = [c for c in self.candidates if self.outside_bed([c['x'], c['y']])]
        if self.pickup and not self.outside_bed([self.pickup.x, self.pickup.y]):
            self.pickup = None
        self.reasons = []
        if role == 'close' and self.detector is not None:
            self._model_close(scan)
        elif role == 'close':
            self.pickup = None
            rejected = []
            for candidate in self.candidates:
                xy = [candidate['x'], candidate['y']]
                on = np.linalg.norm(scan.B[:, :2] - xy, axis=1) < 30
                if on.sum() < 50:
                    continue
                settings = {**self.settings, 'layer_top_z': float(np.median(scan.B[on, 2]))}
                stone = stack.examine(scan, candidate, settings)
                if stone.ok and self.outside_bed([stone.x, stone.y]):
                    self.pickup = stone
                    break
                rejected.append(candidate)
                self.reasons.append(stone.reason or 'candidate overlaps bed')
            # Try an unexamined stone first on the next close look.
            self.candidates = [c for c in self.candidates if c not in rejected] + rejected
        self.target = self.build_target()

    def _model_close(self, scan):
        self.pickup = None
        self.modeled = []
        if self.far_scan is None or not self.candidates:
            self.reasons.append('no wrist pile overview')
            return
        if np.linalg.norm(scan.tbc - self.far_scan.tbc) < 1:
            self.reasons.append('close scan repeats the overview camera position')
            return
        for row in self.detector.match(self.far_scan, scan, self.candidates):
            idx = row['id']
            if 'pose' not in row:
                self.reasons.append(f"pile #{idx}: {row['reason']}")
                continue
            pose = row['pose']
            stone = pile_model.qualify(scan, pose, self.settings)
            if not self.outside_bed([stone.x, stone.y]):
                stone.ok, stone.reason = False, 'model overlaps the bed'
            self.modeled.append(dict(id=idx, pose=pose, grip_ok=stone.ok, reason=stone.reason, checks=stone.checks))
            if stone.ok:
                self.pickup = stone
                return
            self.reasons.append(f'pile #{idx}: {stone.reason}')

    def missing(self):
        missing = []
        if self.frame is None or not self.slots:
            missing.append('bed')
        if self.pickup is None:
            missing.append('close' if self.candidates else 'pile')
        elif self.target is None and self.slots:
            missing.append('bed')
        return missing

    def next_view(self, available):
        """Prioritize views capable of resolving missing evidence; stable tie order."""
        needs = self.missing()
        if not needs:
            return None
        def value(view):
            role, source = view
            if source == 'candidate' and self.detector is not None and not any(
                    c['id'] not in self.attempted_close for c in self.candidates):
                return 0
            if role == 'overview':
                return sum(n in ('bed', 'pile') for n in needs)
            return int(role in needs)
        return max((v for v in available if value(v)), key=value, default=None)

    def build_target(self):
        if self.pickup is None or self.frame is None:
            return None
        grip = self.pickup
        settings = self.settings
        contact_offset = settings['pressed_z'] - settings['layer_top_z']
        pick = self.camera_pick_pose
        if pick is None:
            pick = stack.pick_pose(grip, self.reference, settings)
            pick.z = grip.top_z + contact_offset
        bed_yaw = math.degrees(math.atan2(self.frame.axes[1, 0], self.frame.axes[0, 0]))
        for stone, ground in self.slots:
            top = self.frame.to_base([stone['x_mm'], stone['y_mm'], ground + stone['height_mm']])
            # At the reference tool orientation the stone's long axis points along base Y.
            yaw = bed_yaw + stone['angle_deg'] - 90
            yaw = grip.yaw + (yaw - grip.yaw + 90) % 180 - 90
            x, y = stack.tool_xy(top[:2], yaw, settings)
            place = Pose(float(x), float(y), float(top[2]) + contact_offset + FIRST_TOUCH_ABOVE_PRESSED,
                         stack.turn_z(self.reference.q, yaw), self.reference.conf)
            # A misplaced underside can meet the top of a neighbour a full brick height before seating.
            guarded_descent = stone['height_mm'] + SET_DOWN_SLOW_MM
            carry_z = max(pick.z + FIRST_TOUCH_ABOVE_PRESSED + 150, place.z + max(150, guarded_descent))
            t = dict(stone=stone['laying_order'], pick=pick, place=place, column=0, layer=grip.layer,
                     carry_z=carry_z, guarded_descent_mm=guarded_descent)
            problems = check_plan([t], self.box, Recipe())
            if not problems:
                try:
                    return self.placement_path(t, stone)
                except ValueError as exc:
                    problems = [f"slot {stone['laying_order']}: {exc}"]
            self.reasons.extend(problems)
        return None

    def placement_path(self, target, stone):
        return target

    def placement_slot(self):
        return next((stone, ground) for stone, ground in self.slots if stone['laying_order'] == self.target['stone'])

    def placement_reference(self, scan):
        stone, ground = self.placement_slot()
        reference = PlacementReference(scan, self.frame, stone, ground)
        observed = surface(reference.bed_points, stone, self.joint)
        if observed is None or abs(observed - ground) > 12:
            raise ValueError('depth reference does not confirm the planned slot and its margin are empty')
        points = reference.bed_points
        dims = np.array([stone['length_mm'], stone['width_mm']])
        axes = stone_axes(stone['angle_deg'])
        center = [stone['x_mm'], stone['y_mm']]
        uv = (points[:, :2] - center) @ axes
        bedding = np.all(np.abs(uv) <= dims / 2, axis=1) & (np.abs(points[:, 2] - observed) <= 12)
        if not footprint_covered(uv[bedding], dims):
            raise ValueError('depth coverage has holes across the planned placement slot')
        # A neighbouring brick can overlap by just one visible depth sample.
        # Keep returns at plausible neighbouring brick heights near the edge.
        raw = raw_depth(scan)
        local = (raw[np.isfinite(raw).all(axis=1)] - self.frame.origin) @ self.frame.axes
        height = local[:, 2] - observed
        raised = local[(height > 12) & (height <= stone['height_mm'] + 12), :2]
        edge_distance = np.abs((raised - center) @ axes) - dims / 2
        at_edge = np.all(edge_distance <= self.joint, axis=1) & np.any(edge_distance >= -DEPTH_SUPPORT_MM, axis=1)
        if np.any(at_edge):
            raise ValueError('depth reference does not confirm the planned slot and its margin are empty')
        reference.ground = observed
        return reference

    def seated_pose(self, reference):
        _, ground = self.placement_slot()
        shift = self.frame.axes[:, 2] * (reference.ground - ground)
        return self.target['place'].moved(*map(float, shift))

    def initial_placement_target(self, reference):
        place = self.seated_pose(reference)
        guarded_descent = self.target.get('guarded_descent_mm', 0)
        carry_z = max(self.target['carry_z'], place.z + max(150, guarded_descent))
        target = {**self.target, 'place': place, 'carry_z': carry_z}
        problems = check_plan([target], self.box, Recipe())
        if problems:
            raise ValueError('; '.join(problems))
        return target

    def correction_target(self, reference, scan, measurement):
        """Grasp the measured brick and put it back at the original seated pose."""
        if measurement['status'] != 'out of tolerance' or measurement['tilt_deg'] > 4:
            raise ValueError('depth cannot support a flat correction grip')
        cx, cy = measurement['center_xy_bed_mm']
        top = self.frame.to_base([cx, cy, measurement['top_bed_mm']])
        stone = reference.stone
        measured_yaw = measurement['yaw_bed_deg']

        def heading(angle):
            direction = self.frame.axes[:, :2] @ stone_axes(angle)[:, 0]
            return math.degrees(math.atan2(direction[1], direction[0]))

        place = self.seated_pose(reference)
        relative = stack.quat_to_R(place.q) @ stack.quat_to_R(self.reference.q).T
        place_yaw = math.degrees(math.atan2(relative[1, 0], relative[0, 0]))
        yaw = (heading(measured_yaw) - heading(stone['angle_deg']) + 90) % 180 - 90
        grip_yaw = place_yaw + yaw
        px, py = stack.tool_xy(top[:2], grip_yaw, self.settings)
        contact = self.settings['pressed_z'] - self.settings['layer_top_z']
        pick = Pose(float(px), float(py), float(top[2]) + contact, stack.turn_z(place.q, yaw), place.conf)
        seat_top = self.frame.to_base([stone['x_mm'], stone['y_mm'], reference.ground + stone['height_mm']])
        if not (self.camera_room(scan, pick, grip_yaw, top[2])
                and self.camera_room(reference.scan, place, place_yaw, seat_top[2])
                and self.camera_room(scan, place, place_yaw, seat_top[2], measurement)):
            raise ValueError('depth does not show camera housing clearance for the correction')

        raw = raw_depth(scan)
        local = (raw[np.isfinite(raw).all(axis=1)] - self.frame.origin) @ self.frame.axes
        uv = (local[:, :2] - [stone['x_mm'], stone['y_mm']]) @ stone_axes(stone['angle_deg'])
        dims = np.array([stone['length_mm'], stone['width_mm']])
        in_slot = np.all(np.abs(uv) <= dims / 2 + self.joint, axis=1)
        if np.any(in_slot & ~self.brick_points(local, measurement) & (local[:, 2] > reference.ground + 12)):
            raise ValueError('depth shows an obstruction in the corrected slot')
        guarded_descent = self.target.get('guarded_descent_mm', 0)
        carry_z = max(pick.z + FIRST_TOUCH_ABOVE_PRESSED + 150, place.z + max(150, guarded_descent))
        target = {**self.target, 'pick': pick, 'place': place, 'carry_z': carry_z, 'layer': 0}
        problems = check_plan([target], self.box, Recipe())
        if problems:
            raise ValueError('; '.join(problems))
        return target

    @staticmethod
    def brick_points(local, measurement):
        uv = (local[:, :2] - measurement['center_xy_bed_mm']) @ stone_axes(measurement['yaw_bed_deg'])
        return (np.all(np.abs(uv) <= np.asarray(measurement['size_mm']) / 2 + 4, axis=1)
                & (local[:, 2] <= measurement['top_bed_mm'] + 8))

    def camera_room(self, scan, pose, yaw, top_z, lifted=None, *, camera_center_xy=None):
        # Clearance before a correction still uses every raw return as a possible obstruction.
        points = raw_depth(scan)
        points = points[np.isfinite(points).all(axis=1)]
        xy = camera_center_xy
        if xy is None:
            xy = stack.camera_xy([pose.x, pose.y], yaw, scan.cam_in_tool)
        uv = (points[:, :2] - xy) @ stone_axes(yaw)
        under = np.all((uv >= -40) & (uv < 40), axis=1)
        if lifted is not None:
            under &= ~self.brick_points((points - self.frame.origin) @ self.frame.axes, lifted)
        bins = ((uv[under] + 40) * (3 / 80)).astype(int)
        return (bool(np.all(np.bincount(bins[:, 0] * 3 + bins[:, 1], minlength=9)))
                and float(points[under, 2].max()) <= top_z - self.settings['camera_room_mm'])


def main(argv=None):
    from .run2 import command
    return command(argv, planning_only=True)


if __name__ == '__main__':
    raise SystemExit(main())
