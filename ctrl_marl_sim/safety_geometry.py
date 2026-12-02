from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

Point = Tuple[float, float]
Polygon = Tuple[Point, ...]

# Convex hull of the SDF collision projections:
# base box x=[-0.1965, 0.0685], y=[-0.1325, 0.1325];
# wheel projections extend y to +/-0.153 m. Other collision bodies lie inside.
ROBOT_COLLISION_FOOTPRINT: Polygon = (
    (-0.1965, -0.1325),
    (-0.0330, -0.1530),
    (0.0330, -0.1530),
    (0.0685, -0.1325),
    (0.0685, 0.1325),
    (0.0330, 0.1530),
    (-0.0330, 0.1530),
    (-0.1965, 0.1325),
)
STATIC_CELL_HALF_SIZE_M = 0.235
WORLD_INNER_HALF_EXTENT_M = 5.0
DYNAMIC_WORKER_RADIUS_M = 0.20


def transform_polygon(polygon: Sequence[Point], x: float, y: float, yaw: float) -> Polygon:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return tuple(
        (x + cosine * px - sine * py, y + sine * px + cosine * py)
        for px, py in polygon
    )


def box_polygon(cx: float, cy: float, half_x: float, half_y: float) -> Polygon:
    return (
        (cx - half_x, cy - half_y),
        (cx + half_x, cy - half_y),
        (cx + half_x, cy + half_y),
        (cx - half_x, cy + half_y),
    )


def circle_polygon(cx: float, cy: float, radius: float, count: int = 32) -> Polygon:
    return tuple(
        (
            cx + radius * math.cos(2.0 * math.pi * i / count),
            cy + radius * math.sin(2.0 * math.pi * i / count),
        )
        for i in range(count)
    )


def _edges(polygon: Sequence[Point]) -> Iterable[Tuple[Point, Point]]:
    for index, left in enumerate(polygon):
        yield left, polygon[(index + 1) % len(polygon)]


def _point_segment_distance(point: Point, left: Point, right: Point) -> float:
    vx, vy = right[0] - left[0], right[1] - left[1]
    wx, wy = point[0] - left[0], point[1] - left[1]
    length2 = vx * vx + vy * vy
    if length2 <= 1e-18:
        return math.hypot(wx, wy)
    ratio = max(0.0, min(1.0, (wx * vx + wy * vy) / length2))
    return math.hypot(point[0] - (left[0] + ratio * vx), point[1] - (left[1] + ratio * vy))


def _axes(polygon: Sequence[Point]) -> Iterable[Point]:
    for left, right in _edges(polygon):
        dx, dy = right[0] - left[0], right[1] - left[1]
        length = math.hypot(dx, dy)
        if length > 1e-12:
            yield (-dy / length, dx / length)


def _projection(polygon: Sequence[Point], axis: Point) -> Tuple[float, float]:
    values = [x * axis[0] + y * axis[1] for x, y in polygon]
    return min(values), max(values)


def signed_polygon_distance(left: Sequence[Point], right: Sequence[Point]) -> float:
    """Exact Euclidean separation for disjoint convex polygons.

    For intersecting convex polygons the negative value is the minimum
    separating-axis translation depth. Zero denotes tangency.
    """
    overlaps = []
    separated = False
    for axis in list(_axes(left)) + list(_axes(right)):
        left_min, left_max = _projection(left, axis)
        right_min, right_max = _projection(right, axis)
        overlap = min(left_max, right_max) - max(left_min, right_min)
        overlaps.append(overlap)
        if overlap < 0:
            separated = True
    if not separated:
        return -max(0.0, min(overlaps, default=0.0))
    return min(
        _point_segment_distance(point, edge_left, edge_right)
        for polygon_a, polygon_b in ((left, right), (right, left))
        for point in polygon_a
        for edge_left, edge_right in _edges(polygon_b)
    )


def signed_boundary_clearance(robot: Sequence[Point], half_extent: float = WORLD_INNER_HALF_EXTENT_M) -> float:
    return min(
        min(x + half_extent for x, _ in robot),
        min(half_extent - x for x, _ in robot),
        min(y + half_extent for _, y in robot),
        min(half_extent - y for _, y in robot),
    )


def minimum_static_clearance(
    x: float,
    y: float,
    yaw: float,
    static_centers: Iterable[Point],
) -> float:
    robot = transform_polygon(ROBOT_COLLISION_FOOTPRINT, x, y, yaw)
    clearance = signed_boundary_clearance(robot)
    for ox, oy in static_centers:
        obstacle = box_polygon(ox, oy, STATIC_CELL_HALF_SIZE_M, STATIC_CELL_HALF_SIZE_M)
        clearance = min(clearance, signed_polygon_distance(robot, obstacle))
    return clearance


def minimum_dynamic_clearance(
    x: float,
    y: float,
    yaw: float,
    dynamic_centers: Iterable[Point],
) -> float:
    robot = transform_polygon(ROBOT_COLLISION_FOOTPRINT, x, y, yaw)
    clearance = float("inf")
    for ox, oy in dynamic_centers:
        clearance = min(
            clearance,
            signed_polygon_distance(
                robot, circle_polygon(ox, oy, DYNAMIC_WORKER_RADIUS_M)
            ),
        )
    return clearance


def minimum_robot_clearance(
    robot_index: int,
    states: Sequence[Tuple[float, float, float]],
    candidate: Tuple[float, float, float],
) -> float:
    moving = transform_polygon(ROBOT_COLLISION_FOOTPRINT, *candidate)
    clearance = float("inf")
    for index, state in enumerate(states):
        if index == robot_index:
            continue
        fixed = transform_polygon(ROBOT_COLLISION_FOOTPRINT, *state)
        clearance = min(clearance, signed_polygon_distance(moving, fixed))
    return clearance
