"""Robot path-planning & SLAM simulator (offline, NumPy + stdlib).

Occupancy-grid worlds, simulated 2D lidar, A*/Dijkstra/RRT planners with
incremental replanning, and occupancy-grid SLAM with noisy odometry and
loop-closure correction. Everything is deterministic: every source of
randomness takes an explicit seed.
"""

from .grid import FREE, OCCUPIED, SCENARIOS, Grid
from .planners import PlanResult, astar, dijkstra, rrt, run_with_replanning
from .slam import cast_ray, lidar_scan, map_iou, run_slam

__all__ = [
    "FREE",
    "OCCUPIED",
    "SCENARIOS",
    "Grid",
    "PlanResult",
    "astar",
    "dijkstra",
    "rrt",
    "run_with_replanning",
    "cast_ray",
    "lidar_scan",
    "map_iou",
    "run_slam",
]

__version__ = "1.0.0"
