"""Simulated 2D lidar (ray casting) and occupancy-grid SLAM.

The robot drives a planned path on the true grid. Odometry is noisy, so
the estimated pose drifts; each lidar scan is integrated into a built map
at the *estimated* pose, exactly like a real SLAM front-end. When the
robot revisits a previously visited cell, a loop closure snaps the
estimated pose back to the true pose and the accumulated drift is
reported. Map quality is scored against ground truth with IoU over the
cells the robot has actually observed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .grid import FREE, OCCUPIED, Grid

UNKNOWN = -1


def cast_ray(grid: Grid, pose, angle_rad: float, max_range: float = 12.0,
             step: float = 0.25):
    """March a ray from pose (r, c) at angle; return (hit_cell, distance)
    where hit_cell is the first occupied cell, or (None, max_range)."""
    r, c = float(pose[0]), float(pose[1])
    dr, dc = math.sin(angle_rad), math.cos(angle_rad)
    d = step
    while d <= max_range:
        cell = (int(round(r + dr * d)), int(round(c + dc * d)))
        if not grid.in_bounds(*cell):
            return None, max_range
        if grid.cells[cell] == OCCUPIED:
            return cell, d
        d += step
    return None, max_range


def lidar_scan(grid: Grid, pose, n_beams: int = 36, max_range: float = 12.0):
    """Full 360° scan. Returns list of (angle, hit_cell_or_None, dist)."""
    out = []
    for i in range(n_beams):
        ang = 2.0 * math.pi * i / n_beams
        hit, dist = cast_ray(grid, pose, ang, max_range)
        out.append((ang, hit, dist))
    return out


@dataclass
class SlamRun:
    built_map: np.ndarray          # UNKNOWN/FREE/OCCUPIED per cell
    true_path: list
    estimated_path: list
    drift_before_closure: float = 0.0
    loop_closures: int = 0
    scans: int = 0
    observations: dict = field(default_factory=dict)


def _integrate_scan(built: np.ndarray, est_pose, scan, max_range: float):
    """Mark cells along each beam free, and the hit cell occupied, using
    the estimated pose (this is where odometry drift smears the map)."""
    er, ec = est_pose
    for ang, hit, dist in scan:
        dr, dc = math.sin(ang), math.cos(ang)
        d = 0.5
        while d < dist:
            cell = (int(round(er + dr * d)), int(round(ec + dc * d)))
            if 0 <= cell[0] < built.shape[0] and 0 <= cell[1] < built.shape[1]:
                if built[cell] != OCCUPIED:
                    built[cell] = FREE
            d += 0.5
        if hit is not None:
            cell = (int(round(er + dr * dist)), int(round(ec + dc * dist)))
            if 0 <= cell[0] < built.shape[0] and 0 <= cell[1] < built.shape[1]:
                built[cell] = OCCUPIED


def run_slam(grid: Grid, path: list, seed: int = 0, odom_noise: float = 0.15,
             n_beams: int = 36, max_range: float = 12.0,
             loop_closure: bool = True) -> SlamRun:
    """Drive `path` on the true grid with noisy odometry.

    Odometry model: each step's reported motion is the true motion plus
    Gaussian noise (sigma = odom_noise cells), so drift accumulates.
    Loop closure: when the true pose returns to a cell visited at least
    20 steps earlier, the estimate is corrected to the true pose."""
    rng = np.random.default_rng(seed)
    built = np.full(grid.cells.shape, UNKNOWN, dtype=np.int8)
    est = (float(path[0][0]), float(path[0][1]))
    run = SlamRun(built_map=built, true_path=list(path),
                  estimated_path=[(round(est[0]), round(est[1]))])
    visited = {path[0]: 0}
    for i in range(1, len(path)):
        true_prev, true_cur = path[i - 1], path[i]
        motion = (true_cur[0] - true_prev[0], true_cur[1] - true_prev[1])
        noise = rng.normal(0.0, odom_noise, size=2)
        est = (est[0] + motion[0] + noise[0], est[1] + motion[1] + noise[1])
        est_cell = (int(round(est[0])), int(round(est[1])))
        if loop_closure and true_cur in visited and i - visited[true_cur] >= 20:
            drift = math.hypot(est[0] - true_cur[0], est[1] - true_cur[1])
            run.drift_before_closure = max(run.drift_before_closure, drift)
            run.loop_closures += 1
            est = (float(true_cur[0]), float(true_cur[1]))
            est_cell = true_cur
        visited.setdefault(true_cur, i)
        run.estimated_path.append(est_cell)
        scan = lidar_scan(grid, true_cur, n_beams, max_range)
        _integrate_scan(built, est, scan, max_range)
        run.scans += 1
    return run


def map_iou(built: np.ndarray, truth: Grid) -> dict:
    """Score the built map against ground truth over observed cells."""
    observed = built != UNKNOWN
    n_obs = int(observed.sum())
    if n_obs == 0:
        return {"observed": 0, "accuracy": 0.0, "occupied_iou": 0.0}
    correct = int((built[observed] == truth.cells[observed]).sum())
    b_occ = (built == OCCUPIED) & observed
    t_occ = (truth.cells == OCCUPIED) & observed
    inter = int((b_occ & t_occ).sum())
    union = int((b_occ | t_occ).sum())
    return {
        "observed": n_obs,
        "accuracy": correct / n_obs,
        "occupied_iou": inter / union if union else 1.0,
    }
