import math

import numpy as np

from robotsim.grid import OCCUPIED, SCENARIOS, Grid
from robotsim.planners import astar
from robotsim.slam import UNKNOWN, cast_ray, lidar_scan, map_iou, run_slam


def test_cast_ray_hits_wall():
    g = Grid.empty(11, 11)
    hit, dist = cast_ray(g, (5, 5), 0.0)  # pointing +col, wall at col 10
    assert hit == (5, 10)
    assert 4.5 <= dist <= 5.5


def test_cast_ray_no_hit_within_range():
    g = Grid.empty(31, 31)
    hit, dist = cast_ray(g, (15, 15), 0.0, max_range=5.0)
    assert hit is None and dist == 5.0


def test_lidar_scan_beam_count_and_angles():
    g = Grid.empty(11, 11)
    scan = lidar_scan(g, (5, 5), n_beams=36)
    assert len(scan) == 36
    assert scan[0][0] == 0.0
    assert abs(scan[9][0] - math.pi / 2) < 1e-9


def test_perfect_odometry_builds_perfect_observed_map():
    g, s, t = SCENARIOS["warehouse"]()
    path = astar(g, s, t).path
    run = run_slam(g, path, seed=1, odom_noise=0.0)
    scores = map_iou(run.built_map, g)
    assert scores["observed"] > 100
    assert scores["accuracy"] == 1.0
    assert scores["occupied_iou"] == 1.0


def test_noisy_odometry_still_maps_reasonably():
    g, s, t = SCENARIOS["office"]()
    path = astar(g, s, t).path
    run = run_slam(g, path, seed=1, odom_noise=0.15)
    scores = map_iou(run.built_map, g)
    assert scores["accuracy"] > 0.75
    assert scores["occupied_iou"] > 0.4


def test_loop_closure_fires_on_round_trip_and_reports_drift():
    g, s, t = SCENARIOS["office"]()
    there = astar(g, s, t).path
    back = astar(g, t, s).path
    run = run_slam(g, there + back[1:], seed=1, odom_noise=0.15)
    assert run.loop_closures >= 1
    assert run.drift_before_closure > 0.0


def test_no_loop_closure_without_revisit():
    g, s, t = SCENARIOS["warehouse"]()
    path = astar(g, s, t).path
    run = run_slam(g, path, seed=1, odom_noise=0.15)
    assert run.loop_closures == 0


def test_slam_is_deterministic_for_a_seed():
    g, s, t = SCENARIOS["maze"]()
    path = astar(g, s, t).path
    r1 = run_slam(g, path, seed=7)
    r2 = run_slam(g, path, seed=7)
    assert (r1.built_map == r2.built_map).all()
    assert r1.estimated_path == r2.estimated_path


def test_map_iou_empty_map():
    g, _, _ = SCENARIOS["warehouse"]()
    built = np.full(g.cells.shape, UNKNOWN, dtype=np.int8)
    scores = map_iou(built, g)
    assert scores == {"observed": 0, "accuracy": 0.0, "occupied_iou": 0.0}


def test_built_map_marks_walls_occupied():
    g = Grid.empty(11, 11)
    run = run_slam(g, [(5, 5), (5, 6)], seed=0, odom_noise=0.0)
    assert run.built_map[5, 10] == OCCUPIED  # border wall seen by lidar
