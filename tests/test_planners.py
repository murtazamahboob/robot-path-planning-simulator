import math

import pytest

from robotsim.grid import OCCUPIED, SCENARIOS, Grid
from robotsim.planners import (astar, dijkstra, path_cost, rrt,
                               run_with_replanning, shortcut_smooth)

NAMES = sorted(SCENARIOS)


@pytest.mark.parametrize("name", NAMES)
def test_astar_matches_dijkstra_cost(name):
    g, s, t = SCENARIOS[name]()
    a, d = astar(g, s, t), dijkstra(g, s, t)
    assert a.found and d.found
    assert a.cost == pytest.approx(d.cost)
    assert a.expanded < d.expanded  # heuristic actually helps


@pytest.mark.parametrize("name", NAMES)
def test_astar_path_is_collision_free(name):
    g, s, t = SCENARIOS[name]()
    a = astar(g, s, t)
    assert a.path[0] == s and a.path[-1] == t
    assert g.path_is_collision_free(a.path)
    assert path_cost(a.path) == pytest.approx(a.cost)


def test_no_path_when_goal_walled_off():
    g = Grid.empty(7, 7)
    for r in range(1, 6):
        g.set(r, 3, OCCUPIED)
    assert not astar(g, (3, 1), (3, 5)).found
    assert not dijkstra(g, (3, 1), (3, 5)).found


def test_blocked_start_or_goal_returns_no_path():
    g, s, t = SCENARIOS["warehouse"]()
    assert not astar(g, (0, 0), t).found
    assert not astar(g, s, (0, 0)).found


@pytest.mark.parametrize("name", NAMES)
def test_rrt_finds_collision_free_path(name):
    g, s, t = SCENARIOS[name]()
    r = rrt(g, s, t, seed=3)
    assert r.found
    assert g.path_is_collision_free(r.path)
    assert r.cost >= astar(g, s, t).cost - 1e-9  # never beats optimal


def test_rrt_is_deterministic_for_a_seed():
    g, s, t = SCENARIOS["office"]()
    r1 = rrt(g, s, t, seed=5)
    r2 = rrt(g, s, t, seed=5)
    assert r1.path == r2.path


def test_shortcut_smooth_never_increases_cost():
    g, s, t = SCENARIOS["warehouse"]()
    r = rrt(g, s, t, seed=3)
    smoothed = shortcut_smooth(g, r.path)
    assert g.path_is_collision_free(smoothed)
    assert path_cost(smoothed) <= path_cost(r.path) + 1e-9


def test_replanning_recovers_from_dynamic_obstacle():
    g, s, t = SCENARIOS["warehouse"]()
    probe = astar(g, s, t)
    mid = probe.path[len(probe.path) // 2]
    mission = run_with_replanning(g, s, t, {5: [mid]})
    assert mission.result.found
    assert mission.result.replans == 1
    assert len(mission.blocked_events) == 1
    assert mission.trajectory[-1] == t


def test_replanning_ignores_off_path_obstacle():
    g, s, t = SCENARIOS["office"]()
    probe = astar(g, s, t)
    off_path = next((r, c) for r in range(g.rows) for c in range(g.cols)
                    if g.is_free(r, c) and (r, c) not in probe.path)
    mission = run_with_replanning(g, s, t, {5: [off_path]})
    assert mission.result.found
    assert mission.result.replans == 0


def test_replanning_reports_failure_when_goal_sealed():
    g, s, t = SCENARIOS["warehouse"]()
    walls = [(t[0] + dr, t[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
             if (dr, dc) != (0, 0)]
    mission = run_with_replanning(g, s, t, {3: walls})
    assert not mission.result.found
    assert mission.result.cost == math.inf
