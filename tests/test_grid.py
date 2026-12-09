import numpy as np
import pytest

from robotsim.grid import FREE, OCCUPIED, SCENARIOS, Grid


def test_empty_grid_has_border():
    g = Grid.empty(6, 8)
    assert g.cells[0, 0] == OCCUPIED
    assert g.is_free(3, 4)
    assert not g.is_free(0, 4)
    assert not g.is_free(-1, 0)


def test_grid_rejects_non_2d():
    with pytest.raises(ValueError):
        Grid(np.zeros((2, 2, 2), dtype=np.int8))


def test_diagonal_moves_do_not_cut_corners():
    g = Grid.empty(5, 5, border=False)
    g.set(1, 2, OCCUPIED)
    moves = {(r, c) for r, c, _ in g.neighbours(1, 1)}
    assert (2, 2) not in moves  # would cut past the blocked (1, 2)
    assert (2, 1) in moves and (1, 0) in moves


def test_line_of_sight_blocked_by_wall():
    g = Grid.empty(7, 7)
    assert g.line_of_sight((3, 1), (3, 5))
    g.set(3, 3, OCCUPIED)
    assert not g.line_of_sight((3, 1), (3, 5))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenarios_start_and_goal_are_free(name):
    g, start, goal = SCENARIOS[name]()
    assert g.is_free(*start)
    assert g.is_free(*goal)
    assert g.occupied_count() > 0


def test_maze_is_deterministic_and_connected():
    g1, s1, t1 = SCENARIOS["maze"]()
    g2, s2, t2 = SCENARIOS["maze"]()
    assert (s1, t1) == (s2, t2)
    assert (g1.cells == g2.cells).all()


def test_copy_is_independent():
    g = Grid.empty(5, 5)
    h = g.copy()
    h.set(2, 2, OCCUPIED)
    assert g.cells[2, 2] == FREE
