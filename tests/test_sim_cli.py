import json

import pytest

from robotsim.cli import main
from robotsim.grid import SCENARIOS
from robotsim.planners import astar
from robotsim.render import ascii_map, svg_map
from robotsim.sim import benchmark, run_scenario


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_run_scenario_succeeds(name):
    report = run_scenario(name, "astar", seed=1)
    assert report["found"]
    assert report["collision_free"]
    assert report["slam"]["observed_cells"] > 100
    assert report["slam"]["map_accuracy"] > 0.6


def test_run_scenario_is_deterministic():
    r1 = run_scenario("maze", "astar", seed=2)
    r2 = run_scenario("maze", "astar", seed=2)
    assert r1 == r2


def test_run_scenario_dynamic_obstacle_replans():
    report = run_scenario("warehouse", "astar", seed=1,
                          dynamic_obstacle=True)
    assert report["found"]
    assert report["replans"] == 1
    assert report["blocked_events"] == 1


def test_run_scenario_rejects_unknown_names():
    with pytest.raises(ValueError):
        run_scenario("moon", "astar")
    with pytest.raises(ValueError):
        run_scenario("warehouse", "teleport")


def test_benchmark_covers_all_combinations():
    bench = benchmark(seed=1)
    assert len(bench["runs"]) == len(SCENARIOS) * 4  # 3 planners + replan
    assert all(r["found"] for r in bench["runs"])
    json.dumps(bench)  # must stay JSON-serialisable


def test_ascii_map_marks_start_goal_and_path():
    g, s, t = SCENARIOS["office"]()
    text = ascii_map(g, astar(g, s, t).path, s, t)
    assert "S" in text and "G" in text and "*" in text and "#" in text


def test_svg_map_is_well_formed():
    g, s, t = SCENARIOS["office"]()
    svg = svg_map(g, astar(g, s, t).path, s, t)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "<polyline" in svg


def test_cli_plan(capsys):
    assert main(["plan", "--scenario", "office"]) == 0
    out = capsys.readouterr().out
    assert "S" in out and "cost" in out


def test_cli_simulate(capsys):
    assert main(["simulate", "--scenario", "maze"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["found"] and report["scenario"] == "maze"


def test_cli_map_writes_svg(tmp_path):
    out = tmp_path / "m.svg"
    assert main(["map", "--scenario", "warehouse", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<svg")
