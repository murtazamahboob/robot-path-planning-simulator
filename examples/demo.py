"""Demo: plan, drive and map all three scenarios, then benchmark.

Run from the project root:  python examples/demo.py
Writes outputs/demo_report.json and outputs/warehouse_astar.svg.
Everything is seeded, so the numbers are identical on every run.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from robotsim.grid import SCENARIOS
from robotsim.planners import astar
from robotsim.render import ascii_map, svg_map
from robotsim.sim import benchmark, run_scenario


def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    grid, start, goal = SCENARIOS["warehouse"]()
    result = astar(grid, start, goal)
    print("Warehouse — A* path (S start, G goal, * path, # shelf):\n")
    print(ascii_map(grid, result.path, start, goal))
    print(f"\ncost {result.cost:.2f}, expanded {result.expanded} nodes\n")

    for name in SCENARIOS:
        report = run_scenario(name, "astar", seed=1)
        slam = report["slam"]
        print(
            f"{name:10s} cost {report['path_cost']:6.2f}  "
            f"map accuracy {slam['map_accuracy']:.3f}  "
            f"occupied IoU {slam['occupied_iou']:.3f}  "
            f"loop closures {slam['loop_closures']}  "
            f"max drift {slam['max_drift_before_closure']:.2f} cells"
        )

    dyn = run_scenario("warehouse", "astar", seed=1, dynamic_obstacle=True)
    print(f"\ndynamic obstacle: blocked events {dyn['blocked_events']}, "
          f"replans {dyn['replans']}, still reached goal: {dyn['found']}")

    bench = benchmark(seed=1)
    with open(os.path.join(out_dir, "demo_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(bench, fh, indent=2)
    with open(os.path.join(out_dir, "warehouse_astar.svg"), "w",
              encoding="utf-8") as fh:
        fh.write(svg_map(grid, result.path, start, goal,
                         title="warehouse — A*"))
    print("\nwrote outputs/demo_report.json and outputs/warehouse_astar.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
