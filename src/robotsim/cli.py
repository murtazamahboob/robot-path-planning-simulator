"""Command-line interface: robotsim plan|simulate|bench|map."""

from __future__ import annotations

import argparse
import json
import sys

from .grid import SCENARIOS
from .planners import astar, dijkstra, rrt
from .render import ascii_map, svg_map
from .sim import PLANNERS, benchmark, run_scenario


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--scenario", default="warehouse",
                   choices=sorted(SCENARIOS), help="bundled scenario")
    p.add_argument("--planner", default="astar",
                   choices=sorted(PLANNERS), help="path planner")
    p.add_argument("--seed", type=int, default=1, help="random seed")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="robotsim",
        description="Robot path-planning & SLAM simulator (offline).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="plan a path and print the map")
    _add_common(p_plan)

    p_sim = sub.add_parser("simulate", help="plan + drive + SLAM, print report")
    _add_common(p_sim)
    p_sim.add_argument("--odom-noise", type=float, default=0.15,
                       help="odometry noise sigma, in cells")
    p_sim.add_argument("--dynamic-obstacle", action="store_true",
                       help="drop an obstacle mid-mission to force a replan")

    p_bench = sub.add_parser("bench", help="run the full benchmark as JSON")
    p_bench.add_argument("--seed", type=int, default=1)

    p_map = sub.add_parser("map", help="write an SVG map of the planned path")
    _add_common(p_map)
    p_map.add_argument("--out", default="map.svg", help="output SVG path")

    args = parser.parse_args(argv)

    if args.command == "bench":
        print(json.dumps(benchmark(seed=args.seed), indent=2))
        return 0

    if args.command == "simulate":
        report = run_scenario(args.scenario, args.planner, seed=args.seed,
                              odom_noise=args.odom_noise,
                              dynamic_obstacle=args.dynamic_obstacle)
        print(json.dumps(report, indent=2))
        return 0 if report["found"] else 1

    grid, start, goal = SCENARIOS[args.scenario]()
    if args.planner == "rrt":
        result = rrt(grid, start, goal, seed=args.seed)
    elif args.planner == "dijkstra":
        result = dijkstra(grid, start, goal)
    else:
        result = astar(grid, start, goal)
    if not result.found:
        print(f"no path found ({args.scenario}, {args.planner})",
              file=sys.stderr)
        return 1

    if args.command == "plan":
        print(ascii_map(grid, result.path, start, goal))
        print(f"\n{args.planner}: cost {result.cost:.2f}, "
              f"expanded {result.expanded}, cells {len(result.path)}")
        return 0

    if args.command == "map":
        svg = svg_map(grid, result.path, start, goal,
                      title=f"{args.scenario} — {args.planner}")
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(svg)
        print(f"wrote {args.out} ({len(svg)} bytes)")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
