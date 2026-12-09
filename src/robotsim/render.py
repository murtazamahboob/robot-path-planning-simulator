"""ASCII and SVG rendering of grids, paths and built maps."""

from __future__ import annotations

import numpy as np

from .grid import OCCUPIED, Grid
from .slam import UNKNOWN


def ascii_map(grid: Grid, path=None, start=None, goal=None,
              built: np.ndarray | None = None) -> str:
    """Render a grid as text. '#' wall, '.' free, '*' path, 'S' start,
    'G' goal. With `built` (a SLAM map), '?' marks unobserved cells and
    'x' marks cells the built map disagrees with ground truth on."""
    path_set = set(path) if path else set()
    lines = []
    for r in range(grid.rows):
        row = []
        for c in range(grid.cols):
            cell = (r, c)
            if cell == start:
                row.append("S")
            elif cell == goal:
                row.append("G")
            elif cell in path_set:
                row.append("*")
            elif built is not None and built[cell] == UNKNOWN:
                row.append("?")
            elif built is not None and built[cell] != grid.cells[cell]:
                row.append("x")
            elif grid.cells[cell] == OCCUPIED:
                row.append("#")
            else:
                row.append(".")
        lines.append("".join(row))
    return "\n".join(lines)


def svg_map(grid: Grid, path=None, start=None, goal=None,
            cell_px: int = 14, title: str = "robotsim map") -> str:
    """Render a grid + path as a standalone SVG string."""
    w, h = grid.cols * cell_px, grid.rows * cell_px
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{title}">',
        f"<title>{title}</title>",
        f'<rect width="{w}" height="{h}" fill="#0b1020"/>',
    ]
    for r in range(grid.rows):
        for c in range(grid.cols):
            if grid.cells[r, c] == OCCUPIED:
                parts.append(
                    f'<rect x="{c * cell_px}" y="{r * cell_px}" '
                    f'width="{cell_px}" height="{cell_px}" fill="#3b4a6b"/>'
                )
    if path:
        pts = " ".join(
            f"{c * cell_px + cell_px / 2:.1f},{r * cell_px + cell_px / 2:.1f}"
            for r, c in path
        )
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="#ffd166" '
            f'stroke-width="3" stroke-linejoin="round"/>'
        )
    for cell, colour, label in ((start, "#2ee66b", "S"), (goal, "#ff5d5d", "G")):
        if cell is not None:
            r, c = cell
            parts.append(
                f'<circle cx="{c * cell_px + cell_px / 2:.1f}" '
                f'cy="{r * cell_px + cell_px / 2:.1f}" r="{cell_px * 0.42:.1f}" '
                f'fill="{colour}"/>'
                f'<text x="{c * cell_px + cell_px / 2:.1f}" '
                f'y="{r * cell_px + cell_px * 0.72:.1f}" font-size="{cell_px * 0.7:.0f}" '
                f'text-anchor="middle" fill="#0b1020" font-weight="bold">{label}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)
