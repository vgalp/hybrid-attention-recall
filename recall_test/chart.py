"""A plain SVG line chart of accuracy by text length, one line per model. Standard library only."""

from __future__ import annotations

from html import escape

COLOURS = ("#2563eb", "#9ca3af", "#16a34a", "#dc2626", "#7c3aed", "#d97706")


def svg_chart(summary: dict[str, dict[int, tuple[int, int]]], title: str = "Exact recall by text length") -> str:
    lengths = sorted({n for cells in summary.values() for n in cells})
    if not lengths:
        raise ValueError("no results to chart")
    w, h, left, right, y0, bottom = 760, 420, 70, 170, 70, 360
    span = max(1, len(lengths) - 1)

    def x(i: int) -> float:
        return left + i * (w - left - right) / span

    def y(share: float) -> float:
        return bottom - share * (bottom - y0)

    parts = [(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' font-family='sans-serif' "
              f"font-size='13' role='img' aria-label='{escape(title)}'>"),
             f"<rect width='{w}' height='{h}' fill='white'/>",
             f"<text x='{left}' y='34' font-size='16' font-weight='600'>{escape(title)}</text>"]
    for pct in (0, 25, 50, 75, 100):
        parts.append(f"<line x1='{left}' x2='{w - right}' y1='{y(pct / 100)}' y2='{y(pct / 100)}' stroke='#e5e7eb'/>")
        parts.append(f"<text x='{left - 10}' y='{y(pct / 100) + 4}' text-anchor='end' fill='#6b7280'>{pct}%</text>")
    for i, n in enumerate(lengths):
        parts.append(f"<text x='{x(i)}' y='{bottom + 22}' text-anchor='middle' fill='#6b7280'>~{n:,} tokens</text>")
    for k, (model, cells) in enumerate(summary.items()):
        colour = COLOURS[k % len(COLOURS)]
        points = [(x(i), y(cells[n][0] / cells[n][1])) for i, n in enumerate(lengths) if n in cells]
        if len(points) > 1:
            parts.append(f"<polyline fill='none' stroke='{colour}' stroke-width='2.5' points='"
                         + " ".join(f"{a:.1f},{b:.1f}" for a, b in points) + "'/>")
        for a, b in points:
            parts.append(f"<circle cx='{a:.1f}' cy='{b:.1f}' r='4' fill='{colour}'/>")
        if points:
            a, b = points[-1]
            parts.append(f"<text x='{a + 10:.1f}' y='{b + 4:.1f}' fill='{colour}' font-weight='600'>"
                         f"{escape(model)}</text>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
