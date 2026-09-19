"""Memory-map diagrams: ASCII (rows = buffers, x = op index) and SVG (x = time, y = address)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from .liveness import Buffer, Plan


def _rows(buffers: list[Buffer], plan: Plan) -> list[Buffer]:
    return sorted(buffers, key=lambda b: (plan.offsets[b.name], b.first_use, b.name))


def render_ascii(buffers: list[Buffer], plan: Plan, width: int = 80) -> str:
    if not buffers:
        return f"(empty plan, peak={plan.peak})"
    t_max = max(b.last_use for b in buffers) + 1
    name_w = max(len(b.name) for b in buffers)
    addr_w = len(str(plan.peak))
    prefix_w = name_w + 2 * addr_w + 5  # "name  off-end |"
    cols = max(1, min(width - prefix_w - 1, t_max))
    col = lambda t: min(cols - 1, t * cols // t_max)  # noqa: E731
    lines = [f"peak={plan.peak} align={plan.alignment} ops=0..{t_max - 1}"]
    lines.append(" " * prefix_w + "".join(str(t % 10) if col(t) == c else "" for c in range(cols) for t in [c * t_max // cols]))
    for b in _rows(buffers, plan):
        off = plan.offsets[b.name]
        bar = ["."] * cols
        for c in range(col(b.first_use), col(b.last_use) + 1):
            bar[c] = "#"
        lines.append(f"{b.name:<{name_w}}  {off:>{addr_w}}-{off + b.size:<{addr_w}} |{''.join(bar)}|")
    return "\n".join(lines)


def render_svg(buffers: list[Buffer], plan: Plan, width: int = 800, height: int = 400) -> str:
    m = 40  # margin for axes/labels
    t_max = max((b.last_use for b in buffers), default=0) + 1
    peak = max(plan.peak, 1)
    sx = (width - 2 * m) / t_max
    sy = (height - 2 * m) / peak
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width), height=str(height), viewBox=f"0 0 {width} {height}")
    ET.SubElement(svg, "rect", x=str(m), y=str(m), width=str(width - 2 * m), height=str(height - 2 * m), fill="none", stroke="#000")
    ET.SubElement(svg, "text", x=str(width // 2), y=str(height - 8), attrib={"text-anchor": "middle", "font-size": "12"}).text = "op index"
    ET.SubElement(svg, "text", x="12", y=str(height // 2), attrib={"text-anchor": "middle", "font-size": "12", "transform": f"rotate(-90 12 {height // 2})"}).text = f"address (peak {plan.peak} B)"
    for i, b in enumerate(_rows(buffers, plan)):
        x = m + b.first_use * sx
        w = (b.last_use - b.first_use + 1) * sx
        y = height - m - (plan.offsets[b.name] + b.size) * sy
        h = max(1.0, b.size * sy)
        hue = (i * 47) % 360
        ET.SubElement(svg, "rect", x=f"{x:.1f}", y=f"{y:.1f}", width=f"{w:.1f}", height=f"{h:.1f}", fill=f"hsl({hue},60%,70%)", stroke="#333", attrib={"stroke-width": "0.5"})
        t = ET.SubElement(svg, "text", x=f"{x + 2:.1f}", y=f"{y + min(h, 12):.1f}", attrib={"font-size": "10"})
        t.text = f"{b.name} {b.size}B@{plan.offsets[b.name]}"
    return ET.tostring(svg, encoding="unicode")
