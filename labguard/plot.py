"""Deterministic SVG chart for generated synthetic data only.

Uses the Python standard library and existing NumPy runtime; no image-decoder
or font-rendering packages are required to reproduce the plot.
"""

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .data import Series
from .metrics import runs


def synthetic_figure(path: Path, series: Series, result: dict, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)

    width, height = 1120, 880
    left, right = 175, 1090
    first_y, panel_height, panel_gap = 110, 125, 19
    palette = ("#2563eb", "#7048c9", "#0f766e", "#b45309")
    idx = np.asarray(result["indices"])
    start, stop = int(idx[0]), int(idx[-1]) + 1

    def xpos(i: float) -> float:
        return left + (i - start) / (stop - start) * (right - left)

    def label(x: float, y: float, phrase: str, attrs: str = "") -> str:
        return f'<text x="{x:.1f}" y="{y:.1f}" {attrs}>{escape(phrase)}</text>'

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">LabGuard held-out synthetic telemetry, seed {seed}</title>',
        '<desc id="desc">Five aligned panels with synthetic telemetry and four model scores; '
        'orange bands represent injected events; dashed horizontal lines represent fixed thresholds.</desc>',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<g font-family="system-ui, sans-serif" fill="#1e293b" font-size="12">',
        label(24, 37, f"LabGuard | held-out synthetic telemetry, seed {seed}", 'font-size="22" font-weight="700"'),
        label(24, 60, "Four model scores: monotonic signed distance from threshold; orange marks injected events.", 'fill="#475569" font-size="13"'),
    ]

    signals = list(result["signals"].items())
    panels = [("Input units", [(series.values[idx, i], palette[i]) for i in range(len(series.columns))], False)]
    for (name, (scores, threshold)), color in zip(signals, palette, strict=True):
        spread = max(float(np.quantile(scores, 0.9)) - threshold, abs(threshold) * 0.05, 1e-8)
        scaled = np.arcsinh((scores - threshold) / spread)
        panels.append((name.replace("_", " ").capitalize(), [(scaled, color)], True))

    for panel, (name, lines, has_threshold) in enumerate(panels):
        y = first_y + panel * (panel_height + panel_gap)
        low = min(float(np.min(values)) for values, _ in lines)
        high = max(float(np.max(values)) for values, _ in lines)
        if has_threshold:
            low, high = min(low, 0.0), max(high, 0.0)
        pad = max((high - low) * 0.06, 1e-6)
        low, high = low - pad, high + pad

        def ypos(v: float) -> float:
            return y + (high - v) / (high - low) * panel_height

        clip_id = f"panel{panel}"
        svg.extend([
            label(15, y + panel_height / 2, name, 'font-weight="600"'),
            f'<defs><clipPath id="{clip_id}"><rect x="{left}" y="{y}" width="{right-left}" height="{panel_height}"/></clipPath></defs>',
            f'<rect x="{left}" y="{y}" width="{right-left}" height="{panel_height}" fill="#f8fafc" stroke="#dbe3ed"/>',
            f'<g clip-path="url(#{clip_id})">',
        ])
        for event_start, event_end in runs(result["labels"]):
            x = xpos(idx[event_start])
            event_right = xpos(idx[event_end - 1] + 1)
            svg.append(f'<rect x="{x:.2f}" y="{y}" width="{max(event_right-x,0.1):.2f}" height="{panel_height}" fill="#f59e0b" opacity="0.18"/>')
        for fraction in (0.0, 0.5, 1.0):
            level = low + (high - low) * fraction
            yy = ypos(level)
            svg.append(f'<line x1="{left}" y1="{yy:.2f}" x2="{right}" y2="{yy:.2f}" stroke="#cbd5e1" stroke-width="0.7"/>')
        if has_threshold:
            zero = ypos(0.0)
            svg.append(f'<line x1="{left}" y1="{zero:.2f}" x2="{right}" y2="{zero:.2f}" stroke="#334155" stroke-dasharray="5 4"/>')
        for values, color in lines:
            pts = " ".join(f"{xpos(i):.2f},{ypos(float(v)):.2f}" for i, v in zip(idx, values, strict=True))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.05" stroke-linejoin="round"/>')
        svg.append("</g>")
        for fraction in (0.0, 0.5, 1.0):
            level = low + (high-low)*fraction
            svg.append(label(left-8, ypos(level)+4, f"{level:.3g}", 'text-anchor="end" fill="#64748b" font-size="11"'))
        if panel == 0:
            for i, name in enumerate(series.columns):
                x = left + 170 * i
                svg.append(f'<line x1="{x}" y1="{y-12}" x2="{x+15}" y2="{y-12}" stroke="{palette[i]}" stroke-width="2"/>')
                svg.append(label(x+20, y-8, name, 'font-size="12"'))
        elif panel == 1:
            svg.append(label(right, y-7, "Dashed = calibration threshold", 'text-anchor="end" fill="#475569" font-size="11"'))

    bottom = first_y + (len(panels) - 1) * (panel_height + panel_gap) + panel_height
    for i in np.linspace(start, stop, 7):
        xx = xpos(i)
        svg.append(f'<line x1="{xx:.2f}" y1="{bottom}" x2="{xx:.2f}" y2="{bottom+4}" stroke="#64748b"/>')
        svg.append(label(xx, bottom+18, str(round(i)), 'text-anchor="middle" fill="#475569" font-size="11"'))
    svg.extend([label((left+right)/2, bottom+35, "Sample index", 'text-anchor="middle"'), "</g>", "</svg>"])
    with path.open("x", encoding="utf-8") as output:
        output.write("\n".join(svg) + "\n")
