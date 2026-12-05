"""Minimal standard-library SVG charts for the RTL study (no matplotlib here)."""
from html import escape

FONT = 'font-family="Helvetica, Arial, sans-serif"'
SEG_COLORS = dict(load="#4e79a7", accept="#bab0ac", switch="#b07aa1", compute="#59a14f",
                  out_stall="#e15759", in_stall="#ff9da7", gap="#d4d4d4")


def _text(x, y, s, size=12, anchor="middle", weight="normal", fill="#222", rotate=None):
    rot = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{fill}" {FONT}{rot}>{escape(str(s))}</text>')


def _ratio_color(v):
    """Green when adaptive is faster (v > 1), orange when fixed is faster."""
    if abs(v - 1) < 0.005:
        return "#e6e6e6"
    t = min(abs(v - 1) / 0.6, 1.0)
    lo, hi = ((230, 245, 230), (26, 133, 66)) if v > 1 else ((253, 236, 220), (204, 85, 0))
    return "#%02x%02x%02x" % tuple(round(a + (b - a) * t) for a, b in zip(lo, hi))


def heatmaps(path, title, panels, xs, ys, xlabel, ylabel, note):
    """panels: list of (panel title, {(x, y): (ratio, label)})."""
    cw, ch, left, top = 74, 40, 80, 70
    pw = cw * len(xs)
    width = left + len(panels) * (pw + 60) + 20
    height = top + ch * len(ys) + 110
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">', f'<rect width="100%" height="100%" fill="white"/>',
           _text(width / 2, 24, title, 16, weight="bold")]
    for pi, (ptitle, cells) in enumerate(panels):
        x0 = left + pi * (pw + 60)
        out.append(_text(x0 + pw / 2, top - 22, ptitle, 13, weight="bold"))
        for yi, yv in enumerate(reversed(ys)):
            y = top + yi * ch
            if pi == 0:
                out.append(_text(x0 - 10, y + ch / 2 + 4, f"{yv:g}", 11, anchor="end"))
            for xi, xv in enumerate(xs):
                x = x0 + xi * cw
                ratio, label = cells[(xv, yv)]
                out.append(f'<rect x="{x}" y="{y}" width="{cw - 2}" height="{ch - 2}" '
                           f'fill="{_ratio_color(ratio)}"/>')
                fill = "white" if abs(ratio - 1) > 0.35 else "#222"
                out.append(_text(x + cw / 2 - 1, y + 16, f"{ratio:.2f}×", 12, weight="bold", fill=fill))
                out.append(_text(x + cw / 2 - 1, y + 31, label, 10, fill=fill))
        for xi, xv in enumerate(xs):
            out.append(_text(x0 + xi * cw + cw / 2, top + ch * len(ys) + 16, f"{xv:g}", 11))
        out.append(_text(x0 + pw / 2, top + ch * len(ys) + 36, xlabel, 12))
    out.append(_text(22, top + ch * len(ys) / 2, ylabel, 12, rotate=-90))
    for i, line in enumerate(note):
        out.append(_text(left, top + ch * len(ys) + 62 + 16 * i, line, 11, anchor="start", fill="#444"))
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def stacked_bars(path, title, groups, segments, ylabel, note=()):
    """groups: list of (group title, [(bar label, {segment: value})])."""
    bw, gap, left, top, plot_h = 46, 14, 70, 60, 300
    nbars = sum(len(b) for _, b in groups)
    width = left + nbars * (bw + gap) + len(groups) * 40 + 160
    height = top + plot_h + 130 + 16 * len(note)
    vmax = max(sum(v.values()) for _, bars in groups for _, v in bars)
    vmax = (int(vmax / 20) + 1) * 20
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">', f'<rect width="100%" height="100%" fill="white"/>',
           _text(width / 2, 24, title, 16, weight="bold")]
    for t in range(0, vmax + 1, max(20, vmax // 8 // 10 * 10)):
        y = top + plot_h - plot_h * t / vmax
        out.append(f'<line x1="{left}" x2="{width - 150}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eee"/>')
        out.append(_text(left - 6, y + 4, t, 10, anchor="end"))
    out.append(_text(18, top + plot_h / 2, ylabel, 12, rotate=-90))
    x = left + 10
    for gtitle, bars in groups:
        gx = x
        for label, vals in bars:
            y = top + plot_h
            for seg in segments:
                v = vals.get(seg, 0)
                if v:
                    h = plot_h * v / vmax
                    y -= h
                    out.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{h:.1f}" '
                               f'fill="{SEG_COLORS[seg]}"/>')
            out.append(_text(x + bw / 2, y - 4, sum(vals.values()), 10, weight="bold"))
            out.append(_text(x + bw / 2, top + plot_h + 14, label, 10, rotate=None))
            x += bw + gap
        out.append(_text((gx + x - gap) / 2, top + plot_h + 34, gtitle, 12, weight="bold"))
        x += 40
    ly = top + 10
    for seg in segments:
        out.append(f'<rect x="{width - 140}" y="{ly - 10}" width="12" height="12" fill="{SEG_COLORS[seg]}"/>')
        out.append(_text(width - 122, ly, seg.replace("_", " "), 11, anchor="start"))
        ly += 18
    for i, line in enumerate(note):
        out.append(_text(left, top + plot_h + 60 + 16 * i, line, 11, anchor="start", fill="#444"))
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def grouped_bars(path, title, groups, series, colors, ylabel, ref=None, note=()):
    """groups: list of (group title, {series: value}); optional horizontal ref line."""
    bw, gap, left, top, plot_h = 22, 26, 70, 60, 260
    width = left + len(groups) * (len(series) * bw + gap) + 200
    height = top + plot_h + 90 + 16 * len(note)
    vmax = max(v for _, vals in groups for v in vals.values())
    vmax = vmax * 1.1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">', f'<rect width="100%" height="100%" fill="white"/>',
           _text(width / 2, 24, title, 16, weight="bold")]
    steps = 5
    for i in range(steps + 1):
        t = vmax * i / steps
        y = top + plot_h - plot_h * t / vmax
        out.append(f'<line x1="{left}" x2="{width - 190}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eee"/>')
        out.append(_text(left - 6, y + 4, f"{t:.2f}", 10, anchor="end"))
    if ref is not None:
        y = top + plot_h - plot_h * ref / vmax
        out.append(f'<line x1="{left}" x2="{width - 190}" y1="{y:.1f}" y2="{y:.1f}" '
                   f'stroke="#333" stroke-dasharray="4 3"/>')
    out.append(_text(18, top + plot_h / 2, ylabel, 12, rotate=-90))
    x = left + 10
    for gtitle, vals in groups:
        gx = x
        for s in series:
            if s in vals:
                h = plot_h * vals[s] / vmax
                out.append(f'<rect x="{x}" y="{top + plot_h - h:.1f}" width="{bw - 2}" '
                           f'height="{h:.1f}" fill="{colors[s]}"/>')
            x += bw
        out.append(_text((gx + x) / 2, top + plot_h + 16, gtitle, 11))
        x += gap
    ly = top + 10
    for s in series:
        out.append(f'<rect x="{width - 180}" y="{ly - 10}" width="12" height="12" fill="{colors[s]}"/>')
        out.append(_text(width - 162, ly, s.replace("_", " "), 11, anchor="start"))
        ly += 18
    for i, line in enumerate(note):
        out.append(_text(left, top + plot_h + 44 + 16 * i, line, 11, anchor="start", fill="#444"))
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
