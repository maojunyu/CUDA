#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Softmax 实验报告的折线图（矢量 SVG）。无第三方依赖。"""

import os
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------- 通用绘图 -----------------------------
def make_chart(width, height, title, xlabels, series, ymin, ymax, yticks,
               ylabel="", ml=88, mr=40, mt=58, mb=66):
    px0, px1 = ml, width - mr
    py0, py1 = mt, height - mb
    pw, ph = px1 - px0, py1 - py0
    n = len(xlabels)
    parts = []
    add = parts.append

    def x_of(i):
        return px0 + (i / (n - 1)) * pw if n > 1 else px0 + pw / 2

    def y_of(v):
        return py1 - (v - ymin) / (ymax - ymin) * ph

    add(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    add(f'<text x="{px0 + pw/2:.1f}" y="{mt-26:.1f}" text-anchor="middle" '
        f'font-size="19" font-weight="bold" fill="#111827" '
        f'font-family="Segoe UI, Microsoft YaHei, sans-serif">{title}</text>')

    for t in yticks:
        yy = y_of(t)
        add(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        add(f'<text x="{px0-10}" y="{yy+4:.1f}" text-anchor="end" font-size="13" '
            f'fill="#6b7280" font-family="Segoe UI, sans-serif">{t:g}</text>')

    if ylabel:
        add(f'<text transform="translate(20,{py0 + ph/2:.1f}) rotate(-90)" '
            f'text-anchor="middle" font-size="14" fill="#374151" '
            f'font-family="Segoe UI, Microsoft YaHei, sans-serif">{ylabel}</text>')

    for i, lab in enumerate(xlabels):
        add(f'<text x="{x_of(i):.1f}" y="{py1+24:.1f}" text-anchor="middle" '
            f'font-size="14" font-weight="bold" fill="#111827" '
            f'font-family="Segoe UI, Microsoft YaHei, sans-serif">{lab}</text>')

    add(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" '
        f'fill="none" stroke="#9ca3af" stroke-width="1.2"/>')

    for s in series:
        color = s["color"]
        pts = [(i, v) for i, v in enumerate(s["vals"]) if v is not None]
        d = []
        for a, b in zip(pts[:-1], pts[1:]):
            d.append(f'M {x_of(a[0]):.1f} {y_of(a[1]):.1f} L {x_of(b[0]):.1f} {y_of(b[1]):.1f}')
        if d:
            add(f'<path d="{" ".join(d)}" fill="none" stroke="{color}" '
                f'stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')
        for i, v in pts:
            xx, yy = x_of(i), y_of(v)
            add(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.8" fill="{color}" '
                f'stroke="#ffffff" stroke-width="1.6"/>')
            add(f'<text x="{xx:.1f}" y="{yy-11:.1f}" text-anchor="middle" font-size="13" '
                f'font-weight="bold" fill="{color}" font-family="Segoe UI, sans-serif">{s["labels"][i]}</text>')

    # 图例
    lx, ly = px1 - 10, py0 + 16
    for s in series:
        add(f'<line x1="{lx-130}" y1="{ly:.1f}" x2="{lx-100}" y2="{ly:.1f}" '
            f'stroke="{s["color"]}" stroke-width="3"/>')
        add(f'<circle cx="{lx-115:.1f}" cy="{ly:.1f}" r="4" fill="{s["color"]}"/>')
        add(f'<text x="{lx-92}" y="{ly+4:.1f}" font-size="13.5" fill="#111827" '
            f'font-family="Segoe UI, Microsoft YaHei, sans-serif">{s["name"]}</text>')
        ly += 26

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">')
    return "\n".join(parts) + "\n</svg>"


def save(name, svg):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"wrote {path} ({len(svg)} bytes)")


# ----------------------------- 图 1：加速比 -----------------------------
speedup = make_chart(
    width=880, height=520,
    title="Softmax 各版本加速比（相对 V0 基线）",
    xlabels=["V0\n两遍+原子", "V1\n在线softmax", "V2\nthreadfence", "V3\ncoop单kernel", "V4\nfloat4向量化"],
    series=[
        {"name": "N = 100,000", "color": "#2563eb",
         "vals": [1.00, 2.17, 2.39, 3.51, 2.24],
         "labels": ["1.00×", "2.17×", "2.39×", "3.51×", "2.24×"]},
        {"name": "N = 4,194,304", "color": "#ea580c",
         "vals": [1.00, 1.24, 1.53, None, 1.76],
         "labels": ["1.00×", "1.24×", "1.53×", None, "1.76×"]},
    ],
    ymin=0, ymax=4.0, yticks=[0, 1, 2, 3, 4],
    ylabel="加速比 (×)",
)
save("softmax_speedup.svg", speedup)


# ----------------------------- 图 2：带宽（双面板） -----------------------------
def make_pane(width, pane_h, top, title, ymin, ymax, yticks, ml=88, mr=40, mt=None, mb=50):
    mt = top
    px0, px1 = ml, width - mr
    py0, py1 = mt, mt + pane_h - mb
    pw, ph = px1 - px0, py1 - py0
    n = 5
    xlabels = ["V0", "V1", "V2", "V3", "V4"]

    def x_of(i): return px0 + i / (n - 1) * pw
    def y_of(v): return py1 - (v - ymin) / (ymax - ymin) * ph

    parts = []
    add = parts.append
    add(f'<text x="{px0}" y="{mt-10:.1f}" font-size="15.5" font-weight="bold" '
        f'fill="#111827" font-family="Segoe UI, Microsoft YaHei, sans-serif">{title}</text>')
    for t in yticks:
        yy = y_of(t)
        add(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        add(f'<text x="{px0-10}" y="{yy+4:.1f}" text-anchor="end" font-size="12.5" '
            f'fill="#6b7280" font-family="Segoe UI, sans-serif">{t:g}</text>')
    for i, lab in enumerate(xlabels):
        add(f'<text x="{x_of(i):.1f}" y="{py1+22:.1f}" text-anchor="middle" font-size="14" '
            f'font-weight="bold" fill="#111827" font-family="Segoe UI, sans-serif">{lab}</text>')
    add(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>')
    return parts, x_of, y_of


def bandwidth_chart():
    width, height = 880, 620
    pane_h = 250
    gap = 55
    top0, top1 = 52, 52 + pane_h + gap
    parts = []
    add = parts.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">')
    add(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    add(f'<text x="440" y="26" text-anchor="middle" font-size="19" font-weight="bold" '
        f'fill="#111827" font-family="Segoe UI, Microsoft YaHei, sans-serif">'
        f'Softmax 各版本有效带宽 (GB/s)</text>')
    add(f'<text transform="translate(22,{height/2:.1f}) rotate(-90)" text-anchor="middle" '
        f'font-size="14" fill="#374151" '
        f'font-family="Segoe UI, Microsoft YaHei, sans-serif">有效带宽 (GB/s)</text>')

    def draw_pane(pane_parts, x_of, y_of, series):
        for s in series:
            color = s["color"]
            pts = [(i, v) for i, v in enumerate(s["vals"]) if v is not None]
            d = []
            for a, b in zip(pts[:-1], pts[1:]):
                d.append(f'M {x_of(a[0]):.1f} {y_of(a[1]):.1f} L {x_of(b[0]):.1f} {y_of(b[1]):.1f}')
            if d:
                pane_parts.append(f'<path d="{" ".join(d)}" fill="none" stroke="{color}" stroke-width="2.6"/>')
            for i, v in pts:
                xx, yy = x_of(i), y_of(v)
                pane_parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.8" fill="{color}" stroke="#fff" stroke-width="1.6"/>')
                pane_parts.append(f'<text x="{xx:.1f}" y="{yy-11:.1f}" text-anchor="middle" font-size="12.5" '
                                  f'font-weight="bold" fill="{color}" font-family="Segoe UI, sans-serif">{s["labels"][i]}</text>')

    p1, x1, y1 = make_pane(width, pane_h, top0, "N = 4,194,304（带宽受限）",
                           ymin=0, ymax=450, yticks=[0, 100, 200, 300, 400])
    draw_pane(p1, x1, y1, [{"color": "#ea580c",
                            "vals": [233.8, 289.6, 358.8, None, 410.6],
                            "labels": ["233.8", "289.6", "358.8", None, "410.6"]}])
    parts.extend(p1)

    p2, x2, y2 = make_pane(width, pane_h, top1, "N = 100,000（延迟受限）",
                           ymin=0, ymax=60, yticks=[0, 10, 20, 30, 40, 50, 60])
    draw_pane(p2, x2, y2, [{"color": "#2563eb",
                            "vals": [16.7, 36.1, 39.8, 58.5, 37.3],
                            "labels": ["16.7", "36.1", "39.8", "58.5", "37.3"]}])
    parts.extend(p2)

    add("</svg>")
    return "\n".join(parts)


save("softmax_bandwidth.svg", bandwidth_chart())
print("done")
