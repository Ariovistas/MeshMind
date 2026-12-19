"""Static PNG charts for the evaluation harness (Pillow only, no plotting library).

Two series (the QEM compiler and the clustering baseline) use the first two slots of a validated
categorical palette, carry a legend, and keep text in text colours. Static images, light surface.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SURFACE = (255, 255, 255)
TEXT = (25, 25, 25)
TEXT_2 = (102, 102, 102)
GRID = (232, 232, 232)
SERIES = {"qem-seamlock": (37, 125, 224), "cluster-baseline": (244, 114, 48)}
LABELS = {"qem-seamlock": "MeshMind QEM (seam-locked)", "cluster-baseline": "Vertex clustering baseline"}
SCALE = 2  # draw at 2x for crisp text


def _font(px: int):
    try:
        return ImageFont.load_default(size=px * SCALE)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _legend(d: ImageDraw.ImageDraw, x: int, y: int) -> None:
    f = _font(13)
    for m in ("qem-seamlock", "cluster-baseline"):
        d.rounded_rectangle([x, y + 3 * SCALE, x + 12 * SCALE, y + 15 * SCALE], radius=3 * SCALE, fill=SERIES[m])
        d.text((x + 18 * SCALE, y), LABELS[m], fill=TEXT, font=f)
        x += int(d.textlength(LABELS[m], font=f)) + 40 * SCALE


def _canvas(w: int, h: int, title: str, subtitle: str):
    img = Image.new("RGB", (w * SCALE, h * SCALE), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((24 * SCALE, 18 * SCALE), title, fill=TEXT, font=_font(18))
    d.text((24 * SCALE, 44 * SCALE), subtitle, fill=TEXT_2, font=_font(13))
    _legend(d, 24 * SCALE, 70 * SCALE)
    return img, d


def _finish(img: Image.Image) -> Image.Image:
    return img.resize((img.width // SCALE, img.height // SCALE), Image.LANCZOS)


def iou_by_prop(result: dict, ratio: float = 0.25) -> Image.Image:
    """Horizontal grouped bars: worst-view silhouette IoU per prop at one budget (higher is better)."""
    rows = [r for r in result["rows"] if r["ratio"] == ratio]
    props = list(dict.fromkeys(r["prop"] for r in rows))
    W, row_h, top, left, right = 900, 34, 110, 120, 70
    H = top + row_h * len(props) + 60
    img, d = _canvas(W, H, f"Worst-view silhouette match at {int(ratio * 100)}% of source triangles",
                     "Silhouette IoU over 12 cameras (1.0 = identical outline). Higher is better.")
    f, fs = _font(12), _font(11)
    x0, x1 = left * SCALE, (W - right) * SCALE
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + int((x1 - x0) * t)
        d.line([x, top * SCALE - 6 * SCALE, x, (top + row_h * len(props)) * SCALE], fill=GRID, width=SCALE)
        d.text((x - 8 * SCALE, (top + row_h * len(props) + 6) * SCALE), f"{t:.2f}", fill=TEXT_2, font=fs)
    bar = 12 * SCALE
    for i, prop in enumerate(props):
        y = (top + i * row_h) * SCALE
        d.text((24 * SCALE, y + 6 * SCALE), prop, fill=TEXT, font=f)
        for j, m in enumerate(("qem-seamlock", "cluster-baseline")):
            r = next((r for r in rows if r["prop"] == prop and r["method"] == m), None)
            by = y + j * (bar + 2 * SCALE)
            if r is None or not r.get("ok"):
                d.text((x0 + 4 * SCALE, by - SCALE), "not reached (locked seams)", fill=TEXT_2, font=fs)
                continue
            xe = x0 + max(int((x1 - x0) * r["iou_min"]), 4 * SCALE)
            d.rounded_rectangle([x0, by, xe, by + bar], radius=4 * SCALE, fill=SERIES[m])
            d.rectangle([x0, by, x0 + 4 * SCALE, by + bar], fill=SERIES[m])  # square at the baseline
            d.text((xe + 6 * SCALE, by - SCALE), f"{r['iou_min']:.2f}", fill=TEXT_2, font=fs)
    return _finish(img)


def _nice_axis(v: float, target: int = 4) -> tuple[float, int]:
    """Pick a 1/2/5 step so about ``target`` ticks cover ``v``; returns (step, tick count)."""
    import math
    raw = v / target
    exp = math.floor(math.log10(raw))
    step = next(m * 10 ** exp for m in (1, 2, 5, 10) if m * 10 ** exp >= raw)
    return step, max(1, math.ceil(v / step - 1e-9))


def p95_by_budget(result: dict) -> Image.Image:
    """Vertical grouped bars: median p95 surface distance per budget (lower is better)."""
    summ = result["summary"]
    ratios = sorted({r["ratio"] for r in result["rows"]}, reverse=True)
    vals = {(m, ra): summ.get(f"{m}@{ra}", {}).get("median_p95") for m in SERIES for ra in ratios}
    step, nticks = _nice_axis(max([v for v in vals.values() if v is not None] + [1e-6]) * 1.12)
    vmax = step * nticks
    W, H, top, bottom, left = 760, 460, 110, 80, 80
    img, d = _canvas(W, H, "Median p95 surface distance by triangle budget",
                     "Percent of the bounding-box diagonal, across props that reached the budget. Lower is better.")
    f, fs = _font(12), _font(11)
    y0, y1 = (H - bottom) * SCALE, top * SCALE
    for k in range(nticks + 1):
        v = step * k
        y = y0 - int((y0 - y1) * k / nticks)
        d.line([left * SCALE, y, (W - 24) * SCALE, y], fill=GRID, width=SCALE)
        d.text((24 * SCALE, y - 7 * SCALE), f"{v * 100:g}%", fill=TEXT_2, font=fs)
    group_w = (W - left - 40) * SCALE // len(ratios)
    bw = 46 * SCALE
    for i, ra in enumerate(ratios):
        gx = left * SCALE + i * group_w + group_w // 2
        for j, m in enumerate(SERIES):
            v = vals[(m, ra)]
            bx = gx - bw - SCALE + j * (bw + 2 * SCALE)
            if v is None:
                continue
            yt = y0 - max(int((y0 - y1) * v / vmax), 4 * SCALE)
            d.rounded_rectangle([bx, yt, bx + bw, y0], radius=4 * SCALE, fill=SERIES[m])
            d.rectangle([bx, y0 - 4 * SCALE, bx + bw, y0], fill=SERIES[m])  # square at the baseline
            label = f"{v * 100:.2f}%"
            d.text((bx + bw // 2 - int(d.textlength(label, font=fs)) // 2, yt - 18 * SCALE), label, fill=TEXT_2, font=fs)
        cap = f"{int(ra * 100)}% of source"
        d.text((gx - int(d.textlength(cap, font=f)) // 2, y0 + 10 * SCALE), cap, fill=TEXT, font=f)
        total = len({r["prop"] for r in result["rows"]})
        reached = [summ.get(f"{m}@{ra}", {}).get("runs", 0) for m in SERIES]
        sub = "reached by " + " / ".join(f"{n} of {total}" for n in reached)
        d.text((gx - int(d.textlength(sub, font=fs)) // 2, y0 + 30 * SCALE), sub, fill=TEXT_2, font=fs)
    d.line([left * SCALE, y0, (W - 24) * SCALE, y0], fill=TEXT_2, width=SCALE)
    return _finish(img)


def write_all(result: dict, out: str | Path) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, img in (("p95_by_budget.png", p95_by_budget(result)), ("iou_by_prop_25.png", iou_by_prop(result, 0.25)),
                      ("iou_by_prop_10.png", iou_by_prop(result, 0.10))):
        p = out / name
        img.save(p, optimize=True)
        paths.append(str(p))
    return paths
