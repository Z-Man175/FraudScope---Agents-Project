"""Inline-SVG visuals in the team deck's palette, shared by the project documentation and the summary deck.

Every function returns an <svg> string that scales to its container's width.
"""

from __future__ import annotations

import html

BG = "#000000"
CARD = "#121212"
LINE = "#333333"
HOT = "#7a2200"
ORANGE = "#ff3b09"
TITLE = "#d9d9d9"
BODY = "#a6a6a6"
WHITE = "#ffffff"
FONT = "Arial, Helvetica, sans-serif"


def _e(s: object) -> str:
    return html.escape(str(s))


def _defs(uid: str) -> str:
    return (f'<defs><marker id="ah{uid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{ORANGE}"/></marker></defs>')


def _box(x: float, y: float, w: float, h: float, title: str, sub: str = "", hot: bool = False, small: bool = False) -> str:
    fill, stroke = (HOT, HOT) if hot else (CARD, LINE)
    tsize, ssize = (12.5, 10) if small else (14, 10.8)
    cy = y + h / 2 + (-6 if sub else 5)
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>',
           f'<text x="{x + w / 2}" y="{cy}" text-anchor="middle" font-family="{FONT}" font-size="{tsize}" font-weight="bold" fill="{WHITE if hot else TITLE}">{_e(title)}</text>']
    if sub:
        out.append(f'<text x="{x + w / 2}" y="{cy + 16}" text-anchor="middle" font-family="{FONT}" font-size="{ssize}" fill="{"#f0d0c4" if hot else BODY}">{_e(sub)}</text>')
    return "".join(out)


def _arrow(pts: list[tuple[float, float]], uid: str, dashed: bool = False, both: bool = False) -> str:
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    start = f' marker-start="url(#ah{uid})"' if both else ""
    return f'<path d="{d}" fill="none" stroke="{ORANGE}" stroke-width="1.6"{dash} marker-end="url(#ah{uid})"{start}/>'


def _label(x: float, y: float, text: str, anchor: str = "middle", color: str = BODY, size: float = 10, bold: bool = False) -> str:
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{FONT}" font-size="{size}" fill="{color}"'
            f'{" font-weight=\"bold\"" if bold else ""}>{_e(text)}</text>')


def architecture(uid: str = "a") -> str:
    """Whole-system architecture: five lanes from raw data to the analyst."""
    W, H = 1000, 660
    lanes = [("DATA", 8, 104), ("DETECT", 120, 108), ("INVESTIGATE", 236, 162), ("TRUST", 406, 116), ("USE", 530, 122)]
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block">', _defs(uid)]
    for name, y, h in lanes:
        o.append(f'<rect x="0" y="{y}" width="{W}" height="{h}" fill="#0a0a0a" stroke="#1f1f1f"/>')
        o.append(_label(14, y + 22, name, "start", ORANGE, 11.5, True))
    # DATA
    o.append(_box(130, 30, 200, 62, "PaySim + scenarios", "6.36M txns · synthetic fraud + look-alikes"))
    o.append(_box(380, 30, 220, 62, "Clean + time split", "leaky balances dropped · train/val/test"))
    o.append(_box(650, 30, 200, 62, "Leak-free features", "16 past-only features"))
    o.append(_arrow([(330, 61), (378, 61)], uid))
    o.append(_arrow([(600, 61), (648, 61)], uid))
    # DETECT
    o.append(_box(130, 134, 300, 38, "Anomaly agent · Ziad", "gradient boosting + isolation forest", small=True))
    o.append(_box(130, 182, 300, 38, "Pattern agent · Youssef", "burst · repeated recipient · account chain", small=True))
    o.append(_box(520, 140, 270, 72, "Ranking", "α·anomaly + (1−α)·pattern → top K", hot=True))
    o.append(_box(830, 140, 160, 72, "Setup A", "detector alerts (baseline)", small=True))
    o.append(_arrow([(750, 92), (750, 112), (280, 112), (280, 132)], uid))
    o.append(_arrow([(430, 153), (518, 165)], uid))
    o.append(_arrow([(430, 201), (518, 188)], uid))
    o.append(_arrow([(430, 146), (470, 146), (470, 129), (910, 129), (910, 138)], uid))  # Setup A = anomaly agent alone
    # INVESTIGATE
    o.append(_box(130, 268, 270, 72, "Investigator agent · Rina", "past-only tools → claim, evidence, confidence"))
    o.append(_box(490, 268, 270, 72, "Reviewer · Freedy", "baselines + vetoes + LLM half"))
    o.append(_box(820, 268, 170, 72, "Outcome", "alert · cleared · escalated"))
    o.append(_box(130, 356, 360, 32, "LLM client → Qwen 2.5 on vLLM (Modal)", "", small=True))
    o.append(_arrow([(655, 212), (655, 230), (265, 230), (265, 266)], uid))
    o.append(_label(470, 226, "top-K candidates", color=TITLE, size=10.5))
    o.append(_arrow([(400, 292), (488, 292)], uid))
    o.append(_label(444, 285, "case JSON", size=9.5))
    o.append(_arrow([(488, 318), (400, 318)], uid))
    o.append(_label(444, 333, "evidence requests (≤2)", size=9.5))
    o.append(_arrow([(760, 304), (818, 304)], uid))
    o.append(_arrow([(265, 354), (265, 342)], uid, dashed=True))
    o.append(_arrow([(470, 354), (560, 342)], uid, dashed=True))
    # TRUST
    o.append(_box(820, 430, 170, 66, "Confirmation", "oracle (test) · analyst (demo)"))
    o.append(_box(490, 430, 270, 66, "Verified memory · Gana", "SQLite + sqlite-vec · confirmed cases only", hot=True))
    o.append(_box(130, 430, 270, 66, "FraudMemoryRegistry", "SHA-256 receipts · Besu QBFT / Hardhat"))
    o.append(_arrow([(905, 340), (905, 428)], uid))
    o.append(_arrow([(818, 463), (762, 463)], uid))
    o.append(_label(790, 455, "write", size=9.5))
    o.append(_arrow([(488, 452), (402, 452)], uid))
    o.append(_label(445, 445, "anchor", size=9.5))
    o.append(_arrow([(402, 476), (488, 476)], uid))
    o.append(_label(445, 491, "verify on read", size=9.5))
    o.append(_arrow([(700, 428), (700, 342)], uid, dashed=True))
    o.append(_label(707, 400, "similar confirmed cases", "start", TITLE, 10))
    o.append(_label(707, 413, "(Setup D, verified)", "start", BODY, 9.5))
    # USE
    o.append(_box(130, 556, 400, 70, "Evaluation harness", "Setups A–D on the test split · metrics · tamper tests"))
    o.append(_box(580, 556, 410, 70, "Dashboard + monitor", "upload or replay · flagged records · confirm / mark legitimate"))
    o.append(_arrow([(905, 554), (905, 498)], uid))
    o.append(_label(912, 530, "analyst decisions", "start", TITLE, 10))
    o.append("</svg>")
    return "".join(o)


def split_timeline(splits: dict, uid: str = "t") -> str:
    """Chronological split as a proportional timeline (steps = simulated hours)."""
    W, H = 1000, 150
    total = max(v["step_max"] for v in splits.values())
    x0, x1 = 20, 980
    sx = lambda s: x0 + (x1 - x0) * (s - 1) / (total - 1)
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block">']
    colours = {"train": CARD, "val": "#3a1300", "test": HOT}
    labels = {"train": "TRAIN", "val": "VALIDATION", "test": "TEST"}
    for k in ("train", "val", "test"):
        if k not in splits:
            continue
        v = splits[k]
        a, b = sx(v["step_min"]), sx(v["step_max"])
        o.append(f'<rect x="{a}" y="34" width="{b - a}" height="46" fill="{colours[k]}" stroke="{LINE if k == "train" else colours[k]}"/>')
        o.append(_label((a + b) / 2, 55, labels[k], color=WHITE, size=12, bold=True))
        o.append(_label((a + b) / 2, 71, f'steps {v["step_min"]}–{v["step_max"]}', color="#f0d0c4" if k != "train" else BODY, size=10))
        o.append(_label((a + b) / 2, 102, f'{v["rows"]:,} txns', color=TITLE, size=11, bold=True))
        o.append(_label((a + b) / 2, 118, f'{v["fraud"]:,} fraud ({100 * v["fraud"] / v["rows"]:.2f}%)', size=10))
    o.append(_label(x0, 22, "past", "start", BODY, 10))
    o.append(_label(x1, 22, "future → (never seen while choosing settings)", "end", ORANGE, 10))
    o.append("</svg>")
    return "".join(o)


def funnel(stages: list[tuple[str, str, str]], uid: str = "f") -> str:
    """Narrowing bars: (value text, label, note) from widest to narrowest."""
    W = 1000
    n = len(stages)
    H = 18 + n * 54
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block">']
    for i, (val, lab, note) in enumerate(stages):
        w = 960 - i * (560 / max(1, n - 1))
        x = (W - w) / 2
        y = 10 + i * 54
        hot = i == n - 1
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="44" fill="{HOT if hot else CARD}" stroke="{HOT if hot else LINE}"/>')
        o.append(_label(x + 18, y + 28, val, "start", WHITE if hot else ORANGE, 17, True))
        o.append(_label(x + 18 + 11 * len(val) + 14, y + 27, lab, "start", WHITE if hot else TITLE, 12.5, True))
        o.append(_label(x + w - 16, y + 27, note, "end", "#f0d0c4" if hot else BODY, 10.5))
    o.append("</svg>")
    return "".join(o)


def stat_tiles(tiles: list[tuple[str, str, str]], hot_index: int = 0) -> str:
    """Big-number tiles as HTML (value, label, note)."""
    cells = []
    for i, (v, lab, note) in enumerate(tiles):
        hot = i == hot_index
        cells.append(
            f'<div style="flex:1;background:{HOT if hot else CARD};border:1px solid {HOT if hot else LINE};padding:12px 14px">'
            f'<div style="color:{WHITE if hot else ORANGE};font-weight:bold;font-size:24pt;line-height:1.05">{_e(v)}</div>'
            f'<div style="color:{WHITE if hot else TITLE};font-weight:bold;font-size:9.5pt;margin-top:4px;text-transform:uppercase">{_e(lab)}</div>'
            f'<div style="color:{"#f0d0c4" if hot else BODY};font-size:8.8pt;margin-top:3px">{_e(note)}</div></div>')
    return f'<div style="display:flex;gap:10px;margin:10px 0;page-break-inside:avoid">{"".join(cells)}</div>'


def setups_ladder(uid: str = "l") -> str:
    """A → D as a staircase: each setup adds one layer."""
    W, H = 1000, 200
    steps = [("A", "Detectors", "GB + isolation forest"), ("B", "+ Investigator", "evidence + LLM judgment"),
             ("C", "+ Reviewer", "baselines, vetoes, ≤2 rounds"), ("D", "+ Verified memory", "confirmed, hash-checked cases")]
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block">']
    for i, (k, t, s) in enumerate(steps):
        x = 10 + i * 248
        h = 80 + i * 36
        y = H - 10 - h
        hot = i == 3
        o.append(f'<rect x="{x}" y="{y}" width="236" height="{h}" fill="{HOT if hot else CARD}" stroke="{HOT if hot else LINE}"/>')
        o.append(_label(x + 16, y + 34, k, "start", WHITE if hot else ORANGE, 26, True))
        o.append(_label(x + 50, y + 26, t, "start", WHITE if hot else TITLE, 13, True))
        o.append(_label(x + 50, y + 42, s, "start", "#f0d0c4" if hot else BODY, 10))
    o.append("</svg>")
    return "".join(o)
