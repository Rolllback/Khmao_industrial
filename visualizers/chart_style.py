"""Shared visual style and plotting helpers for all charts."""

import textwrap
from typing import Callable, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

INK = "#1F2933"
MUTED = "#6B7480"
GRID = "#E4E7EB"
ACCENT = "#2F5D8C"
ACCENT_SOFT = "#B7CCE3"
OTHER = "#C4C9D0"
WARM = "#C8453E"
PALETTE = [
    "#2F5D8C", "#E07B39", "#3E9B6E", "#C8453E", "#7A5BA6",
    "#C9A227", "#2A9DB0", "#8C6D4F", "#D96C9E", "#5E6B78",
]


def apply_style() -> None:
    """Apply one clean, light style to every figure."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
    })


def fmt_int(v: float) -> str:
    """12345 -> '12 345' (non-breaking space)."""
    return f"{int(round(v)):,}".replace(",", "\u00a0")


def fmt_k(x: float, _=None) -> str:
    """Axis formatter: 1500000 -> 1.5M, 45000 -> 45K."""
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}K"
    return f"{x:.0f}"


def short(label, n: int = 40) -> str:
    s = str(label)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def wrap(label, width: int = 28) -> str:
    return textwrap.fill(str(label), width)


def set_titles(ax, title: str, subtitle: Optional[str] = None) -> None:
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold",
                 pad=36 if subtitle else 14, color=INK)
    if subtitle:
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=10,
                color=MUTED, va="bottom", ha="left")


def style_axes(ax, grid: Optional[str] = "x") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def save_fig(fig, path: str) -> str:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def draw_hbar(ax, labels: Sequence, values: Sequence[float],
              value_fmt: Callable = fmt_int,
              annotations: Optional[Sequence[str]] = None,
              highlight: int = 0, label_width: int = 42) -> None:
    """Horizontal bars with value labels; first `highlight` bars are emphasised."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    colors = [ACCENT if (highlight == 0 or i < highlight) else ACCENT_SOFT
              for i in range(n)]
    ax.barh(np.arange(n), values, color=colors, height=0.68)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([short(l, label_width) for l in labels], fontsize=10)
    ax.invert_yaxis()
    vmax = float(values.max()) if n else 1.0
    for i, v in enumerate(values):
        text = value_fmt(v)
        if annotations is not None:
            text += f"  {annotations[i]}"
        ax.text(v + vmax * 0.012, i, text, va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, vmax * (1.25 if annotations is not None else 1.15))
    style_axes(ax, "x")


def plot_hbar(labels, values, title, subtitle=None, xlabel=None,
              value_fmt: Callable = fmt_int, annotations=None,
              highlight: int = 0, label_width: int = 42, axis_fmt=None):
    n = len(values)
    fig, ax = plt.subplots(figsize=(11.5, max(3.8, 0.42 * n + 2.2)))
    draw_hbar(ax, labels, values, value_fmt, annotations, highlight, label_width)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    if axis_fmt:
        ax.xaxis.set_major_formatter(FuncFormatter(axis_fmt))
    set_titles(ax, title, subtitle)
    return fig, ax


def plot_range(st: pd.DataFrame, title, subtitle=None, xlabel=None,
               label_width: int = 40):
    """Median dot + interquartile bar. st columns: med, q25, q75, n."""
    n = len(st)
    fig, ax = plt.subplots(figsize=(11.5, max(3.8, 0.45 * n + 2.2)))
    y = np.arange(n)
    ax.hlines(y, st["q25"], st["q75"], color=ACCENT_SOFT, linewidth=9, zorder=2)
    ax.scatter(st["med"], y, color=ACCENT, s=55, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([short(l, label_width) for l in st.index], fontsize=10)
    ax.invert_yaxis()
    xmax = float(st["q75"].max())
    for i, (med, q75, cnt) in enumerate(zip(st["med"], st["q75"], st["n"])):
        ax.text(q75 + xmax * 0.012, i, f"{fmt_int(med)}  ·  n={int(cnt)}",
                va="center", fontsize=9.5)
    ax.set_xlim(0, xmax * 1.25)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_k))
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    style_axes(ax, "x")
    set_titles(ax, title, subtitle)
    return fig, ax


def plot_donut(series: pd.Series, title, subtitle=None, min_share: float = 0.03,
               other_label: str = "Другие", max_items: int = 9):
    s = series[series > 0].sort_values(ascending=False)
    s.index = s.index.astype(str)
    total = float(s.sum())
    main = s[(s / total >= min_share)].head(max_items)
    rest = total - float(main.sum())
    if rest > 0.5:
        main = pd.concat([main, pd.Series({other_label: rest})])
    colors = [OTHER if k == other_label else PALETTE[i % len(PALETTE)]
              for i, k in enumerate(main.index)]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    wedges, _ = ax.pie(
        main.values, colors=colors, startangle=90, counterclock=False,
        wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2),
    )
    ax.text(0, 0, f"{fmt_int(total)}\nвсего", ha="center", va="center",
            fontsize=14, fontweight="bold", color=INK)
    labels = [f"{short(k, 38)} — {v / total:.1%}  ({fmt_int(v)})"
              for k, v in main.items()]
    ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=False, fontsize=10)
    set_titles(ax, title, subtitle)
    return fig, ax


def plot_stacked_share(ct_pct: pd.DataFrame, counts: pd.Series, title,
                       subtitle=None, other_label: str = "Другие"):
    """100% stacked horizontal bars. Rows = entities, columns = segments."""
    n = len(ct_pct)
    fig, ax = plt.subplots(figsize=(12.5, max(4.2, 0.5 * n + 3.2)))
    left = np.zeros(n)
    for i, seg in enumerate(ct_pct.columns):
        color = OTHER if seg == other_label else PALETTE[i % len(PALETTE)]
        vals = ct_pct[seg].to_numpy(dtype=float)
        ax.barh(np.arange(n), vals, left=left, color=color,
                edgecolor="white", linewidth=1, height=0.78, label=short(seg, 34))
        for y, (v, l) in enumerate(zip(vals, left)):
            if v >= 7:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
        left += vals
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([f"{short(k, 36)}  (n={int(counts[k])})"
                        for k in ct_pct.index], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    style_axes(ax, None)
    ax.legend(ncol=min(4, len(ct_pct.columns)), loc="upper center",
              bbox_to_anchor=(0.5, -0.05), frameon=False, fontsize=9.5)
    set_titles(ax, title, subtitle)
    return fig, ax


def plot_heatmap(table: pd.DataFrame, title, subtitle=None,
                 fmt: str = "{:.0f}", cmap: str = "Blues",
                 cbar_label: Optional[str] = None):
    data = table.to_numpy(dtype=float)
    nr, nc = data.shape
    fig, ax = plt.subplots(figsize=(max(8.0, 1.25 * nc + 4.5),
                                    max(4.5, 0.46 * nr + 2.6)))
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, aspect="auto")
    lo, hi = im.norm.vmin, im.norm.vmax
    ax.set_xticks(np.arange(nc))
    ax.set_xticklabels(list(table.columns), fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(nr))
    ax.set_yticklabels([short(i, 40) for i in table.index], fontsize=10)
    for i in range(nr):
        for j in range(nc):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color=MUTED)
            else:
                frac = (v - lo) / (hi - lo + 1e-9)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9.5,
                        color="white" if frac > 0.55 else INK)
    ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.outline.set_visible(False)
    if cbar_label:
        cbar.set_label(cbar_label, color=MUTED)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=52)
    if subtitle:
        ax.text(0, 1.085, subtitle, transform=ax.transAxes, fontsize=10,
                color=MUTED, va="bottom", ha="left")
    return fig, ax
