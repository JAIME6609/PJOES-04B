"""Publication figures for the revised urban allocation experiment.

Run from the packet directory with 'python plots.py' after the numerical analysis.
All marks, intervals and annotations are drawn from the archived experiment or
the unmodified seed-42 input generator. No external plotting service is needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, to_rgba
import original as legacy

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
OUT = DATA / "figures"
INK, MUTED, LIGHT, GRID = "#172F43", "#42576A", "#A1AFB8", "#DCE3EA"
BLUE, TEAL, RUST, GOLD, SLATE = "#124770", "#04766F", "#B24A29", "#976203", "#5C627A"
SCENARIOS = ["baseline", "pollution", "compound"]
SCNAMES = ["Baseline", "Pollution", "Compound"]
PAIR = ["FHO", "TFHO"]
WIDTH = 7.2
DPI = 450
VOL = r"$10^3$ m$^3$"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "font.weight": "normal",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": LIGHT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlepad": 7.5,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.pad": 3, "ytick.major.pad": 3,
    "axes.axisbelow": True, "grid.linewidth": .6, "grid.color": GRID,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK,
    "legend.handlelength": 2.0, "legend.handletextpad": .55,
    "legend.columnspacing": 1.25, "legend.borderaxespad": .3,
    "lines.solid_capstyle": "round", "lines.linewidth": 1.5,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavusans",
    "axes.formatter.useoffset": False, "hatch.linewidth": .55
})


def save(fig, number):
    """Write both a Word-ready raster and an editable vector original."""
    OUT.mkdir(exist_ok=True, parents=True)
    for suffix in ("pdf", "png"):
        metadata = ({"CreationDate": None, "ModDate": None} if suffix == "pdf" else {})
        fig.savefig(OUT / f"figure_{number}.{suffix}", dpi=DPI, bbox_inches="tight",
                    pad_inches=.055, metadata=metadata)
    plt.close(fig)


def panel(ax, key, title, grid="y"):
    ax.set_title(f"({key})  {title}" if key else title, loc="left")
    if grid:
        ax.grid(axis=grid)
    return ax


def read(name, required):
    frame = pd.read_csv(DATA / name)
    missing = set(required.split()) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"{name}: empty table or missing fields {sorted(missing)}")
    return frame


def fig1(base):
    """One synthetic year. Volumes below are modal two-month totals."""
    syn = base["synthetic"]
    months = np.array(syn["months"])
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 4.9),
                           gridspec_kw={"height_ratios": [1, 1.25]})
    fig.subplots_adjust(top=.94, bottom=.09, left=.09, right=.97,
                        wspace=.31, hspace=.58)
    left, right = ax[0]
    panel(left, "a", "Monthly rainfall")
    panel(right, "b", "Monthly air temperature")
    for a, head, unit, ticks, limits in [
        (left, "rain", "mm", [0, 40, 80, 120], (0, 130)),
        (right, "temp", "°C", [18, 21, 24, 27, 30], (17, 30.5))]:
        a.set(xticks=months, xticklabels=list("JFMAMJJASOND"),
              ylim=limits, yticks=ticks, ylabel=unit, xlim=(.4, 12.6))
        peak = int(np.argmax(syn[head]))
        if head == "rain":
            a.bar(months, syn[head], width=.72,
                  color=[BLUE if i == peak else "#6D97AC" for i in range(12)])
        else:
            a.plot(months, syn[head], color=RUST, marker="o", ms=5,
                   mec="white", mew=.75, linewidth=1.8)
            a.fill_between(months, 17, syn[head], color=RUST, alpha=.065)
    series = [(BLUE, "-", "o"), (RUST, "--", "s"), (TEAL, "-.", "^"),
              (SLATE, ":", "D"), (GOLD, (0, (4, 1, 1, 1)), "v")]
    for j, (title, key, labels) in enumerate([
        ("Demand by sector", "D", legacy.SECTOR_NAMES),
        ("Availability by source", "A", legacy.SOURCE_NAMES)]):
        a = panel(ax[1, j], "cd"[j], title)
        a.set(xticks=np.arange(1, 7), xlim=(.7, 9.45), xlabel="Two-month period",
              ylabel=VOL, ylim=(0, 20700), yticks=np.arange(0, 20001, 5000))
        a.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
        a.tick_params(axis="y", labelsize=8)
        a.spines["bottom"].set_bounds(.7, 6.16)
        a.grid(False)
        a.hlines(a.get_yticks(), .7, 6.10, color=GRID, lw=.65, zorder=0)
        for i, row in enumerate(base[key]):
            col, style, marker = series[i]
            a.plot(np.arange(1, 7), row, color=col, marker=marker, ms=4,
                   ls=style, linewidth=1.25, mec="white", mew=.4)
            y = row[-1]
            if key == "D":
                y += [0, 0, 100, 600, -850][i]
            a.plot([6.08, 6.42], [row[-1], y], color=col, lw=.65)
            a.text(6.48, y, labels[i], ha="left", va="center", fontsize=8, color=col)
    save(fig, 1)


def fig2(base):
    """Plot the two triangular memberships used as worked examples."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    fig.subplots_adjust(left=.075, right=.99, bottom=.27, top=.89, wspace=.26)
    for ax, key, title, suffix, low_factor, high_factor in [
            (axes[0], "a", "Reservoir availability", "A", legacy.A_LOW[0, 0], legacy.A_UP[0, 0]),
            (axes[1], "b", "Residential demand", "D", legacy.D_LOW[0, 0], legacy.D_UP[0, 0])]:
        panel(ax, key, title)
        modal = float(base[suffix][0, 2])
        low, high = modal*low_factor, modal*high_factor
        center = (low + modal + high)/3
        span = high - low
        ax.plot([low-.09*span, low, modal, high, high+.09*span], [0, 0, 1, 0, 0],
                color=BLUE, lw=1.8)
        ax.fill([low, modal, high], [0, 1, 0], color=BLUE, alpha=.12)
        ax.axvline(center, color=RUST, ls=(0, (3.4, 2)), lw=1.6)
        ax.scatter([modal], [1], color=BLUE, edgecolor="white", s=30, linewidth=.75, zorder=4)
        ax.set(xlim=(low-.09*span, high+.09*span), ylim=(-.02, 1.1),
               xticks=[low, modal, high], yticks=[0, .5, 1], xlabel=f"Period 3 volume ({VOL})")
        ax.xaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:.1f}"))
        ax.tick_params(axis="x", labelsize=8)
        if suffix == "A":
            ax.set_ylabel("Membership")
        ax.text(.02 if suffix == "A" else .98, .88,
                f"Centroid\n{center:,.2f}", va="top", ha="left" if suffix == "A" else "right",
                transform=ax.transAxes, color=RUST, fontsize=8.7)
    fig.legend([Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=4.5),
                Line2D([], [], color=RUST, lw=1.5, ls=(0, (3, 2)))],
               ["Membership and mode", "Centroid"], ncol=2, loc="lower center",
               bbox_to_anchor=(.5, -.026))
    save(fig, 2)


METHODS = ["MS", "DE", "GA", "FHO", "TFHO"]
COLORS = dict(zip(METHODS, [SLATE, TEAL, GOLD, BLUE, RUST]))
MARKERS = dict(zip(METHODS, ["s", "^", "P", "o", "D"]))


def fig3(main):
    """Each evaluation is attached to the incumbent after that very evaluation."""
    history = read("history.csv", "scenario seed method evaluation F")
    history = history.loc[history.scenario.eq("compound")]
    case = main.loc[main.scenario.eq("compound")]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.28), sharex=True, sharey=True)
    fig.subplots_adjust(top=.90, bottom=.16, left=.09, right=.98, wspace=.13, hspace=.48)
    for index, method in enumerate(METHODS[:-1]):
        series = (history.loc[history.method.eq(method)]
                  .pivot(index="evaluation", columns="seed", values="F")
                  .sort_index().sort_index(axis=1))
        x = series.index.to_numpy()
        if not np.array_equal(x, np.arange(1, 601)) or series.isna().any().any():
            raise ValueError(f"Incomplete call-by-call history for {method}.")
        if np.any(np.diff(series.to_numpy(), axis=0) > 1e-10):
            raise ValueError(f"{method}: incumbent loss increases.")
        final = case.loc[case.method.eq(method)].set_index("seed").F.reindex(series.columns)
        np.testing.assert_allclose(series.iloc[-1], final, atol=1e-9, rtol=1e-8)
        q1, med, q3 = np.quantile(series.to_numpy(), [.25, .5, .75], axis=1)
        color = COLORS[method]
        a = panel(axes.ravel()[index], "abcd"[index], method)
        a.fill_between(x, q1, q3, step="post", alpha=.19, color=color, linewidth=0)
        a.step(x, med, where="post", color=color, lw=1.55)
        a.scatter([x[-1]], [med[-1]], color=color, s=18, zorder=3, lw=.5, edgecolor="white")
        a.set_xscale("log")
        a.set_xticks([1, 5, 20, 100, 600], labels=["1", "5", "20", "100", "600"])
        a.set_xlim(.95, 680)
        a.xaxis.set_minor_locator(mt.NullLocator())
        a.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        a.text(1, 1.045, f"Final median  {med[-1]:.4f}", ha="right", va="bottom",
               transform=a.transAxes, fontsize=8.2, color=color)
        if index % 2 == 0:
            a.set_ylabel(r"Best $F_0$ so far")
        if index >= 2:
            a.set_xlabel("Objective evaluations (log scale)")
    fig.legend([Line2D([], [], color=INK, lw=1.8), Patch(facecolor="#BDCFDA", edgecolor="none")],
               ["Median", "Interquartile range"], loc="lower center", ncol=2,
               bbox_to_anchor=(.53, -.021))
    save(fig, 3)


def _point_labels(ax, x, y, labels):
    """Find room for short direct labels without obscuring the other markers."""
    ax.figure.canvas.draw()
    points = ax.transData.transform(np.c_[x, y])
    frame = ax.bbox
    chosen = []
    for (xx, yy), label in zip(points, labels):
        w = max(21, 7.2*len(label)+2)
        h = 14
        candidates = [(11, -h/2), (-w-11, -h/2), (-.5*w, 11), (-.5*w, -h-11),
                      (8, 8), (8, -h-8), (-w-8, 8), (-w-8, -h-8)]
        def cost(xy):
            x0, y0 = xx+xy[0], yy+xy[1]
            x1, y1 = x0+w, y0+h
            boundary = sum([max(frame.xmin-x0, 0), max(x1-frame.xmax, 0),
                            max(frame.ymin-y0, 0), max(y1-frame.ymax, 0)])
            collision = sum((min(x1, bx1)-max(x0, bx0) > -3 and
                             min(y1, by1)-max(y0, by0) > -2)
                            for bx0, by0, bx1, by1 in chosen)
            occupied = np.count_nonzero((points[:, 0] > x0-7) & (points[:, 0] < x1+7)
                                        & (points[:, 1] > y0-7) & (points[:, 1] < y1+7))
            return boundary*20 + 100*(collision+occupied)
        dx, dy = min(candidates, key=cost)
        chosen.append((xx+dx, yy+dy, xx+dx+w, yy+dy+h))
        point = ax.transData.inverted().transform([xx, yy])
        ax.annotate(label, xy=point, xytext=((dx+w/2)*72/ax.figure.dpi,
                    (dy+h/2)*72/ax.figure.dpi), ha="center", va="center",
                    textcoords="offset points", color=INK, fontsize=8.1, fontweight="bold")


def fig4(main):
    """Show method means separately from the objective–index frontier for one run."""
    compound = main.loc[main.scenario.eq("compound")]
    summary = compound.groupby("method")[["F", "phi", "total_s", "search_s", "audit_s"]].mean().loc[METHODS]
    catalogue = read("archive.csv", "scenario seed rank F phi pareto eligible")
    records = catalogue.loc[(catalogue.scenario == "compound") & (catalogue.seed == 2)].copy()
    if records["rank"].nunique() != 160:
        raise ValueError("Expected 160 distinct archive ranks.")
    frontier = records.loc[records.pareto == 1].sort_values("phi")
    eligible = records.eligible == 1
    fig = plt.figure(figsize=(WIDTH, 4.82))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.24, .80], left=.105, right=.98,
                         top=.935, bottom=.095, wspace=.37, hspace=.85)
    a = panel(fig.add_subplot(gs[0, 0]), "a", "Compound means", "both")
    b = panel(fig.add_subplot(gs[0, 1]), "b", "Compound archive, seed 2", "both")
    c = panel(fig.add_subplot(gs[1, :]), "c", "Mean elapsed time per plan", "x")
    for key, row in summary.iterrows():
        a.scatter(row.phi, row.F, color=COLORS[key], marker=MARKERS[key], s=45,
                  edgecolor="white", linewidth=.55, zorder=3)
    a.margins(x=.16, y=.15)
    for flag, fill, legend in [(False, "#CBD5DB", "Outside rule"), (True, TEAL, "Eligible")]:
        part = records.loc[eligible == flag]
        b.scatter(part.phi, part.F, s=13, color=fill, marker="o" if not flag else "^",
                  linewidth=.22, edgecolor="white", alpha=.82, label=legend)
    b.plot(frontier.phi, frontier.F, color=INK, lw=1.06, drawstyle="steps-post",
           label="Frontier", zorder=3)
    b.scatter(frontier.phi, frontier.F, facecolor="none", edgecolor=INK,
              linewidth=.7, s=24, zorder=4)
    example = compound.loc[compound.seed == 2].set_index("method")
    for method in PAIR:
        row = example.loc[method]
        b.scatter(row.phi, row.F, marker=MARKERS[method], color=COLORS[method],
                  s=42, edgecolor="white", lw=.7, zorder=5)
    b.margins(x=.07, y=.09)
    for ax in [a, b]:
        ax.set_xlabel(r"Structural index $\varphi$")
        ax.set_ylabel(r"Objective $F_0$")
        ax.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        ax.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
    b.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.27), fontsize=7.6,
             handlelength=1.2, columnspacing=.74, handletextpad=.33)
    y = np.arange(len(summary))
    c.barh(y, summary.total_s, color=[COLORS[k] for k in summary.index], height=.6)
    c.set_yticks(y, labels=summary.index)
    c.invert_yaxis()
    c.set_xlim(0, summary.total_s.max()*1.32)
    c.set_xlabel("Seconds")
    c.spines["left"].set_visible(False)
    c.tick_params(axis="y", length=0)
    for i, seconds in enumerate(summary.total_s):
        c.text(seconds+summary.total_s.max()*.012, i, f"{seconds:.4g}",
               ha="left", va="center", fontsize=8.1)
    _point_labels(a, summary.phi.to_numpy(), summary.F.to_numpy(), list(summary.index))
    save(fig, 4)


def _paired_intervals(frame, column):
    """Reproduce the paired bootstrap in statistics_report.py exactly."""
    output = []
    for scenario in SCENARIOS:
        block = (frame.loc[(frame.scenario == scenario) & frame.method.isin(PAIR)]
                 .pivot(index="seed", columns="method", values=column).sort_index())
        if block.isna().any().any() or len(block) != 30:
            raise ValueError("Paired figure requires all thirty seeds.")
        diff = (block.TFHO - block.FHO).to_numpy()
        indices = np.random.default_rng(260107).integers(0, len(block), size=(10000, len(block)))
        lo, hi = np.quantile(diff[indices].mean(axis=1), [.025, .975])
        output.append([lo, diff.mean(), hi])
    return np.array(output).T


def fig5(main):
    """Display all method distributions and pair the two post-search choices explicitly."""
    patterns = dict(zip(METHODS, ["..", "///", '\\\\\\', "", "xx"]))
    def boxstyle(key):
        return dict(facecolor=to_rgba(COLORS[key], .20 if patterns[key] else .45),
                    edgecolor=COLORS[key], hatch=patterns[key], lw=.75)

    fig = plt.figure(figsize=(WIDTH, 6.18))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.05, .9], left=.13, right=.98,
                          top=.91, bottom=.085, wspace=.5, hspace=.63)
    for k, (field, heading, label) in enumerate([("F", "Final objective", r"$F_0$"),
                                                ("phi", "Structural index", r"$\varphi$")]):
        a = panel(fig.add_subplot(gs[k, :]), "ab"[k], heading)
        for idx, sc in enumerate(SCENARIOS):
            part = main.loc[main.scenario == sc]
            for m, method in enumerate(METHODS):
                values = part.loc[part.method == method, field].to_numpy()
                x = idx*6 + m
                col = COLORS[method]
                a.boxplot([values], positions=[x], widths=.63, patch_artist=True,
                          showfliers=True, whis=1.5, manage_ticks=False,
                          boxprops=boxstyle(method),
                          whiskerprops=dict(color=col, lw=1), capprops=dict(color=col, lw=1),
                          medianprops=dict(color=INK, lw=1.35),
                          flierprops=dict(marker="o", markeredgecolor=col, markerfacecolor="none",
                                          markeredgewidth=.75, markersize=3))
        for sep in [5, 11]:
            a.axvline(sep, lw=.65, color=GRID)
        a.set(xlim=(-.85, 16.85), ylabel=label, xticks=[2, 8, 14], xticklabels=SCNAMES)
        a.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        b = panel(fig.add_subplot(gs[2, k]), "cd"[k], f"Paired change in {label}", "x")
        lo, mean, hi = _paired_intervals(main, field)
        b.axvline(0, color=MUTED, lw=.9, ls=(0, (3, 2)))
        b.errorbar(mean, np.arange(3), xerr=[mean-lo, hi-mean], color=BLUE, ecolor=BLUE,
                   fmt="o", ms=5.5, capsize=3.5, elinewidth=1.5, markeredgecolor="white",
                   markeredgewidth=1)
        b.set(ylim=(2.52, -.52), yticks=np.arange(3), yticklabels=SCNAMES,
              xlabel="TFHO − FHO")
        b.margins(x=.14)
        b.xaxis.set_major_locator(mt.MaxNLocator(nbins=4))
    fig.legend([Patch(**boxstyle(key)) for key in METHODS], METHODS,
               loc="upper center", bbox_to_anchor=(.545, 1.025), ncol=5, handlelength=1.1)
    save(fig, 5)


def fig6(main):
    """Single-run persistence, conditional null and pooled visual comparison."""
    bars = read("intervals.csv", "scenario seed method birth death lifetime")
    null = read("null.csv", "scenario seed method rep max_life")
    runs = main.loc[main.method.isin(PAIR)].copy()
    sample = runs.loc[(runs.scenario == "compound") & (runs.seed == 2)].set_index("method")
    groups, null_bands = {}, {}
    for name in PAIR:
        part = bars.loc[(bars.scenario == "compound") & (bars.seed == 2)
                        & (bars.method == name)].sort_values("lifetime", ascending=False)
        np.testing.assert_allclose(part.death - part.birth, part.lifetime,
                                   rtol=1e-6, atol=1e-9)
        groups[name] = part
        dist = null.loc[(null.scenario == "compound") & (null.seed == 2)
                        & (null.method == name), "max_life"].dropna()
        if len(dist) != 199:
            raise ValueError(f"Missing null maximum lifetimes for {name}.")
        null_bands[name] = np.quantile(dist, [.025, .975])
    together = pd.concat(groups.values(), ignore_index=True)
    bmin, dmax = ((together.birth.min(), together.death.max()) if len(together)
                  else (0., 1.))
    width = max(dmax - bmin, .05)
    left, right = max(0, bmin-.09*width), dmax+.09*width
    upper = max(right, max(list(null_bands[k])[1] for k in PAIR) + bmin + .20*width)
    lines = ["-", "--", ":"]
    fig, grid = plt.subplots(3, 2, figsize=(WIDTH, 7.35))
    fig.subplots_adjust(left=.10, right=.965, bottom=.10, top=.96, wspace=.36, hspace=.67)
    max_amp = max(together.lifetime.max()/2 if len(together) else 0, .001)
    for i, name in enumerate(PAIR):
        records = groups[name]
        lo, hi = null_bands[name]
        x = np.linspace(left, right, 501)
        ax = panel(grid[0, i], "ab"[i], f"{name}  H₁ intervals", "both")
        ax.fill_between(x, x + lo, x + hi, facecolor="#DCE4EB", edgecolor="#ACBDC8", lw=.5)
        ax.plot(x, x, color=MUTED, lw=1, ls=(0, (4, 2)))
        ax.scatter(records.birth, records.death, color=COLORS[name], marker=MARKERS[name],
                   s=40, edgecolors="white", linewidths=.65, zorder=4)
        ax.set(xlim=(left, right), ylim=(left, upper), xlabel="Birth", ylabel="Death")
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_major_locator(mt.MaxNLocator(nbins=5))
        intervals = list(zip(records.birth, records.death))
        xx, levels = legacy.persistence_landscape(intervals, k_max=3)
        np.testing.assert_allclose(np.trapezoid(levels.sum(axis=0), xx),
                                   sample.at[name, "area"], atol=1e-9, rtol=1e-5)
        landscape = panel(grid[1, i], "cd"[i], f"{name}  landscape")
        for layer, values in enumerate(levels):
            landscape.plot(xx, values, color=[COLORS[name], TEAL, INK][layer], lw=1.4,
                           ls=lines[layer], label=r"$\lambda_{" + str(layer+1) + "}$")
        landscape.set(xlim=(left, right), ylim=(0, max_amp*1.14),
                      xlabel="Filtration distance", ylabel="Amplitude")
        landscape.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
        landscape.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
        if not len(intervals):
            for aa in [landscape, ax]:
                aa.text(.5, .5, "No positive H₁ intervals", fontsize=8.2, ha="center",
                        va="center", transform=aa.transAxes)
    ax = panel(grid[2, 0], "e", "H₁ lifetimes by rank", "x")
    n_features = max(1, *(len(groups[method]) for method in PAIR))
    dbar = .45
    for i, method in enumerate(PAIR):
        values = groups[method].lifetime.to_numpy()
        y = np.arange(len(values)) + (i-.5)*dbar
        ax.barh(y, values, height=dbar*.76, edgecolor=COLORS[method], lw=.7,
                facecolor=COLORS[method] if i == 0 else to_rgba(COLORS[method], .14))
        for yy, val in zip(y, values):
            ax.text(val + .037*max_amp, yy, f"{val:.4f}", fontsize=7.75 if n_features <= 7 else 7,
                    ha="left", va="center", color=COLORS[method])
    ax.set(xlim=(0, max_amp*2.79), ylim=(n_features-.5, -.5), xlabel="Death − birth",
           yticks=np.arange(n_features), yticklabels=[str(i+1) for i in range(n_features)])
    ax.xaxis.set_major_locator(mt.MaxNLocator(nbins=4))
    scatter = panel(grid[2, 1], "f", "All paired runs", "both")
    for name in PAIR:
        for j, scenario in enumerate(SCENARIOS):
            part = runs[(runs.scenario == scenario) & (runs.method == name)]
            scatter.scatter(part.phi, part.area * 1e4, marker=["o", "s", "^"][j], s=17,
                            facecolors=COLORS[name] if name == "FHO" else "none",
                            edgecolors=COLORS[name], linewidth=.75, alpha=.73)
    scatter.set(xlabel=r"Structural index $\varphi$", ylabel=r"Area $\times\,10^4$")
    scatter.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
    scatter.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
    handles = [Line2D([], [], color=INK, ls="-", lw=1.4, label=r"$\lambda_1$"),
               Line2D([], [], color=TEAL, ls="--", lw=1.4, label=r"$\lambda_2$"),
               Line2D([], [], color=INK, ls=":", lw=1.4, label=r"$\lambda_3$")]
    fig.legend(handles=[Patch(facecolor="#DCE4EB", edgecolor="#ACBDC8",
                              label="95% null range of maximum lifetime")] + handles,
               loc="upper center", bbox_to_anchor=(.53, 1.066), ncol=4, fontsize=8.2)
    handles = [Line2D([], [], marker="o", color=BLUE, lw=0, ms=5.5, label="FHO"),
               Line2D([], [], marker="o", mec=RUST, mfc="none", lw=0, ms=5.5, label="TFHO")]
    for k, title in enumerate(SCNAMES):
        handles += [Line2D([], [], marker=["o", "s", "^"][k], color=MUTED,
                           lw=0, ms=5.5, label=title)]
    fig.legend(handles=handles, loc="lower center", ncol=5, handlelength=1.0,
               bbox_to_anchor=(.53, -.009), fontsize=8.4)
    save(fig, 6)


def fig7():
    """Annual volumes use identical colour limits. Totals use the unrounded arrays."""
    with np.load(DATA / "allocations.npz", allow_pickle=False) as store:
        annual = np.array([store[f"compound_2_{key}"] for key in PAIR])
    if annual.shape != (2, 4, 5, 6) or not np.isfinite(annual).all() or annual.min() < -1e-9:
        raise ValueError("Invalid source-sector allocations in the example run.")
    totals = annual.sum(axis=3)
    vmax = np.ceil(totals.max() / 5000) * 5000
    if vmax <= 0:
        raise ValueError("No volume in either allocation.")
    palette = LinearSegmentedColormap.from_list(
        "sequential", ["#F4F8FA", "#BCDCD9", "#599DAD", "#2D617F", "#12344F"])
    fig = plt.figure(figsize=(WIDTH, 5.94))
    grid = fig.add_gridspec(3, 2, left=.16, right=.88, top=.95, bottom=.085,
                            height_ratios=[1, 1, 1.14], width_ratios=[18, .65],
                            wspace=.11, hspace=.77)
    columns = ["Residential", "Industrial", "Commercial", "Public services", "Urban green"]
    for k, name in enumerate(PAIR):
        ax = panel(fig.add_subplot(grid[k, 0]), "ab"[k], f"{name}  annual allocation", None)
        im = ax.pcolormesh(np.arange(6)-.5, np.arange(5)-.5, totals[k], cmap=palette,
                           shading="flat", vmin=0, vmax=vmax, edgecolor="white", linewidth=1.25)
        ax.invert_yaxis()
        for (i, j), value in np.ndenumerate(totals[k]):
            txt = f"{value:,.0f}" if value >= .5 or value == 0 else "<1"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.8,
                    color="white" if value/vmax >= .53 else INK)
        ax.set(xticks=np.arange(5), xticklabels=columns, yticks=np.arange(4),
               yticklabels=legacy.SOURCE_NAMES)
        ax.tick_params(which="both", length=0)
        ax.tick_params(axis="x", labelsize=8.3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(grid[0:2, 1]))
    cb.solids.set_rasterized(False)
    cb.set_label(f"Annual volume ({VOL})")
    cb.ax.yaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
    cb.outline.set_visible(False)
    ax = panel(fig.add_subplot(grid[2, :]), "c", "Annual totals by source", "x")
    volume = totals.sum(axis=2)
    peak = volume.max()
    for k, name in enumerate(PAIR):
        y = np.arange(4) + (k-.5)*.35
        ax.barh(y, volume[k], height=.32, color=COLORS[name], label=name)
        for yy, xx in zip(y, volume[k]):
            ax.text(xx+.013*peak, yy, f"{xx:,.0f}", ha="left", va="center", fontsize=8.2)
    ax.set(xlim=(0, 1.23*peak), ylim=(3.5, -.5), yticks=np.arange(4),
           yticklabels=legacy.SOURCE_NAMES, xlabel=f"Annual volume ({VOL})")
    ax.xaxis.set_major_locator(mt.MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.02), ncol=2,
              handlelength=1.1, fontsize=8.4)
    save(fig, 7)


def main(numbers=range(1, 8)):
    """Regenerate selected figures. All source values are read before plotting."""
    numbers = sorted(set(numbers))
    if 1 in numbers or 2 in numbers:
        base = legacy.build_case_data("baseline", use_fuzzy=False, seed=42)
    if any(num in numbers for num in (3, 4, 5, 6)):
        records = read("main.csv", "scenario seed method F phi area search_s audit_s total_s")
        if len(records) != 450 or records.duplicated(["scenario", "seed", "method"]).any():
            raise ValueError("Expected exactly 450 distinct scenario–seed–method records.")
    for num in numbers:
        if num <= 2:
            {1: fig1, 2: fig2}[num](base)
        elif num <= 6:
            {3: fig3, 4: fig4, 5: fig5, 6: fig6}[num](records)
        else:
            fig7()
        print(f"Saved Figure {num} to {OUT}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, default=list(range(1, 8)),
                        choices=range(1, 8), help="Select figures to regenerate, e.g. --figures 1 2")
    main(parser.parse_args().figures)
