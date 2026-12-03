"""Draw every result figure from the saved runs. Output: results/figures/<name>.pdf.

control_l63, control_hm   the run without control, MPC and RL over the test, and a zoom
mpc_ablations             no control, MPC with longer horizons and more forecasts, and RL: exits, time outside, model steps
rl_learning               the RL policy after every update of one training run, with a table of some of them
rl_runs_l63, rl_runs_hm   the test of the 20 RL training runs, one small panel per run
wall_clock_time           the computing time of MPC and RL against the length of control

Style: MPC is blue, RL orange, and the run without control grey. Runs over time show only the test period, in time
steps from its start (Lorenz-63: steps of 0.01 time units, Holton-Mass: days). The black dashed line is the boundary of
the target regime. Figures are 165 mm wide, the text width of the paper, and text is 8 to 10 pt. Exits and time outside
are counted once per time step.

Usage: python plotting/plot_figures.py               all figures (about 15 seconds)
       python plotting/plot_figures.py rl_learning   only the figures you name
"""

import json
import os
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")  # the same image on every computer
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from scipy.signal import find_peaks

from weather_control.settings import DAY, HM_THRESHOLD, L63_THRESHOLD
from weather_control.testbed import DATA, REPO, RUNS, exits

FIGURES = os.path.join(REPO, "results", "figures")
BLUE, ORANGE, GREY, LIGHT = "#0072B2", "#D95F02", "0.35", "0.78"
WIDTH = 165 / 25.4  # inches
SMALL, LETTER = 8, 10  # text sizes (pt); the rest is 9 pt
LINE = 0.35  # width of the whole-run lines (pt)
plt.rcParams.update(
    {
        "font.size": 9,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)
# every: draw one model step in `every`. *_ylim: y limits in the control, rl_learning and rl_runs figures.
L63 = dict(
    name="l63",
    title="Lorenz-63",
    threshold=L63_THRESHOLD,
    interval=1,
    main_horizon=100,
    horizon_unit="steps",
    digits=0,
    every=1,
    xlabel="Steps",
    ylabel="$X$",
    xticks=[0, 5000, 10000],
    yticks=[-20, -10, 0, 10, 20],
    control_ylim=(-22, 26),
    learning_ylim=(-26, 30),
    runs_ylim=(-6, 26),
    runs_yticks=[0, 10, 20],
)
HM = dict(
    name="hm",
    title="Holton–Mass",
    threshold=HM_THRESHOLD,
    interval=DAY,
    main_horizon=15,
    horizon_unit="days",
    digits=1,
    every=10,
    xlabel="Days",
    ylabel="$U_{30}$ (m s$^{-1}$)",
    xticks=[0, 5000, 10000],
    yticks=[-20, 0, 20, 40, 60, 80],
    control_ylim=(-40, 100),
    learning_ylim=(-40, 100),
    runs_ylim=(0, 128),
    runs_yticks=[0, 50, 100],
)


# ---------------------------------------------------------------------------------------------------- reading runs
def load_case(style):
    """A model's style, and its run without control: free (X or U30 at every model step), k0 (the model step at which the
    test starts) and t (the time of every model step, in time steps from the start of the test)."""
    if style["name"] == "l63":
        d = np.load(os.path.join(DATA, "lorenz63.npz"))
        free = d["states"][:, 0]
    else:
        d = np.load(os.path.join(DATA, "holton_mass.npz"))
        free = d["u30"].astype(float)
    k0 = int(d["test_start_index"])
    return SimpleNamespace(t=(np.arange(len(free)) - k0) / style["interval"], free=free, k0=k0, **style)


def load_run(name):
    """A saved run: regime (X or U30 after every model step), the fraction of time steps perturbed, and model steps."""
    r = np.load(os.path.join(RUNS, name + ".npz"))
    perturbed = np.any(r["perturbation"] != 0, axis=1).mean()
    return SimpleNamespace(regime=r["regime"].astype(float), perturbed=perturbed, model_steps=float(r["model_steps"]))


def main_runs(case):
    """The MPC and RL runs of the main text."""
    return load_run(f"mpc_grampc_{case.name}_H{case.main_horizon}_M10"), load_run(f"rl_{case.name}_s10")


def outside(case, regime):
    """Outside the target regime or not, at every time step."""
    return regime[case.interval - 1 :: case.interval] < case.threshold


# --------------------------------------------------------------------------------------------------- drawing pieces
def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, f"{name}.pdf"), dpi=600)
    plt.close(fig)
    print(f"results/figures/{name}.pdf")


def note(ax, text, xy, offset, **kwargs):
    """Text at xy (fractions of the axes), moved by offset (points)."""
    style = dict(fontsize=SMALL, xycoords="axes fraction", textcoords="offset points")
    return ax.annotate(text, xy, xytext=offset, **{**style, **kwargs})


def label(ax, letter, name=None):
    """Panel letter and name in the top-left corner."""
    note(ax, letter, (0, 1), (4, -4), va="top", fontweight="bold", fontsize=LETTER)
    if name:
        note(ax, name, (0, 1), (16, -5), va="top", fontsize=None)


def corner_note(ax, lines):
    """Numbers in the bottom-right corner."""
    note(ax, "\n".join(lines), (1, 0), (-4, 4), ha="right", va="bottom")


def scientific(x):
    """2.55e6 -> '2.6 x 10^6'; halves are rounded up."""
    e = int(np.floor(np.log10(x)))
    return rf"{np.floor(x / 10**e * 10 + 0.5 + 1e-9) / 10:.1f} $\times$ 10$^{{{e}}}$"


def count(n):
    return f"{n} exit{'' if n == 1 else 's'}"


def draw_run(ax, case, regime, color, ylim, narrow=True):
    """One run over the test. regime None: no control. narrow: keep the end tick labels inside the panel."""
    t, free, k0, every = case.t, case.free, case.k0, case.every
    style = dict(lw=LINE, rasterized=True)
    ax.plot(t[k0::every], free[k0::every], color=GREY if regime is None else LIGHT, **style)
    if regime is not None:
        t_run = t[k0] + np.arange(1, len(regime) + 1) / case.interval
        x, y = t_run[every - 1 :: every], regime[every - 1 :: every]
        ax.plot(np.r_[t[k0], x], np.r_[free[k0], y], color=color, **style)
    ax.axhline(case.threshold, color="k", ls="--", lw=0.5)
    ax.set_xlim(t[k0], t[-1])
    ax.set_ylim(*ylim)
    ax.set_xticks(case.xticks)
    labels = ax.set_xticklabels([f"{v:,}" for v in case.xticks])
    if narrow:
        labels[0].set_horizontalalignment("left")
        labels[-1].set_horizontalalignment("right")
    ax.set_yticks(case.yticks)
    ax.set_xlabel(case.xlabel)


# ------------------------------------------------------------------------------------------------- control figures
def control_figure(case, zoom):
    """(a) no control, (b) MPC and (c) RL over the test; (d) is empty, with the time axis of the zoom."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 105 / 25.4))
    mpc, rl = (run.regime for run in main_runs(case))
    panels = zip(axes.ravel(), "abc", ("No control", "MPC", "RL"), (None, mpc, rl), (GREY, BLUE, ORANGE))
    for ax, letter, name, regime, color in panels:
        draw_run(ax, case, regime, color, case.control_ylim, narrow=False)
        ax.set_xlabel(case.xlabel)
        ax.set_ylabel(case.ylabel)
        label(ax, letter, name)
    ax = axes[1, 1]
    ax.set_xlim(*zoom)
    ax.set_xlabel(case.xlabel)
    ax.set_ylabel(case.ylabel)
    label(ax, "d")
    return fig, ax, mpc, rl


def control_l63():
    case, zoom = load_case(L63), (2000, 2300)  # the window of 300 time steps where MPC and RL are closest
    fig, ax, mpc, rl = control_figure(case, zoom)
    t = case.t[case.k0] + np.arange(1, len(mpc) + 1) / case.interval
    shown = (t >= zoom[0]) & (t <= zoom[1])
    ax.plot(t[shown], mpc[shown], color=BLUE, lw=1.6, label="MPC")
    ax.plot(t[shown], rl[shown], color=ORANGE, lw=0.8, label="RL")
    ax.axhline(case.threshold, color="k", ls="--", lw=0.5)
    # period and range of MPC's loop, after the first 2,000 time steps of the test
    late = t > case.t[case.k0] + 2000
    peaks, _ = find_peaks(np.where(late, mpc, -np.inf), prominence=1.0)
    troughs, _ = find_peaks(np.where(late, -mpc, -np.inf), prominence=1.0)
    period, high, low = np.median(np.diff(peaks)) / case.interval, mpc[peaks].mean(), mpc[troughs].mean()
    arrow = dict(arrowstyle="<|-|>", mutation_scale=6, lw=0.6, color="k", shrinkA=0, shrinkB=0)
    top = t[peaks[(t[peaks] > zoom[0] + 30) & (t[peaks] < zoom[1])]]  # the peaks in the window
    ax.vlines((top[0], top[0] + period), high + 0.3, high + 2, color="k", lw=0.5, ls=":")
    ax.annotate("", xy=(top[0] + period, high + 2), xytext=(top[0], high + 2), arrowprops=arrow)
    ax.text(top[0] + period / 2, high + 2.5, f"period {period:.0f} steps", ha="center", va="bottom")
    ax.annotate("", xy=(top[2], high), xytext=(top[2], low), arrowprops=arrow)
    for y in (high, low):
        ax.axhline(y, color="0.4", lw=0.6, ls="--", zorder=0)
        place = dict(xycoords=("axes fraction", "data"), va="center", fontsize=None, annotation_clip=False)
        note(ax, f"$X$ = {y:.1f}", (1, y), (3, 0), **place)
    ax.set_xticks(np.arange(zoom[0], zoom[1] + 1, 100), [f"{v:,}" for v in range(zoom[0], zoom[1] + 1, 100)])
    ax.set_ylim(-4, 20)
    ax.legend(frameon=False, loc="lower left", ncol=2)
    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    save(fig, "control_l63")


def control_hm():
    """Panel d: around a first fall without control, the controlled runs follow their own path in the strong vortex. The
    arrow spans the time steps from the fall to the first time step at which both controlled runs are again within
    1 m/s of the run without control, after it has returned to the strong vortex. All runs share the same forcing."""
    case, zoom = load_case(HM), (2_250, 2_850)  # time steps from the start of the test
    fig, ax, mpc, rl = control_figure(case, zoom)
    first, last = case.k0 + zoom[0] * DAY, case.k0 + zoom[1] * DAY  # model steps
    ax.plot(case.t[first:last], case.free[first:last], color=LIGHT, lw=0.8, label="No control")
    t = case.t[case.k0] + np.arange(1, len(mpc) + 1) / case.interval
    shown = slice(first - case.k0, last - case.k0)
    ax.plot(t[shown], mpc[shown], color=BLUE, lw=1.6, label="MPC")
    ax.plot(t[shown], rl[shown], color=ORANGE, lw=0.8, label="RL")
    ax.axhline(case.threshold, color="k", ls="--", lw=0.5)
    # daily values: index d - 1 is time step d
    free = case.free[case.k0 + DAY :: DAY][: len(mpc) // DAY]
    mpc_d, rl_d = mpc[DAY - 1 :: DAY], rl[DAY - 1 :: DAY]
    out = free < case.threshold
    falls = np.flatnonzero(out[1:] & ~out[:-1]) + 2  # time steps when the run without control leaves
    returns = np.flatnonzero(~out[1:] & out[:-1]) + 2  # time steps when it is back above the threshold
    fall = int(falls[(falls > zoom[0]) & (falls < zoom[1])][0])
    back = int(returns[(returns > fall) & (returns < zoom[1])][-1])
    close = (np.abs(mpc_d - free) < 1) & (np.abs(rl_d - free) < 1)
    rejoin = back + int(np.argmax(close[back - 1 :]))
    y = 76
    tops = [max(mpc_d[d - 1], rl_d[d - 1], free[d - 1]) for d in (fall, rejoin)]
    ax.vlines((fall, rejoin), np.array(tops) + 2, y, color="k", lw=0.5, ls=":")
    arrow = dict(arrowstyle="<|-|>", mutation_scale=6, lw=0.6, color="k", shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(rejoin, y), xytext=(fall, y), arrowprops=arrow)
    ax.text((fall + rejoin) / 2, y + 1.5, f"{rejoin - fall} days", ha="center", va="bottom")
    ax.set_ylim(-35, 92)
    ax.set_yticks([-20, 0, 20, 40, 60, 80])
    ticks = np.arange(2_300, zoom[1] + 1, 100)
    ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
    ax.legend(frameon=False, loc="lower left", ncol=3, bbox_to_anchor=(0.0, -0.02))
    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    save(fig, "control_hm")
    print(f"control_hm: fall at day {fall:,}, back above the threshold at {back:,}, rejoined at {rejoin:,}")


# ------------------------------------------------------------------------------------------------- MPC ablations
def strip(case, regime, bins=1000):
    """Outside or not in `bins` equal pieces of the test: a piece is outside if any of its time steps is."""
    out = outside(case, regime)
    return out[: len(out) // bins * bins].reshape(bins, -1).max(1)


def percent_outside(v):
    """One decimal, two below 1% (0.16%)."""
    return f"{v:.2f}%" if 0 < v < 1 else f"{v:.1f}%"


def mpc_ablations():
    """One table per model, one row per setting: no control, MPC with longer horizons H (M = 10), MPC with more
    forecasts M, and RL. Each row has a strip of the test (dark: outside the target regime), the exits, the time
    outside, and the model steps (MPC in the test, RL in training) as a bar on a log axis."""
    settings = {
        "l63": [(10, 10, 1), (50, 10, 1), (100, 10, 1), (50, 20, 2), (50, 50, 2)],
        "hm": [(5, 10, 1), (10, 10, 1), (15, 10, 1), (10, 20, 2), (10, 50, 2)],
    }
    x_method, x_h, x_m, s0, s1, x_exits, x_out, b0, b1 = 3.0, 18.5, 25.5, 29.5, 63.5, 69.0, 77.5, 81.5, 99.5
    log0, log1 = 6.0, 10.0

    def bar_x(v):
        return b0 + (np.log10(v) - log0) / (log1 - log0) * (b1 - b0)

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 120 / 25.4), gridspec_kw=dict(hspace=0.3))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.93, bottom=0.07)
    for ax, style, letter in zip(axes, (L63, HM), "ab"):
        case = load_case(style)
        free = case.free[case.k0 + 1 :]
        rows = [("No control", "", "", free, None, 0)]
        for H, M, group in settings[case.name]:
            run = load_run(f"mpc_grampc_{case.name}_H{H}_M{M}")
            rows.append(("MPC", H, M, run.regime, run.model_steps, group))
        rl = main_runs(case)[1]
        rows.append(("RL", "", "", rl.regime, rl.model_steps, 3))
        n = len(rows)
        ax.set_xlim(0, 100)
        ax.set_ylim(n - 0.5, -1.25)
        ax.axis("off")
        y_head = -0.95
        ax.text(-3.0, y_head, letter, fontweight="bold", fontsize=LETTER, va="center")
        ax.text(x_method, y_head, case.title, va="center")
        ax.text(x_h, y_head, "$H$", ha="center", va="center")
        ax.text(x_m, y_head, "$M$", ha="center", va="center")
        ax.text(
            (s0 + s1) / 2, y_head, f"test period, 10,000 {case.horizon_unit}, dark = outside", ha="center", va="center"
        )
        ax.text(x_exits, y_head, "exits", ha="center", va="center")
        ax.text(x_out, y_head, "outside", ha="center", va="center")
        ax.text((b0 + b1) / 2, y_head, "model steps", ha="center", va="center")
        ax.plot([0, 100], [-0.55, -0.55], color="0.2", lw=0.6)
        for e in range(int(log0), int(log1) + 1):
            ax.plot([bar_x(10.0**e)] * 2, [-0.5, n - 0.5], color="0.88", lw=0.5, zorder=0)
            ax.text(bar_x(10.0**e), n - 0.42, f"10$^{{{e}}}$", ha="center", va="top", fontsize=SMALL, color="0.35")
        for i, (method, H, M, regime, steps, group) in enumerate(rows):
            color = {0: GREY, 1: BLUE, 2: BLUE, 3: ORANGE}[group]
            if i > 0 and group != rows[i - 1][5]:
                ax.plot([0, 100], [i - 0.5, i - 0.5], color="0.75", lw=0.4)
            ax.text(x_method, i, method, va="center", color=color)
            ax.text(x_h, i, H, ha="center", va="center")
            ax.text(x_m, i, M, ha="center", va="center")
            out = outside(case, regime)
            ax.imshow(
                strip(case, regime)[None, :].astype(float),
                extent=(s0, s1, i + 0.32, i - 0.32),
                aspect="auto",
                cmap="Greys",
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ax.add_patch(Rectangle((s0, i - 0.32), s1 - s0, 0.64, fill=False, lw=0.4, ec="0.5"))
            ax.text(x_exits, i, str(exits(out)), ha="center", va="center")
            ax.text(x_out, i, percent_outside(100 * out.mean()), ha="center", va="center")
            if steps is None:
                ax.text((b0 + b1) / 2, i, "none", ha="center", va="center", color=GREY)
            else:
                ax.add_patch(Rectangle((b0, i - 0.22), bar_x(steps) - b0, 0.44, color=color, lw=0))
                e = int(np.floor(np.log10(steps)))
                mantissa = np.floor(steps / 10**e * 10 + 0.5 + 1e-9) / 10  # halves rounded up, as scientific()
                ax.text(bar_x(steps) + 0.6, i, f"{mantissa:.1f}e{e}", va="center", fontsize=SMALL)
        for group, name in ((1, "longer $H$"), (2, "more $M$")):
            index = [i for i, row in enumerate(rows) if row[5] == group]
            y0, y1 = index[0] - 0.35, index[-1] + 0.35
            ax.plot([1.2, 0.6, 0.6, 1.2], [y0, y0, y1, y1], color=BLUE, lw=0.6, clip_on=False)
            ax.text(9.5, (y0 + y1) / 2, name, va="center", fontsize=SMALL, color=BLUE)
    save(fig, "mpc_ablations")


# ---------------------------------------------------------------------------------------------------------- RL
def rl_learning():
    """One RL training run (seed 10) per model. Left, a track: the time outside of the policy after every update (bars,
    square-root axis) with the run without control (dashed), and how often each policy perturbs, against the model steps
    used in training (bottom) and the updates (top). Rings mark the policies of the table. Right, a table of those
    policies: exits (shaded by their number), time outside and perturbed."""
    rows = (
        dict(style=L63, letters="ab", updates=(1, 5, 20, 36, 39, 75), power=6, ticks=[0, 1, 2], every=25),
        dict(style=HM, letters="cd", updates=(1, 5, 6, 15, 40), power=7, ticks=[0, 2, 4, 6], every=10),
    )
    data = []
    for row in rows:
        case = load_case(row["style"])
        d = np.load(os.path.join(RUNS, f"rl_{case.name}_s10_updates.npz"))
        out = np.array([outside(case, regime.astype(float)) for regime in d["update_regime"]])
        data.append(
            dict(
                case=case,
                steps=d["update_model_steps"],
                exits=np.array([exits(o) for o in out]),
                outside=100 * out.mean(axis=1),
                perturbed=100 * d["update_perturbed"],
                no_control=100 * outside(case, case.free[case.k0 + 1 :]).mean(),
            )
        )
    most = max(d["exits"][k - 1] for row, d in zip(rows, data) for k in row["updates"])

    def tint(n):
        """White for no exits, then lighter to darker orange up to the most exits in the tables."""
        if n == 0:
            return (1.0, 1.0, 1.0)
        t = 0.18 + 0.67 * n / most
        return tuple(1 + t * (np.array(to_rgb(ORANGE)) - 1))

    def pct(v):
        return f"{v:.1f}%" if v < 99.95 else "100%"

    fig = plt.figure(figsize=(WIDTH, 120 / 25.4))
    root = (lambda v: np.sqrt(np.clip(v, 0, None)), np.square)
    track_x0, track_x1, table_x0, table_x1 = 0.095, 0.585, 0.66, 0.995
    tops = []
    for row, d, (yb, yt) in zip(rows, data, [(0.58, 0.88), (0.08, 0.38)]):
        case, x = d["case"], d["steps"] / 10 ** row["power"]
        dx, h = x[0], yt - yb
        a1 = fig.add_axes([track_x0, yt - 0.55 * h, track_x1 - track_x0, 0.55 * h])
        a2 = fig.add_axes([track_x0, yb, track_x1 - track_x0, 0.33 * h], sharex=a1)

        a1.set_yscale("function", functions=root)
        a1.bar(x, d["outside"], width=0.72 * dx, color=ORANGE, lw=0, zorder=2)
        a1.axhline(d["no_control"], color="0.55", lw=0.7, ls=(0, (4, 2.5)), zorder=1)
        a1.text(x[-1] + 0.5 * dx, d["no_control"] * 1.08, "no control", color=GREY, ha="right", va="bottom")
        a1.set_ylim(0, 100)
        a1.set_yticks([0, 10, 100], ["", "10", "100"])
        a1.set_ylabel("time\noutside (%)", linespacing=0.95)

        a2.plot(x, d["perturbed"], "-", color="0.55", lw=0.6, zorder=2)
        a2.plot(x, d["perturbed"], "o", ms=1.7, color="0.3", mew=0, zorder=3)
        a2.set_ylim(0, 105)
        a2.set_yticks([0, 50, 100], ["", "", "100"])
        a2.set_ylabel("perturbed (%)")
        a2.set_xlim(0, x[-1] + dx)
        a2.set_xticks(row["ticks"])
        a2.set_xlabel(f"model steps used in training (10$^{row['power']}$)")
        for ax in (a1, a2):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(0.5)
            ax.tick_params(width=0.5, length=2.5)
            ax.yaxis.set_label_coords(-0.085, 0.5)
        plt.setp(a1.get_xticklabels(), visible=False)
        a1.tick_params(axis="x", length=0)

        # top axis: updates, one minor tick per update, at the positions of the bars
        top = a1.secondary_xaxis("top", functions=(lambda v, s=dx: v / s, lambda u, s=dx: u * s))
        top.xaxis.set_minor_locator(MultipleLocator(1))
        top.set_xticks(np.arange(row["every"], len(x) + 1, row["every"]))
        top.tick_params(axis="x", which="major", pad=1.5)
        top.tick_params(axis="x", which="minor", length=1.3, width=0.4)
        top.set_xlabel("updates", labelpad=3)
        top.spines["top"].set_linewidth(0.5)

        # rings and update numbers of the policies in the table
        for k in row["updates"]:
            i, share = k - 1, d["outside"][k - 1]
            for ax, y in ((a1, share), (a2, d["perturbed"][i])):
                ax.plot(x[i], y, "o", ms=5.0, mfc="none", mec="k", mew=0.6, clip_on=False, zorder=5)
            if share > 50:
                a1.text(x[i] + 1.3 * dx, share, str(k), color=ORANGE, va="center")
            elif share == 0 and d["outside"][i - 1] > 0:
                a1.text(x[i] + 0.9 * dx, 1.6, str(k), color=ORANGE, va="bottom")
            else:
                a1.text(x[i], np.square(np.sqrt(share) + 1.25), str(k), color=ORANGE, ha="center", va="bottom")

        # the table, in row units
        n = len(row["updates"])
        t = fig.add_axes([table_x0, yb, table_x1 - table_x0, h])
        t.axis("off")
        t.set_xlim(0, 100)
        t.set_ylim(n - 0.5, -0.5)
        x_up, x_ex, x_out, x_pe = 10, 36, 69, 100
        for xx, text, ha in (
            (x_up, "update", "center"),
            (x_ex, "exits", "center"),
            (x_out, "time\noutside", "right"),
            (x_pe, "perturbed", "right"),
        ):
            t.text(xx, -0.75, text, ha=ha, va="baseline", linespacing=0.95, clip_on=False)
        t.plot([0, 100], [-0.5, -0.5], color="0.2", lw=0.6)
        for j, k in enumerate(row["updates"]):
            i, yy = k - 1, j + 0.2
            color = tint(d["exits"][i])
            t.add_patch(Rectangle((x_ex - 7, j - 0.31), 14, 0.62, fc=color, ec="0.8", lw=0.3))
            light = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            t.text(x_up, yy, str(k), ha="center", va="baseline", color=ORANGE)
            t.text(x_ex, yy, str(d["exits"][i]), ha="center", va="baseline", color="white" if light < 0.55 else "k")
            t.text(x_out, yy, pct(d["outside"][i]), ha="right", va="baseline")
            t.text(x_pe, yy, pct(d["perturbed"][i]), ha="right", va="baseline")
            if j > 0:
                t.plot([0, 100], [j - 0.5, j - 0.5], color="0.88", lw=0.4)
        t.plot([0, 100], [n - 0.5, n - 0.5], color="0.2", lw=0.6)

        tops.append((top, case.title, row["letters"]))

    # letters and the model names on the baseline of the update axis label
    fig.canvas.draw()
    to_figure = fig.transFigure.inverted()
    for top, title, letters in tops:
        y_text = to_figure.transform(top.xaxis.label.get_window_extent().p0)[1]
        fig.text(track_x0 - 0.085, y_text, letters[0], fontweight="bold", fontsize=LETTER, va="bottom")
        fig.text(track_x0 - 0.06, y_text, title, va="bottom")
        fig.text(table_x0 - 0.012, y_text, letters[1], fontweight="bold", fontsize=LETTER, va="bottom")
    save(fig, "rl_learning")


def rl_runs(style, shown=20):
    """The test of the 20 RL training runs (seeds 1 to 20, left to right, then down), once per time step. Each panel gives
    the run's seed (left) and how often it perturbs (right). A failed run would have a grey panel, its exits, and black
    lines while it is outside."""
    case = load_case(style)
    fig, axes = plt.subplots(4, 5, figsize=(WIDTH, 90 / 25.4), sharex=True, sharey=True)
    t = case.t[case.k0 + 1 :][case.interval - 1 :: case.interval]
    low, high = case.runs_ylim
    for n, ax in zip(range(1, shown + 1), axes.ravel()):
        run = load_run(f"rl_{case.name}_s{n}")
        regime = run.regime[case.interval - 1 :: case.interval]
        below = outside(case, run.regime)
        ax.plot(t, regime, color=ORANGE, lw=0.3, rasterized=True)
        ax.axhline(case.threshold, color="k", ls="--", lw=0.5)
        if below.any():
            low = min(low, regime.min() - 0.3 * (high - case.threshold))  # room for the exits
            ax.set_facecolor("0.88")
            ax.plot(t, np.where(below, regime, np.nan), "k.-", lw=0.6, ms=1, mew=0, rasterized=True)
            note(ax, count(exits(below)), (0, 0), (3, 3), va="bottom")
        note(ax, str(n), (0, 1), (3, -3), va="top", color=GREY)
        note(ax, f"{100 * run.perturbed:.0f}%", (1, 1), (-3, -3), ha="right", va="top")
        ax.tick_params(length=0, pad=2.5)
        ax.spines[:].set_linewidth(0.5)
    # no axis labels or x ticks: the caption gives the variable and the time of the test
    ax.set_xlim(case.xticks[0], case.xticks[-1])
    ax.set_xticks([])
    ax.set_ylim(low, high)
    ax.set_yticks(case.runs_yticks)
    for ax in axes[:, 0]:
        ax.tick_params(axis="y", length=2)
    fig.subplots_adjust(left=0.04, right=0.998, bottom=0.006, top=0.994, wspace=0.05, hspace=0.07)
    save(fig, f"rl_runs_{case.name}")


def rl_runs_l63():
    rl_runs(L63)


def rl_runs_hm():
    rl_runs(HM)


# ----------------------------------------------------------------------------------------------- computing time
def wall_clock_time():
    """The lines are drawn from the measured times. The dot marks where MPC and RL have taken the same time."""
    longest = 2_000  # time steps (Lorenz-63: steps, Holton-Mass: days)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 65 / 25.4))
    with open(os.path.join(RUNS, "timing.json")) as f:
        timing = json.load(f)
    for ax, letter, style in zip(axes, "ab", (L63, HM)):
        time, unit = timing[style["name"]], "steps" if style is L63 else "days"
        n = np.linspace(0, longest, 801)
        mpc, rl = n * time["mpc"], time["rl_training"] + n * time["rl"]
        equal = time["break_even_time_steps"]
        top = mpc[-1] * 1.08
        ax.plot(n, mpc, color=BLUE, lw=1.4)
        ax.plot(n, rl, color=ORANGE, lw=1.4)
        ax.plot(equal, equal * time["mpc"], "o", color="k", ms=3.5, zorder=5)
        note(
            ax,
            f"{equal:,.0f} {unit}",
            (equal, equal * time["mpc"]),
            (-6, 3),
            xycoords="data",
            ha="right",
            va="bottom",
            fontsize=None,
        )
        x_name = longest * 0.97
        ax.text(x_name, mpc[-1] * 0.97, "MPC", ha="right", va="bottom")
        ax.text(x_name, rl[-1] + 0.02 * top, "RL", ha="right", va="bottom")
        ax.set_xlim(0, longest)
        ax.set_ylim(0, top)
        ticks = np.arange(0, longest + 1, 500)
        ax.set_xticks(ticks, [f"{v:,.0f}" for v in ticks])
        ax.set_xlabel(f"Length of control ({unit})")
        ax.set_ylabel("Wall-clock time (s)")
        label(ax, letter, style["title"])
    fig.tight_layout(w_pad=2)
    save(fig, "wall_clock_time")


ALL = (
    control_l63,
    control_hm,
    mpc_ablations,
    rl_learning,
    rl_runs_l63,
    rl_runs_hm,
    wall_clock_time,
)

if __name__ == "__main__":
    names = sys.argv[1:] or [f.__name__ for f in ALL]
    unknown = set(names) - {f.__name__ for f in ALL}
    if unknown:
        sys.exit(f"Unknown figure: {', '.join(sorted(unknown))}. Choose from {', '.join(f.__name__ for f in ALL)}.")
    for f in ALL:
        if f.__name__ in names:
            f()
