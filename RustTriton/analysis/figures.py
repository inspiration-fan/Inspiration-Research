"""Build the manuscript figures with Matplotlib (use a noninteractive backend)."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

root = Path(__file__).resolve().parent


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


out = root.parent / "figures"
out.mkdir(exist_ok=True)
ink = "#172d42"
slate = "#5b6779"
blue = "#156b87"
orange = "#b74b24"
grid = "#d4dae1"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.7,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.edgecolor": slate,
        "xtick.color": slate,
        "ytick.color": ink,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.titlesize": 9.5,
    }
)


def save(fig, name):
    fig.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"Creator": "Matplotlib", "CreationDate": None},
    )
    plt.close(fig)


def tick(ax):
    ax.tick_params(length=0)
    ax.grid(axis="x", color=grid, lw=0.55, zorder=0)
    ax.set_axisbelow(True)


def shp(row):
    return " × ".join(row[x] for x in ["m", "n"] + (["k"] if "k" in row else []))


# Vector artwork for the systems paper. Coordinates are in hundredths of an inch.
from matplotlib.patches import Rectangle

ice = "#edf6fa"
pale = "#f6f8fa"
green = "#086e63"
mint = "#edf8f4"
tan = "#fff4ec"
wire = "#617c8d"
edge = "#b2c7d3"
black = "#132f45"
turq = "#06736d"


def canvas(h):
    global f, z
    f = plt.figure(figsize=(6.4, h / 100))
    z = f.add_axes([0, 0, 1, 1], xlim=(0, 640), ylim=(h, 0))
    z.set_axis_off()


def at(x, y, t, c=black, sz=8.6, b=False, ha="left", mono=False):
    z.text(
        x,
        y,
        t,
        color=c,
        fontsize=sz,
        ha=ha,
        va="center",
        fontweight="bold" if b else "normal",
        family="DejaVu Sans Mono" if mono else "DejaVu Sans",
        zorder=5,
    )


def mid(x, y, t, *args, **kw):
    at(x, y, t, *args, ha="center", **kw)


def box(x, y, w, h, fc=pale, ec=edge, r=4, th=0.8):
    z.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            lw=th,
            zorder=2,
        )
    )


def line(coords, col=wire, arrow=True, dash=False, lw=0.92):
    if arrow:
        z.add_patch(
            FancyArrowPatch(
                coords[-2],
                coords[-1],
                arrowstyle="-|>",
                mutation_scale=8,
                shrinkA=0,
                shrinkB=0,
                color=col,
                lw=lw,
                zorder=3,
            )
        )
        coords = coords[:-1]
    if len(coords) > 1:
        z.plot(
            *zip(*coords),
            color=col,
            lw=lw,
            zorder=3.1 if col == green else 2,
            ls="--" if dash else "-",
        )


def to(x, y, X, Y, c=wire):
    line([(x, y), (X, Y)], c)


def tag(x, y, w, h, title, sub, fc=pale, ec=edge, ct=black):
    box(x, y, w, h, fc, ec)
    mid(x + w / 2, y + h / 2 - 8, title, ct, 9.3, True)
    mid(x + w / 2, y + h / 2 + 9, sub, black, 8.2)


# Layered architecture. All coordinates in 0.01 inch units.
from matplotlib.patches import Circle, Polygon

canvas(323)
navy = "#132e46"
ocean = "#145b84"
jade = "#006e65"
warn = "#a7461a"
light = "#eaf3fa"
teal = "#e9f6f3"
grey = "#f5f7f9"
stroke = "#b3c7d5"


def text(x, y, s, color=navy, size=8.1, bold=False):
    at(x, y, s, color, size, bold)


def link(ps, c=slate, w=0.94):
    line(ps, c, True, False, w)


def flow(x, y, u, v, c=slate):
    link([(x, y), (u, v)], c)


def square(x, y, w, h, c, ed="none", lw=0.6):
    z.add_patch(Rectangle((x, y), w, h, ec=ed, fc=c, lw=lw, zorder=3.3))


def ball(x, y, r, fc, ec="white"):
    z.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.55, zorder=4))


def gridicon(x, y, color):
    for i in range(4):
        for j in range(4):
            c = color if (i < 2 and j < 3) else "#ccdae3"
            square(x + 6.2 * i, y + 6.2 * j, 5, 5, c)


def dag(x, y):
    for a in (-10, 10):
        line([(x - 10, y + a), (x + 2, y), (x + 15, y)], ocean, False, False, 1.05)
        ball(x - 10, y + a, 3.7, ocean)
    ball(x + 2, y, 3.7, ocean)
    ball(x + 15, y, 3.7, navy)


for x, w, title, col in [
    (2, 171, "Rust frontend", navy),
    (205, 207, "Graph compiler", ocean),
    (449, 189, "NVIDIA backend", navy),
]:
    square(x, 0, w, 2.3, col)
    text(x, 16, title, col, 10.65, True)
for j, (title, body, c) in enumerate(
    [
        ("Tensor graph", "Values and shapes", ocean),
        ("Partial schedule", "Fixed fields, limits", ocean),
        ("Custom kernel", "Body and signature", warn),
    ]
):
    cy = 54 + j * 63
    box(2, cy - 24, 171, 48, "white", stroke, 4, 0.74)
    if j == 0:
        dag(25, cy)
    if j == 1:
        gridicon(14, cy - 12, ocean)
    if j == 2:
        for dx, sg in [(14, 1), (38, -1)]:
            line(
                [(dx + 7 * sg, cy - 8), (dx, cy), (dx + 7 * sg, cy + 8)],
                warn,
                False,
                False,
                1.3,
            )
        line([(23, cy + 11), (29, cy - 11)], warn, False, False, 1.2)
    text(51, cy - 7, title, c, 8.55, True)
    text(51, cy + 9, body, navy, 7.85)
    flow(173, cy, 205, cy, wire)
for j, (n, what, how) in enumerate(
    [
        ("Semantic IR", "Canonical DAG", "Types, layouts and dataflow"),
        ("Schedule IR", "Plan generation", "Partitions, tiles and live buffers"),
        ("Kernel IR", "Lowering", "Instructions, grids and bindings"),
    ]
):
    cy = 54 + j * 63
    box(205, cy - 24, 207, 48, light, "#79a8c2", 4, 0.75)
    text(216, cy - 7, n, ocean, 9.35, True)
    at(401, cy - 7, what, slate, 7.35, False, ha="right")
    text(216, cy + 10, how, navy, 8.25)
    if j != 2:
        flow(308, cy + 24, 308, cy + 39, ocean)
link([(412, 180), (430, 180), (430, 54), (449, 54)], ocean)
for j, (title, body) in enumerate(
    [
        ("RTIR v1", "TTIR and launch metadata"),
        ("Standalone compiler", "TTIR → PTX → CUBIN"),
        ("CUDA runtime", "Bind buffers and streams"),
    ]
):
    cy = 54 + j * 63
    box(449, cy - 24, 189, 48, grey, stroke, 4, 0.76)
    text(461, cy - 7, title, navy, 9.2, True)
    text(461, cy + 9, body, navy, 8.25)
    if j != 2:
        flow(544, cy + 24, 544, cy + 39)
# The green path returns device evidence to the schedule generator.
for x, w, a, b in [
    (2, 171, "CPU reference", "Expected values"),
    (205, 207, "Autotuner", "Validate and rank plans"),
    (449, 189, "GPU timing", "Whole-graph latency"),
]:
    box(x, 230, w, 44, teal, "#83bcb0", 4, 0.75)
    text(x + 11, 243, a, jade, 9.1, True)
    text(x + 11, 260, b, navy, 8.15)
flow(544, 204, 544, 230, jade)
flow(449, 252, 412, 252, jade)
flow(173, 252, 205, 252, jade)
line([(196, 176), (196, 184)], "white", False, False, 3.3)
link([(250, 230), (250, 217), (196, 217), (196, 131), (205, 131)], jade, 1.18)
at(158, 217, "Next trial", jade, 7.65, True, ha="right")
line([(162, 217), (196, 217)], jade, False, False, 0.72)
flow(308, 274, 308, 289, jade)
box(2, 289, 636, 33, navy, navy, 3, 0)
for xx, label in [
    (13, "Deployment"),
    (125, "Rust applications"),
    (274, "PyTorch operators"),
    (430, "vLLM and SGLang adapters"),
]:
    text(xx, 305.5, label, "#9ee4d9" if xx == 13 else "white", 8.8, xx == 13)
for x in (105, 254, 410):
    line([(x, 297), (x, 314)], "#587188", False, False, 0.72)
save(f, "architecture")

# Composable constraints, held constant through lowering.
canvas(165)
at(3, 10, "Author's decision", black, 9.1, True)
at(169, 10, "Executable graph", black, 9.1, True)
at(481, 10, "Local menu size", black, 9.1, True)
line([(3, 22), (637, 22)], edge, False)
for j, (title, cap, axes, desc) in enumerate(
    [
        ("Write the expression", "Gate may fuse", "32 × 32", "Both projections"),
        ("Supply the gate", "Keep the kernel body", "32 × 32", "Both projections"),
        (
            "Also pin projection A",
            "Keep its launch settings",
            "1 × 32",
            "Only projection B",
        ),
    ]
):
    y = 44 + j * 42
    at(3, y - 6, title, black, 8.6, True)
    at(3, y + 9, cap, slate, 8.2)
    if j == 0:
        box(168, y - 15, 176, 30, ice, "#8bb7cb")
        mid(256, y, "A  ·  projection + gate", blue, 8.6, True)
    else:
        for x, w, s, c in [
            (168, 78, "A  ·  fixed" if j == 2 else "A  ·  open", j == 2),
            (263, 81, "Gate", True),
        ]:
            box(x, y - 15, w, 30, tan if c else ice, "#dcaa91" if c else "#8bb7cb")
            mid(x + w / 2, y, s, orange if c else blue, 8.6, True)
        to(246, y, 263, y)
    to(344, y, 361, y)
    box(361, y - 15, 88, 30, ice, "#8bb7cb")
    mid(405, y, "B  ·  open", blue, 8.6, True)
    at(481, y - 6, axes, green, 9.2, True, mono=True)
    at(481, y + 9, desc, slate, 8.2)
save(f, "control")

canvas(158)
at(2, 10, "A   Complete menu", black, 9.6, True)
at(220, 10, "B   Probe one axis at a time", black, 9.6, True)
at(452, 10, "C   Test the proposed pair", black, 9.6, True)
for panel, (x0, n) in enumerate([(37, 6), (256, 3), (482, 3)]):
    side = 88 / n
    ids = list(range(6)) if n == 6 else [0, 1, 4]
    for u, i in enumerate(ids):
        mid(x0 + (u + 0.5) * side, 29, str(i), slate, 7.9)
        mid(x0 - 9, 39 + (u + 0.5) * side, str(i), slate, 7.9)
        for v, j in enumerate(ids):
            c = ice
            if n == 6 and i in [0, 1, 4] and j in [0, 1, 4]:
                c = blue
            if n == 3 and (i == 1 or j == 1):
                c = blue
            if n == 3 and i == j == 1:
                c = black
            if panel == 2 and i == 0 and j == 4:
                c = orange
            z.add_patch(
                Rectangle(
                    (x0 + side * v, 39 + side * u),
                    side - 0.9,
                    side - 0.9,
                    fc=c,
                    ec=edge,
                    lw=0.3,
                )
            )
    if n == 3:
        for i, j in [(0, 1), (1, 2)]:
            mid(x0 + side * (j + 0.5), 39 + side * (i + 0.5), "●", "white", 8)
    if panel == 2:
        mid(x0 + side * 2.5, 39 + side * 0.5, "?", "white", 11, True)
    if panel < 2:
        to(x0 + 105, 85, x0 + 153, 85)
for x, t in [
    (81, "Keep 3 of 6 settings"),
    (300, "Measure 5 plans"),
    (526, "At most 1 more plan"),
]:
    mid(x, 146, t, black, 8.5, True)
save(f, "cross")


# Figure 4. Complete measurements, with a common scale.
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from reproduce import surface

records = surface(False)
cm = LinearSegmentedColormap.from_list(
    "delay", ["#10405b", "#257d8d", "#99c7cf", "#e2eff1", "#f3f6f6"]
)
fig, axs = plt.subplots(1, 2, figsize=(6.45, 2.28))
fig.subplots_adjust(left=0.067, right=0.992, top=0.86, bottom=0.17, wspace=0.19)
values = []
for fidx in [0, 1]:
    vals = next(
        v
        for k, v in records.items()
        if k[:4] == (0, 128, 256, 1024) and k[5:] == (fidx, 1)
    )
    values.append(vals[1])
lo = min(v.min() for v in values)
hi = max(v.max() for v in values)
for idx, (ax, x) in enumerate(zip(axs, values)):
    ax.set_title(
        [
            "A    Chain    ·    128 × 256 → 1024 → 256",
            "B    Fork    ·    128 × 256 → 1024",
        ][idx],
        loc="left",
        pad=6,
        fontsize=8.4,
    )
    ax.imshow(x, vmin=lo, vmax=hi, cmap=cm, aspect="auto", interpolation="none")
    for i in range(6):
        for j in range(6):
            color = "white" if (x[i, j] - lo) / (hi - lo) < 0.38 else black
            ax.text(
                j,
                i,
                f"{x[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=7.8,
                color=color,
            )
            if (i, j) in [(1, 1), (0, 1), (4, 1), (1, 0), (1, 4)]:
                ax.add_patch(
                    Rectangle(
                        (j - 0.475, i - 0.473),
                        0.95,
                        0.946,
                        fc="none",
                        ec="#fbad32",
                        lw=1.1,
                    )
                )
            if (i, j) == tuple(np.unravel_index(x.argmin(), x.shape)):
                ax.plot(
                    [j + 0.37], [i - 0.26], marker="*", ms=5, color="#ffed72", mew=0
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.tick_params(length=0, labelsize=7.6)
    ax.set_xlabel("Projection B", fontsize=8.1, labelpad=1)
    ax.set_ylabel("Projection A", fontsize=8.1, labelpad=2)
save(fig, "surface")

# Auxiliary partition experiment.
data = [r for r in read("fusion") if r["order"] == "forward" and int(r["K"]) == 2]
data.sort(key=lambda r: int(r["m"]) * int(r["n"]))
fig, ax = plt.subplots(figsize=(6.32, 2.28))
for j, (key, c, label) in enumerate(
    [
        ("seed", slate, "Full fusion"),
        ("single", blue, "At most one cut"),
        ("pair", green, "Both terminals"),
    ]
):
    ax.plot(
        range(len(data)),
        [float(z[key]) for z in data],
        ms=4.5,
        marker=["s", "o", "D"][j],
        lw=1.25,
        color=c,
        label=label,
    )
ax.set_ylabel("Latency (µs)")
ax.set_xticks(range(len(data)), [r["m"] + "\n× " + r["n"] for r in data], fontsize=7.7)
ax.set_ylim(bottom=0)
ax.grid(axis="y", color=grid, lw=0.5)
ax.tick_params(length=0)
ax.legend(loc="upper left", frameon=False, fontsize=8.3)
save(fig, "boundaries")


import math
from statistics import geometric_mean as gm
from matplotlib.ticker import FuncFormatter

rows = read("test")
fig, axs = plt.subplots(
    1, 3, figsize=(6.43, 3.02), sharey=True, gridspec_kw=dict(wspace=0.2)
)
dims = sorted({tuple(map(int, (v["m"], v["k"], v["h"]))) for v in rows})
for ix, (ax, den, title, limits, ticks) in enumerate(
    zip(
        axs,
        ["full", "triton", "inductor"],
        ["A   36 Rust plans", "B   Python Triton", "C   TorchInductor"],
        [(0.92, 1.055), (0.57, 1.25), (0.37, 1.66)],
        [[0.95, 1, 1.05], [0.6, 0.8, 1.0, 1.2], [0.5, 1.0, 1.5]],
    )
):
    ax.set_title(title, fontsize=8.45, loc="left", pad=7)
    ax.axvline(1, color=slate, lw=0.9, ls="--", zorder=0)
    for j, dim in enumerate(dims):
        a = [r for r in rows if tuple(map(int, (r["m"], r["k"], r["h"]))) == dim]
        xs = [
            gm(float(v["live"]) / float(v[den]) for v in a if int(v["fork"]) == f)
            for f in [0, 1]
        ]
        assert all(limits[0] < x < limits[1] for x in xs), (title, dim, xs)
        ax.plot(xs, [j] * 2, color="#95aeba", lw=1.0, zorder=1)
        for h0, (col, mk) in enumerate([(blue, "o"), (orange, "s")]):
            ax.scatter(
                xs[h0], j, s=16, c=col, edgecolors="white", lw=0.45, marker=mk, zorder=3
            )
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.set_yticks(range(12), [" × ".join(map(str, d)) for d in dims])
    ax.set_ylim(11.7, -0.7)
    ax.tick_params(length=0, labelsize=7.75)
    ax.grid(axis="y", color=grid, lw=0.48, zorder=-2)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
fig.text(0.02, 0.986, "M × K × H", va="top", ha="right", fontsize=8.1, color=slate)
fig.text(0.0, -0.072, "Live RustTriton time / comparison time", fontsize=8.55)
fig.legend(
    [
        Line2D([0], [0], marker=m, linestyle="None", color=c, markersize=5)
        for m, c in [("o", blue), ("s", orange)]
    ],
    ["Chain", "Fork"],
    ncol=2,
    frameon=False,
    loc="lower right",
    bbox_to_anchor=(1.03, -0.109),
    handletextpad=0.12,
    columnspacing=0.7,
    fontsize=8.5,
)
fig.subplots_adjust(left=0.045, bottom=0.08, right=0.99, top=0.89)
save(fig, "paired")
