# Creates the pictures for the time tests:
# T1 - push n elements into an empty heap, then pop all of them
#   Picture 1: time per push
#   Picture 2: time per pop
# T2 - push and pop in groups on a heap that already holds m elements
#   Picture 1: all heaps over the heap size (max group size 1000)
#   Picture 2: the same without the BinaryHeap
#   Picture 3: over the max group size (heap size 3,000,000)
#   Picture 4: speedup map SIMD + bulkPush / Akiba (heap size x max group size)
# T3 - Dijkstra on random graphs (100 edges per node, weights up to 2^16-1)
#   Picture 1: whole Dijkstra, every heap relative to Akiba
#   Picture 2: only the heap operations (trace), every heap relative to Akiba
#   Picture 3: speedup map SIMD + bulkPush / Akiba of the trace (nodes x edges per node)
#   Picture 4: speedup map SIMD + bulkPush / Akiba of the trace (nodes x max weight)

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FuncFormatter
from pathlib import Path

# one font for all pictures: a serif font like in the thesis, large enough to be read in print
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
})

CSV_FILE = "timeTestsResults.csv"

this_dir = Path(__file__).resolve().parent
# the pictures (png) are saved into the plots folder next to the data
plots_dir = this_dir / "plots"
plots_dir.mkdir(exist_ok=True)

# ---- how every heap is drawn: name in the legend and color (the same colors as in the dashboard)
# same colors as in createParameterPlots.py and the dashboard: SIMD heap with single pushes dark green, bulkPush gray
STYLE = {
    "BinaryHeap":                ("Binary Heap (std::priority_queue)", "#257de0"),
    "AkibaRadixHeap":            ("Radix Heap (Akiba)", "#f47230"),
    "ScalarRadixHeap":           ("Scalar Radix Heap", "#6a4ce2"),
    "SimdRadixHeap":             ("SIMD Radix Heap", "#008a17"),
    "SimdRadixHeapWithBulkPush": ("SIMD Radix Heap + Bulk Push", "#6b6b6b"),
}
# heap lists used by the pictures below
ALL_HEAPS = list(STYLE)
WITHOUT_BINARY = [h for h in ALL_HEAPS if h != "BinaryHeap"]
WITHOUT_BULKPUSH = [h for h in ALL_HEAPS if h != "SimdRadixHeapWithBulkPush"]

# ---- read the CSV file: "Bulk-POP 1000" -> Test "Bulk-POP", Number 1000 (like in createParameterPlots.py)
df = pd.read_csv(this_dir / "data" / CSV_FILE, sep=";")
df[["Test", "Number"]] = df["Test"].str.rsplit(" ", n=1, expand=True)
df["Number"] = df["Number"].astype(int)
df["Time"] = df["Median (ms)"]
# T2: "PushAndPopOnHeapsizeMaxBatch1000 3000" -> max group size 1000, heap size 3000 (= Number)
df["MaxBatch"] = pd.to_numeric(df["Test"].str.extract(r"^PushAndPopOnHeapsizeMaxBatch(\d+)$")[0])
# T3: "DijkstraTraceWithNodes100EdgesMaxWeight65535 1000" -> 100 edges, weight 65535, 1000 nodes (= Number)
df[["Edges", "Weight"]] = df["Test"].str.extract(r"^Dijkstra\w+?Nodes(\d+)EdgesMaxWeight(\d+)$").astype(float)
# T2 over the max group size: one more test with heap size 3,000,000 and Number = max group size
by_group_size = df[df["MaxBatch"].notna() & (df["Number"] == 3000000)]
df = pd.concat([df, by_group_size.assign(Test="PushAndPopOnHeapsize3000000", Number=by_group_size["MaxBatch"].astype(int))])


def plot(test, heaps, filename, title, xlabel, ylabel, relative_to=None, log_x=False, log_y=False,
         x_range=None, per_element=False):
    """
    One line per heap of `heaps` for the test `test`, saved as `filename`.png.
    The same function in createTimePlots.py and createParameterPlots.py.
    relative_to: every time gets divided by the time of this heap (dashed line at 1, if that heap is not drawn itself)
    x_range:     (first, last) shows only these x values (zoom)
    per_element: time in ns per element (Number = number of elements) instead of the total time in ms
    """

    data = df[df["Test"] == test].copy()
    if x_range:
        data = data[data["Number"].isna() | data["Number"].between(*x_range)]
    if per_element:
        data["Time"] = data["Time"] * 1e6 / data["Number"]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x_values = set()
    for heap in heaps:
        label, color = STYLE[heap]
        line = data[data["Heap"] == heap].sort_values("Number")
        # special case: the single pushes in P2 have no group size (no number), so they get drawn as a flat dashed line
        if line["Number"].isna().all():
            ax.axhline(line["Time"].iloc[0], color=color, linestyle="--", linewidth=1.8, label=label)
            continue

        y = line["Time"]
        if relative_to:
            reference = data[data["Heap"] == relative_to].set_index("Number")["Time"]
            y = y / line["Number"].map(reference)
        ax.plot(line["Number"], y, color=color, marker="o", markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=0.8, label=label)
        x_values.update(line["Number"])

    if relative_to and relative_to not in heaps:
        ax.axhline(1.0, color=STYLE[relative_to][1], linestyle="--", linewidth=1.5, label=STYLE[relative_to][0] + " (reference)")

    # axes
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    plain_numbers = FuncFormatter(lambda value, _: f"{value:g}")
    if log_x:
        ax.set_xscale("log")
    else:
        ax.set_xticks(sorted(x_values))   # linear x axis: show exactly the measured values

    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plain_numbers)
        # minor labels only at 2, 3 and 5 (x 10^k), otherwise e.g. 9 and 10 overlap
        ax.yaxis.set_minor_formatter(FuncFormatter(
            lambda value, _: f"{value:g}" if round(value / 10 ** np.floor(np.log10(value))) in (2, 3, 5) else ""))
        ax.tick_params(axis="y", which="minor", labelsize=11)

    # look: light vertical grid lines, no frame at the top and on the right, legend under the plot
    ax.grid(True, axis="x", which="major", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)

    fig.tight_layout()
    fig.savefig(plots_dir / f"{filename}.png", dpi=300)
    plt.close(fig)
    print("saved", filename)


# lighter colors than before, so that the black numbers stay readable everywhere when printed
SPEEDUP_COLORS = LinearSegmentedColormap.from_list("speedup", ["#4a8fdb", "#a8cbf2", "#ffffff", "#fbc9a2", "#ee8a45"])


def speedup_map(data, heap_a, heap_b, columns, rows, filename, title, xlabel, ylabel):
    """
    Heatmap of time(heap_a) / time(heap_b) for the rows of `data`:
    the columns of the map come from the column `columns` of `data`, the rows of the map from the column `rows`.
    """
    times = data.pivot_table(index=[rows, columns], columns="Heap", values="Time")
    grid = (times[heap_a] / times[heap_b]).unstack(columns).sort_index(ascending=False)   # largest row at the top
    grid.index = [f"{int(v):,}" for v in grid.index]
    grid.columns = [f"{int(v):,}" for v in grid.columns]

    # logarithmic color scale, symmetric around 1: 0.5 is as dark blue as 2 is dark orange
    limit = max(np.nanmax(np.abs(np.log2(grid.values.astype(float)))), 0.1)
    ticks = [t for t in [0.5, 0.71, 0.85, 1, 1.18, 1.41, 2] if abs(np.log2(t)) <= limit * 1.05]
    fig, ax = plt.subplots(figsize=(8, 5.5))   # same size as the line plots, so the text looks the same in the thesis
    # seaborn writes the value into every cell (always black, the colors are light enough)
    sns.heatmap(grid, ax=ax, cmap=SPEEDUP_COLORS, norm=LogNorm(vmin=2 ** -limit, vmax=2 ** limit),
                annot=True, fmt=".2f", annot_kws={"fontsize": 13, "color": "black"},
                linewidths=0.8, linecolor="#9a9a9a",   # thin gray borders, so the cells are separated on paper
                cbar_kws={"label": "below 1 = SIMD + bulkPush is faster", "ticks": ticks, "format": "%g"})
    ax.collections[0].colorbar.minorticks_off()
    # cells without a measurement: plain light gray, so they are not mistaken for a white cell (= 1)
    ax.patch.set_facecolor("#e6e6e6")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="y", rotation=0)
    ax.tick_params(axis="x", rotation=30)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")

    fig.tight_layout()
    fig.savefig(plots_dir / f"{filename}.png", dpi=300)
    plt.close(fig)
    print("saved", filename)


# ---- T1: push n elements into an empty heap, then pop all of them
plot("Bulk-PUSH", ALL_HEAPS, "T1_picture1",
     "Push n elements into an empty heap", "Number of elements n", "Time per push (ns)",
     log_x=True, log_y=True, per_element=True)

plot("Bulk-POP", WITHOUT_BULKPUSH, "T1_picture2",
     "Pop n elements", "Number of elements n", "Time per pop (ns)",
     log_x=True, log_y=True, per_element=True)

# ---- T2: push and pop in groups on a heap of size m (always 1,000,000 pushes and pops)
plot("PushAndPopOnHeapsizeMaxBatch1000", ALL_HEAPS, "T2_picture1",
     "Push and pop in groups (max group size 1000)", "Heap size m", "Total time (ms)",
     log_x=True)

plot("PushAndPopOnHeapsizeMaxBatch1000", WITHOUT_BINARY, "T2_picture2",
     "Push and pop in groups (max group size 1000, without the BinaryHeap)", "Heap size m", "Total time (ms)",
     log_x=True)

plot("PushAndPopOnHeapsize3000000", WITHOUT_BINARY, "T2_picture3",
     "Push and pop in groups (heap size 3,000,000)", "Max group size", "Total time (ms)",
     log_x=True)

speedup_map(df[df["Test"].str.startswith("PushAndPopOnHeapsizeMaxBatch")], "SimdRadixHeapWithBulkPush", "AkibaRadixHeap", "MaxBatch", "Number",
            "T2_picture4", "Push and pop in groups: SIMD + bulkPush / Akiba", "Max group size", "Heap size m")

# ---- T3: Dijkstra (picture 1 and 2: 100 edges per node, weights up to 2^16-1)
plot("DijkstraGraphTestwithNodes100EdgesMaxWeight65535", ALL_HEAPS, "T3_picture1",
     "Dijkstra (whole algorithm), 100 edges per node", "Number of nodes", "Time relative to Akiba",
     relative_to="AkibaRadixHeap", log_x=True, log_y=True)

plot("DijkstraTraceWithNodes100EdgesMaxWeight65535", ALL_HEAPS, "T3_picture2",
     "Dijkstra trace (only the heap operations), 100 edges per node", "Number of nodes", "Time relative to Akiba",
     relative_to="AkibaRadixHeap", log_x=True, log_y=True)


trace = df[df["Test"].str.startswith("DijkstraTraceWith")]

speedup_map(trace[trace["Weight"] == 65535], "SimdRadixHeapWithBulkPush", "AkibaRadixHeap", "Number", "Edges", "T3_picture3",
            "Dijkstra trace: SIMD + bulkPush / Akiba (weights up to 2^16-1)", "Number of nodes", "Edges per node")

speedup_map(trace[trace["Edges"] == 100], "SimdRadixHeapWithBulkPush", "AkibaRadixHeap", "Number", "Weight", "T3_picture4",
            "Dijkstra trace: SIMD + bulkPush / Akiba (100 edges per node)", "Number of nodes", "Max edge weight")
