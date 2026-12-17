# Creates the pictures for the parameter tests:
# P1 - partition threshold (pop all elements)
#   Graph 1: all partition thresholds relative to 24 (log y-axis, because threshold 0 is about 10x slower)
#   Graph 2: zoom without threshold 0
# P2 - bulkPush threshold (push 1,000,000 elements in groups)
#   Graph 1: bulkPush per partition threshold for every group size, single pushes are the flat line
#   Graph 2: partition threshold 16 and 32 relative to 24
# P3 - bulkPush vs. bulkPushNoPartition vs. single pushes
#   Graph 1: single pushes and bulkPush relative to bulkPushNoPartition

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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

CSV_FILE = "parameterTestsResults.csv"

this_dir = Path(__file__).resolve().parent
# the pictures (png) are saved into the plots folder next to the data
plots_dir = this_dir / "plots"
plots_dir.mkdir(exist_ok=True)

# ---- how every heap of the CSV file is drawn: name in the legend and color
# a partition threshold always has the same color
BLUE, ORANGE, GREEN, YELLOW, PINK, VIOLET, DARK_GREEN, BROWN, GRAY, BLACK = \
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17", "#a05a2c", "#6b6b6b", "#191919"

STYLE = {
    # P1
    "PartitionThreshold0":      ("partition threshold 0 (always SIMD)", VIOLET),
    "PartitionThreshold8":      ("partition threshold 8", BLUE),
    "PartitionThreshold16":     ("partition threshold 16", ORANGE),
    "PartitionThreshold24":     ("partition threshold 24", GRAY),
    "PartitionThreshold32":     ("partition threshold 32", GREEN),
    "PartitionThreshold40":     ("partition threshold 40", YELLOW),
    "PartitionThreshold64":     ("partition threshold 64", PINK),
    "PartitionThreshold100000": ("partition threshold 100000 (never SIMD)", DARK_GREEN),
    # P2
    "SinglePush32Buckets":      ("single pushes", DARK_GREEN),
    "BulkPush32BucketsPT16":    ("bulkPush, partition threshold 16", ORANGE),
    "BulkPush32BucketsPT24":    ("bulkPush, partition threshold 24", GRAY),
    "BulkPush32BucketsPT32":    ("bulkPush, partition threshold 32", GREEN),
    # P3 (single pushes never use SIMD -> color of threshold 100000, bulkPush uses threshold 24 -> gray)
    "SimdRadixHeap":                        ("single pushes", DARK_GREEN),
    "SimdRadixHeapWithBulkPush":            ("bulkPush", GRAY),
    "SimdRadixHeapWithBulkPushNoPartition": ("bulkPushNoPartition", BROWN),
}

# ---- read the CSV file: "Bulk-POP 1000" -> Test "Bulk-POP", Number 1000
df = pd.read_csv(this_dir / "data" / CSV_FILE, sep=";")
# single pushes in P2 have their own test name and no number -> same test name as the bulkPush rows
df["Test"] = df["Test"].str.replace("Bulk-PUSHinGroupsOf", "PUSHinGroupsOf").str.strip()
parts = df["Test"].str.split(" ", n=1, expand=True)
df["Test"] = parts[0]
df["Number"] = pd.to_numeric(parts[1], errors="coerce")
df["Time"] = df["Median (ms)"]


def plot(test, heaps, filename, title, xlabel, ylabel, relative_to=None, log_x=False, log_y=False,
         x_range=None, per_element=False):
    """One line per heap of `heaps` for the test `test`, saved as `filename`.png.
    The same function in createTimePlots.py and createParameterPlots.py.
    relative_to: every time gets divided by the time of this heap (dashed line at 1, if that heap is not drawn itself)
    x_range:     (first, last) shows only these x values (zoom)
    per_element: time in ns per element (Number = number of elements) instead of the total time in ms"""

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

    # ---- axes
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

    # ---- look: light vertical grid lines, no frame at the top and on the right, legend under the plot
    ax.grid(True, axis="x", which="major", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)

    fig.tight_layout()
    fig.savefig(plots_dir / f"{filename}.png", dpi=300)
    plt.close(fig)
    print("saved", filename)


# ---- P1: partition threshold, pop all elements
P1_THRESHOLDS = ["PartitionThreshold0", "PartitionThreshold8", "PartitionThreshold16", "PartitionThreshold32",
                 "PartitionThreshold40", "PartitionThreshold64", "PartitionThreshold100000"]

plot("Bulk-POP", P1_THRESHOLDS, "P1_picture1",
     "Bulk pop: all partition thresholds compared to 24",
     "Number of elements", "Time relative to threshold 24",
     relative_to="PartitionThreshold24", log_x=True, log_y=True)

plot("Bulk-POP", P1_THRESHOLDS[1:-1], "P1_picture2",
     "Bulk pop: partition thresholds compared to 24 (without threshold 0)",
     "Number of elements", "Time relative to threshold 24",
     relative_to="PartitionThreshold24", log_x=True)

# ---- P2: bulkPush threshold, push 1,000,000 elements in groups
P2_HEAPS = ["BulkPush32BucketsPT16", "BulkPush32BucketsPT24", "BulkPush32BucketsPT32", "SinglePush32Buckets"]

plot("PUSHinGroupsOf", P2_HEAPS, "P2_picture1",
     "Pushing 1,000,000 elements in groups",
     "Group size (elements per bulkPush)", "Total time (ms)", log_y=True)

plot("PUSHinGroupsOf", [P2_HEAPS[0], P2_HEAPS[2]], "P2_picture2",
     "bulkPush in groups: partition thresholds compared to 24",
     "Group size (elements per bulkPush)", "Time relative to threshold 24",
     relative_to=P2_HEAPS[1])

# ---- P3: bulkPush vs. bulkPushNoPartition vs. single pushes
P3_HEAPS = ["SimdRadixHeap", "SimdRadixHeapWithBulkPush", "SimdRadixHeapWithBulkPushNoPartition"]
plot("Bulk-PUSH", P3_HEAPS[:-1], "P3_picture1",
     "Pushing all elements into an empty heap",
     "Number of elements", "Time relative to bulkPushNoPartition",
     relative_to=P3_HEAPS[2], log_x=True, log_y=True)
