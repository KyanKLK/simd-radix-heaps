"""
Speed-test dashboard  (AI-generated helper tool, written with Claude)
=====================================================================
Interactive viewer for the speed test CSV files in "timeTests/data"
and the parameter test CSV files in "parameterTests/data".

HOW TO START
    1. install the libraries (only once):
           pip install dash pandas plotly
    2. start the dashboard (from this folder):
           python dashboardRuntimes.py
    3. open in your browser:
           http://127.0.0.1:8050
    4. stop it with Ctrl + C in the terminal

HOW IT IS ORGANISED (left: settings, right: results)
    1. Test type      -> "Time tests" (timeTests.cpp, CSVs in timeTests/data)
                         or "Parameter tests" (parameterTests.cpp, CSVs in parameterTests/data)
    2. CSV files      -> only the files of this type; pick several to compare runs
                         (same heap = same color, every file gets its own line style + marker)
    3. Test           -> one entry per test (e.g. "T3a – Dijkstra"), not one entry per graph
    4. X axis + fixed values
                      -> choose what is on the x axis (e.g. number of nodes, edges per node, max edge weight)
                         and the value of every other parameter (e.g. max weight 65,535 and 100 edges per node)
                         a parameter only gets a dropdown if it has more than one value in the chosen files

    Tests and their parameters:
        Real       T1a      push n elements                    x: n
                   T1b      pop n elements                     x: n
                   T2       push + pop on a heap of size m     x: heap size m, max group size g_max
                   T3a      Dijkstra (full)                    x: nodes |V|, edges per node d, max weight W
                   T3b      Dijkstra trace (heap ops only)     x: nodes |V|, edges per node d, max weight W
        Parameter  P1       partition threshold (pop n)        x: n
                   P2       bulkPush in groups                 x: group size, key range (buckets)
                   P3       bulkPush vs. single pushes         x: n

    (older CSVs with other test names - e.g. "DijkstraGraphTestwithNodes 1000" - are read with their
     fixed values: 10 edges per node, max weight 100, and 20,000 nodes for the old edges test)

THESIS PICTURES ("Thesis picture" in the first card, sets all options below)
    the same pictures as the plot scripts createTimePlots.py and createParameterPlots.py
        T1 – Picture 1 / 2     push / pop n elements, time per operation
        T2 – Picture 1 – 3     push + pop in groups over heap size m or max group size g_max
        T2 – Picture 4         speedup map SIMD + bulkPush ÷ Akiba (heap size m × g_max)
        T3 – Picture 1 / 2     Dijkstra (full / trace), every heap relative to Akiba
        T3 – Picture 3 / 4     speedup map SIMD + bulkPush ÷ Akiba of the trace (nodes × edges per node / max weight)
        P1 – Picture 1 / 2, P2 – Picture 1 – 3, P3 – Picture 1   parameter tests

ANALYSIS (below the chart, computed automatically for the current view)
    - fastest heap for every x range + lead over the second fastest
    - every heap compared to a reference heap ("Compare to", otherwise Akiba / the project threshold 24):
      median speedup, range, where it becomes faster/slower (differences < 2 % are ignored as noise),
      whether it gets relatively faster or slower with growing x
    - growth with x: log-log slope b (time ∝ x^b) and the biggest jump per operation
      (with "Extras -> Cache sizes" the L1 / L2 / L3 limits of the server are drawn into the chart)
    - measurement noise: average vs. median of the repetitions
SPEEDUP MAP (heatmap)
    - time of heap A ÷ time of heap B over the x axis AND one more parameter
      (e.g. Dijkstra: nodes x edges per node) -> shows where SIMD / bulkPush helps and where not

WHAT ELSE YOU CAN DO
    - choose which heaps are shown, median or average
    - show absolute times or times relative to one heap of one file (1.0 = same speed, < 1 = faster)
    - show the time of ONE operation in ns (total time / number of operations, see "Unit")
    - switch x/y axis between log and linear
    - hover for exact values, drag to zoom, double-click to reset, camera icon = PNG export
    - tiles above the chart summarise the largest x value, the table below lists every value (fastest in bold)
    - if a CSV contains the same measurement several times, the points are combined (median),
      the error bar shows min/max of these duplicates and a warning tile appears
"""
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

BASE_DIR = Path(__file__).resolve().parent
TYPE_DIRS = {"real": "timeTests/data", "param": "parameterTests/data"}
TYPE_LABELS = {"real": "Time tests  (timeTests.cpp)", "param": "Parameter tests  (parameterTests.cpp)"}

# ---------------------------------------------------------------- the tests
# every parameter a test can have (= column in the loaded data)
DIMS = ["elements", "nodes", "edges", "weight", "heapsize", "maxbatch", "groupsize", "buckets"]
DIM_LABELS = {
    "elements":  "Number of elements n",
    "nodes":     "Number of nodes |V|",
    "edges":     "Edges per node d",
    "weight":    "Max edge weight W",
    "heapsize":  "Heap size m",
    "maxbatch":  "Max group size g_max",
    "groupsize": "Group size (elements per bulkPush)",
    "buckets":   "Key range (keys only in the first b buckets)",
}
LINEAR_X = {"groupsize", "buckets"}   # these x axes start linear, all others log

# caches of the test server (Xeon Gold 6226R): one element = 4 B key + 4 B value = 8 B
# shown as vertical lines where the elements stop fitting into the cache
CACHE_SIZES = [("L1d 32 KiB", 32 * 1024), ("L2 1 MiB", 1024 ** 2), ("L3 22 MiB", 22 * 1024 ** 2)]
BYTES_PER_ELEMENT = 8
CACHE_X = {"elements", "heapsize"}

DIM_SHORT = {"elements": "elements", "nodes": "nodes", "edges": "edges per node", "weight": "max weight",
             "heapsize": "heap size", "maxbatch": "g_max", "groupsize": "group size", "buckets": "buckets"}


def dijkstra(prefix):
    """Test name patterns of T3 (new names + the two old formats with their fixed values)."""
    return [(rf"^{prefix}Nodes(?P<edges>\d+)EdgesMaxWeight(?P<weight>\d+) (?P<nodes>\d+)$", {}),
            (rf"^{prefix}Nodes (?P<nodes>\d+)$", {"edges": 10, "weight": 100}),
            (rf"^{prefix}Edges (?P<edges>\d+)$", {"nodes": 20000, "weight": 100})]


# kind:     which test type (real / param)
# patterns: (regex on the "Test" column, fixed values for parameters that are not in the name)
# dims:     parameters of the test (order = order of the "fixed" dropdowns), x = default x axis
# defaults: preferred fixed values (if they exist), per_op: number of operations = a column or a number
FAMILIES = {
    "t1a": dict(kind="real", label="T1a – Push n elements into an empty heap",
                patterns=[(r"^Bulk-PUSH (?P<elements>\d+)$", {})],
                dims=["elements"], x="elements", per_op=("push", "elements")),
    "t1b": dict(kind="real", label="T1b – Pop n elements",
                patterns=[(r"^Bulk-POP (?P<elements>\d+)$", {})],
                dims=["elements"], x="elements", per_op=("pop", "elements")),
    "t2":  dict(kind="real", label="T2 – Push and pop in groups on a heap of size m",
                patterns=[(r"^PushAndPopOnHeapsizeMaxBatch(?P<maxbatch>\d+) (?P<heapsize>\d+)$", {})],
                dims=["maxbatch", "heapsize"], x="heapsize", defaults={"maxbatch": 1000},
                per_op=("push + pop", 1_000_000)),   # always 10^6 pushes and 10^6 pops
    "t3a": dict(kind="real", label="T3a – Dijkstra (full algorithm)",
                patterns=dijkstra("DijkstraGraphTestwith"),
                dims=["weight", "edges", "nodes"], x="nodes", defaults={"weight": 65535, "edges": 100},
                per_op=("node", "nodes")),
    "t3b": dict(kind="real", label="T3b – Dijkstra trace (only the heap operations)",
                patterns=dijkstra("DijkstraTraceWith"),
                dims=["weight", "edges", "nodes"], x="nodes", defaults={"weight": 65535, "edges": 100},
                per_op=("node", "nodes")),
    "p1":  dict(kind="param", label="P1 – Partition threshold (pop n elements)",
                patterns=[(r"^Bulk-POP (?P<elements>\d+)$", {})],
                dims=["elements"], x="elements", per_op=("pop", "elements")),
    "p2":  dict(kind="param", label="P2 – Bulk push threshold (push 10^6 elements in groups)",
                patterns=[(r"^PUSHinGroupsOf (?P<groupsize>\d+)$", {}),
                          (r"^Bulk-PUSHinGroupsOf\s*$", {})],   # single pushes, measured only once
                dims=["buckets", "groupsize"], x="groupsize", defaults={"buckets": 32},
                per_op=("push", 1_000_000)),
    "p3":  dict(kind="param", label="P3 – Bulk push vs. single pushes (push n elements)",
                patterns=[(r"^Bulk-PUSH (?P<elements>\d+)$", {})],
                dims=["elements"], x="elements", per_op=("push", "elements")),
}

# ---------------------------------------------------------------- heap names + colors
DISPLAY_NAMES = {
    "BinaryHeap":                          "Binary Heap (std::priority_queue)",
    "AkibaRadixHeap":                      "Radix Heap (Akiba)",
    "PaperRadixHeap":                      "Radix Heap (Akiba)",   # old name in older CSV files
    "ScalarRadixHeap":                     "Scalar Radix Heap",
    "SimdRadixHeap":                       "SIMD Radix Heap",
    "SimdRadixHeapWithBulkPush":           "SIMD Radix Heap + Bulk Push",
    "SimdRadixHeapWithBulkPushNoPartition": "SIMD Radix Heap + Bulk Push (no partition)",
}
# old heap names (older CSV files) -> new names, applied directly after reading the CSV
OLD_HEAP_NAMES = {
    "MyRadixHeap":                         "ScalarRadixHeap",
    "MyRadixHeapNormal":                   "ScalarRadixHeap",
    "MyRadixHeapSIMD":                     "SimdRadixHeap",
    "MyRadixHeapSIMDwithBulkPush":         "SimdRadixHeapWithBulkPush",
    "MyRadixHeapSIMDwithBulkPushAdvanced": "SimdRadixHeapWithBulkPush",
    "MyRadixHeapSIMDwithBulkPushNormal":   "SimdRadixHeapWithBulkPushNoPartition",
    "SimdRadixHeapWithBulkPushNormal":     "SimdRadixHeapWithBulkPushNoPartition",
}
PROJECT_THRESHOLD = 24   # PT in SimdRadixHeap.cpp
THRESHOLD_HEAP = re.compile(r"PartitionThreshold(\d+)")   # P1
P2_BULK_HEAP = re.compile(r"BulkPushPT(\d+)")              # P2 (name after loading, see fix_p2)

# one color per heap, the same in createTimePlots.py and createParameterPlots.py
# (SIMD heap with single pushes dark green, with bulkPush gray)
NAME_COLORS = {
    "Binary Heap (std::priority_queue)":          "#257de0",
    "Radix Heap (Akiba)":                         "#f47230",
    "Scalar Radix Heap":                          "#6a4ce2",
    "SIMD Radix Heap":                            "#008a17",
    "SIMD Radix Heap + Bulk Push":                "#6b6b6b",
    "SIMD Radix Heap + Bulk Push (no partition)": "#a05a2c",
}
# one clearly different color per threshold, the same as in createParameterPlots.py
THRESHOLD_STEPS = [0, 8, 16, 24, 32, 40, 64, 100000]
THRESHOLD_RAMP = ["#6a4ce2", "#257de0", "#f47230", "#6b6b6b", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
P2_COLORS = {8: "#257de0", 16: "#f47230", 24: "#6b6b6b", 32: "#00b894"}   # bulkPush per partition threshold
SINGLE_PUSH_COLOR = "#008a17"   # single pushes of the SIMD heap
FALLBACK_COLOR = "#666666"

SURFACE   = "#ffffff"
PAGE      = "#f4f6f9"
INK       = "#191919"
INK_2     = "#666666"
GRID      = "#e7e7e7"
AXIS      = "#c2c2c2"
BORDER    = "rgba(11,11,11,0.10)"
ACCENT_BG = "#f1f5fb"
ACCENT    = "#9dc8f7"
WARN_BG   = "#fff6e0"
WARN_INK  = "#7a5200"
GOOD_INK  = "#006c10"
FONT      = '"Inter", system-ui, -apple-system, "Segoe UI", sans-serif'
HEADER_BG = "#14213d"
HEADER_INK = "#e8edf6"
SHADOW    = "0 1px 2px rgba(16,24,40,0.05), 0 1px 3px rgba(16,24,40,0.06)"

# every file gets its own line style and marker (a heap keeps its color across files)
DASHES  = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star"]

ZEBRA = {"if": {"row_index": "odd"}, "backgroundColor": "#fafbfd"}   # striped table rows

SEP = "||"  # separates file and heap in the "compare to" value


# ---------------------------------------------------------------- thesis pictures (presets for the parameter tests)
# test: which test, exclude: heaps that are not shown, compare: reference heap (None = absolute times),
# axes: log axes, zoom: (first, last) x value that is shown
P1_REF, P2_REF, P3_REF = "PartitionThreshold24", "BulkPushPT24", "SimdRadixHeapWithBulkPushNoPartition"
T1_HEAPS = ["BinaryHeap", "AkibaRadixHeap", "ScalarRadixHeap", "SimdRadixHeap"]
PRESETS = {
    "t1-1": dict(label="T1 – Picture 1: push n elements, time per push",
                 test="t1a", only=T1_HEAPS + ["SimdRadixHeapWithBulkPush"], compare=None, axes=["log x", "log y"], unit="on"),
    "t1-2": dict(label="T1 – Picture 2: pop n elements, time per pop",
                 test="t1b", only=T1_HEAPS, compare=None, axes=["log x", "log y"], unit="on"),
    # T2: x / fixed set the x axis and the other parameter, map = (heap A, heap B, y axis) of the speedup map
    "t2-1": dict(label="T2 – Picture 1: all heaps over the heap size (g_max = 1000)",
                 test="t2", exclude=[], compare=None, axes=["log x"], x="heapsize", fixed={"maxbatch": 1000}),
    "t2-2": dict(label="T2 – Picture 2: without the BinaryHeap (g_max = 1000)",
                 test="t2", exclude=["BinaryHeap"], compare=None, axes=["log x"], x="heapsize", fixed={"maxbatch": 1000}),
    "t2-3": dict(label="T2 – Picture 3: over the max group size (heap size 3,000,000)",
                 test="t2", exclude=["BinaryHeap"], compare=None, axes=["log x"], x="maxbatch", fixed={"heapsize": 3000000}),
    "t2-4": dict(label="T2 – Picture 4: speedup map SIMD + bulkPush ÷ Akiba",
                 test="t2", exclude=["BinaryHeap"], compare=None, axes=["log x"], x="maxbatch", fixed={"heapsize": 3000000},
                 map=("SimdRadixHeapWithBulkPush", "AkibaRadixHeap", "heapsize")),
    # T3: Dijkstra with 100 edges per node and weights up to 2^16-1, every heap relative to Akiba
    "t3-1": dict(label="T3 – Picture 1: Dijkstra (full) relative to Akiba",
                 test="t3a", exclude=[], compare="AkibaRadixHeap", axes=["log x", "log y"],
                 x="nodes", fixed={"weight": 65535, "edges": 100}),
    "t3-2": dict(label="T3 – Picture 2: Dijkstra trace (only the heap) relative to Akiba",
                 test="t3b", exclude=[], compare="AkibaRadixHeap", axes=["log x", "log y"],
                 x="nodes", fixed={"weight": 65535, "edges": 100}),
    "t3-3": dict(label="T3 – Picture 3: speedup map SIMD + bulkPush ÷ Akiba (trace), nodes × edges per node",
                 test="t3b", exclude=[], compare="AkibaRadixHeap", axes=["log x", "log y"],
                 x="nodes", fixed={"weight": 65535, "edges": 100}, map=("SimdRadixHeapWithBulkPush", "AkibaRadixHeap", "edges")),
    "t3-4": dict(label="T3 – Picture 4: speedup map SIMD + bulkPush ÷ Akiba (trace), nodes × max weight",
                 test="t3b", exclude=[], compare="AkibaRadixHeap", axes=["log x", "log y"],
                 x="nodes", fixed={"weight": 65535, "edges": 100}, map=("SimdRadixHeapWithBulkPush", "AkibaRadixHeap", "weight")),
    "p1-1": dict(label="P1 – Picture 1: all partition thresholds relative to 24",
                 test="p1", exclude=[], compare=P1_REF, axes=["log x", "log y"]),
    "p1-2": dict(label="P1 – Picture 2: zoom without threshold 0",
                 test="p1", exclude=["PartitionThreshold0", "PartitionThreshold100000"], compare=P1_REF, axes=["log x"]),
    "p2-1": dict(label="P2 – Picture 1: bulkPush in groups and single pushes",
                 test="p2", exclude=[], compare=None, axes=["log y"]),
    "p2-2": dict(label="P2 – Picture 2: zoom on group sizes 16 to 40",
                 test="p2", exclude=[], compare=None, axes=["log y"], zoom=(16, 40)),
    "p2-3": dict(label="P2 – Picture 3: partition thresholds 16 and 32 relative to 24",
                 test="p2", exclude=["SinglePush", "BulkPushPT8"], compare=P2_REF, axes=[]),
    "p3-1": dict(label="P3 – Picture 1: single pushes and bulkPush relative to bulkPushNoPartition",
                 test="p3", exclude=[], compare=P3_REF, axes=["log x", "log y"]),
}


# ---------------------------------------------------------------- data
def csv_files(kind):
    """All CSV files of one test type as 'folder/name.csv' (newest runs first: highest run number at the top)."""
    folder = TYPE_DIRS[kind]
    files = [f"{folder}/{p.name}" for p in (BASE_DIR / folder).glob("*.csv")]

    def run_number(f):
        match = re.search(r"_run(\d+)", Path(f).stem)
        return int(match.group(1)) if match else 0

    return sorted(files, key=lambda f: (-run_number(f), f))


def fix_p2(rows):
    """P2: key range from the heap name, heap name without it, single pushes repeated for every group size.
    'BulkPush32BucketsPT16' -> buckets 32, heap 'BulkPushPT16'   ('BulkPush32Buckets' = partition threshold 8)"""
    parts = rows["Heap"].str.extract(r"^(BulkPush|SinglePush)(\d+)Buckets(?:PT(\d+))?$")
    ok = parts[0].notna()
    rows, parts = rows[ok].copy(), parts[ok]
    rows["buckets"] = parts[1].astype(int)
    rows["Heap"] = np.where(parts[0] == "SinglePush", "SinglePush", "BulkPushPT" + parts[2].fillna("8"))
    measured, reference = rows[rows["groupsize"].notna()], rows[rows["groupsize"].isna()]
    copies = [reference.assign(groupsize=size) for size in measured["groupsize"].unique()]
    return pd.concat([measured] + copies, ignore_index=True)


@lru_cache(maxsize=32)
def load_cached(file_name, mtime):
    """One CSV -> one row per measurement with the test ('Family') and its parameters as columns."""
    df = pd.read_csv(BASE_DIR / file_name, sep=";")
    df["Heap"] = df["Heap"].replace(OLD_HEAP_NAMES)
    if "Average (ms)" not in df.columns:   # some CSVs only have the median
        df["Average (ms)"] = float("nan")
    df["Test"] = df["Test"].astype(str)
    kind = next(k for k, folder in TYPE_DIRS.items() if file_name.startswith(folder + "/"))
    parts = []
    for fid, fam in FAMILIES.items():
        if fam["kind"] != kind:
            continue
        rows = []
        for pattern, constants in fam["patterns"]:
            hit = df[df["Test"].str.match(pattern)].copy()
            if hit.empty:
                continue
            if re.compile(pattern).groupindex:
                found = hit["Test"].str.extract(pattern)
                for dim in found.columns:
                    hit[dim] = pd.to_numeric(found[dim])
            for dim, value in constants.items():
                hit[dim] = value
            rows.append(hit)
        if not rows:
            continue
        rows = pd.concat(rows, ignore_index=True)
        for dim in DIMS:
            if dim not in rows.columns:
                rows[dim] = float("nan")
        if fid == "p2":
            rows = fix_p2(rows)
        rows["Family"] = fid
        parts.append(rows)
    if not parts:
        return pd.DataFrame(columns=["Test", "Heap", "Average (ms)", "Median (ms)", "Family", "File"] + DIMS)
    result = pd.concat(parts, ignore_index=True)
    result["File"] = file_name
    return result


def load_many(files):
    files = [f for f in (files or []) if f and (BASE_DIR / f).exists()]
    if not files:
        return pd.DataFrame(columns=["Test", "Heap", "Average (ms)", "Median (ms)", "Family", "File"] + DIMS)
    return pd.concat([load_cached(f, (BASE_DIR / f).stat().st_mtime) for f in files], ignore_index=True)


def family_rows(files, test):
    df = load_many(files)
    return df[df["Family"] == test] if test in FAMILIES else df.iloc[0:0]


def resolve(rows, fam, x, chosen):
    """Picks the x axis and one value for every other parameter, and keeps only these rows.
    chosen = the values from the dropdowns (kept if they still exist, otherwise a default).
    Returns (x, parameters with > 1 value, {parameter: (all values, chosen value)}, rows)."""
    varying = [d for d in fam["dims"] if rows[d].nunique() > 1]
    if x not in varying:
        x = fam["x"] if (fam["x"] in varying or not varying) else varying[-1]
    fixed = {}
    for dim in fam["dims"]:
        if dim == x or dim not in varying or rows.empty:
            continue
        values = sorted(int(v) for v in rows[dim].dropna().unique())
        current, preferred = chosen.get(dim), fam.get("defaults", {}).get(dim)
        if current in values:
            value = current
        elif preferred in values:
            value = preferred
        else:
            # the value with the most x values (then most rows, then the largest)
            score = rows.groupby(dim)[x].agg(["nunique", "size"])
            value = max(values, key=lambda v: (score.loc[v, "nunique"], score.loc[v, "size"], v))
        fixed[dim] = (values, value)
        rows = rows[rows[dim] == value]
    return x, varying, fixed, rows


def dim_value(dim, value):
    """Readable value of a parameter, e.g. 65535 -> '65,535 (2^16 − 1)'."""
    value = int(value)
    if dim == "weight" and value > 2 and (value + 1) & value == 0:
        return f"{value:,}  (2^{int(math.log2(value + 1))} − 1)"
    if dim == "buckets":
        return f"{value} buckets  (keys < 2^{value})"
    return f"{value:,}"


def natural_key(text):
    """'PartitionThreshold16' after 'PartitionThreshold8' (numbers are compared as numbers)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def heap_order(heaps):
    """Same order as in the thesis plots, other heaps (e.g. thresholds) sorted by their number at the end."""
    known = [h for h in list(DISPLAY_NAMES) + ["SinglePush"] if h in heaps]
    return known + sorted((h for h in heaps if h not in known), key=natural_key)


def display_name(heap):
    if heap in DISPLAY_NAMES:
        return DISPLAY_NAMES[heap]
    if heap == "SinglePush":
        return "Single pushes"
    for pattern, text in ((THRESHOLD_HEAP, "Partition threshold {}"),
                          (P2_BULK_HEAP, "Bulk push, partition threshold {}")):
        match = pattern.fullmatch(heap)
        if match:
            value = int(match.group(1))
            return text.format(value) + ("  (project)" if value == PROJECT_THRESHOLD else "")
    return heap


def color_of(heap):
    if heap in DISPLAY_NAMES:
        return NAME_COLORS[DISPLAY_NAMES[heap]]
    if heap == "SinglePush":
        return SINGLE_PUSH_COLOR
    match = THRESHOLD_HEAP.fullmatch(heap)
    if match:
        value = int(match.group(1))
        step = THRESHOLD_STEPS.index(value) if value in THRESHOLD_STEPS else \
            sum(s < value for s in THRESHOLD_STEPS)
        return THRESHOLD_RAMP[min(step, len(THRESHOLD_RAMP) - 1)]
    match = P2_BULK_HEAP.fullmatch(heap)
    if match:
        return P2_COLORS.get(int(match.group(1)), FALLBACK_COLOR)
    return FALLBACK_COLOR


def series_name(heap, file_name, several_files):
    name = display_name(heap)
    return f"{name}  [{Path(file_name).stem}]" if several_files else name


def fmt(value, unit):
    """Readable number with unit: ms values below 1 ms are shown in µs."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if unit == "ratio":
        return f"{value:.3g}×"
    if unit == "ns":
        return f"{value:.3g} ns"
    if value < 1:
        return f"{value * 1000:.3g} µs"
    return f"{value:,.4g} ms"


# ---------------------------------------------------------------- page chrome (CSS)
app = Dash(__name__, title="Radix heap benchmarks")
app.index_string = f"""<!DOCTYPE html>
<html>
<head>
{{%metas%}}<title>{{%title%}}</title>{{%favicon%}}{{%css%}}
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: {PAGE}; color: {INK}; font-family: {FONT}; -webkit-font-smoothing: antialiased; }}

  /* header band */
  .topbar {{ background: {HEADER_BG}; color: {HEADER_INK}; padding: 18px 28px; }}
  .topbar-inner {{ max-width: 1600px; margin: 0 auto; display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; }}
  .topbar h1 {{ font-size: 20px; font-weight: 650; margin: 0; letter-spacing: -0.01em; color: #ffffff; }}
  .topbar p  {{ margin: 0; font-size: 13px; opacity: 0.75; }}

  /* left: settings (sticky), right: results */
  .layout {{ max-width: 1600px; margin: 0 auto; padding: 20px 28px 40px;
             display: grid; grid-template-columns: 360px minmax(0, 1fr); gap: 20px; align-items: start; }}
  .sidebar {{ position: sticky; top: 16px; max-height: calc(100vh - 32px); overflow-y: auto; padding-right: 4px; }}
  .sidebar .card {{ padding: 14px 16px; }}
  .content {{ min-width: 0; }}

  .card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 16px 20px; box-shadow: {SHADOW}; }}
  .card + .card {{ margin-top: 14px; }}
  .card-title {{ font-size: 15px; font-weight: 600; margin: 0 0 2px; display: flex; align-items: center; }}
  .card-sub {{ font-size: 12.5px; color: {INK_2}; margin: 0 0 12px; line-height: 1.45; }}
  .step {{ display: inline-flex; width: 22px; height: 22px; border-radius: 999px; background: #257de0; color: #ffffff;
           font-size: 12px; font-weight: 600; align-items: center; justify-content: center; margin-right: 8px; flex: none; }}

  .stack {{ display: flex; flex-direction: column; gap: 12px; }}
  .params {{ display: flex; flex-wrap: wrap; gap: 14px 20px; }}
  .params > div {{ min-width: 230px; flex: 1; }}
  .sidebar .params > div {{ min-width: 100%; }}
  .field-label {{ display: block; font-size: 11.5px; font-weight: 600; color: {INK_2}; margin-bottom: 5px;
                  text-transform: uppercase; letter-spacing: 0.04em; }}

  /* dropdowns */
  .Select-control {{ border-radius: 8px !important; border-color: {AXIS} !important; }}
  .is-focused .Select-control {{ border-color: #257de0 !important; box-shadow: 0 0 0 3px {ACCENT_BG} !important; }}
  .Select--multi .Select-value {{ background: {ACCENT_BG}; border-color: {ACCENT}; color: {INK}; border-radius: 6px; }}

  /* test type as two big buttons */
  .segmented {{ display: flex; flex-direction: column; gap: 8px; }}
  .segmented label {{ display: flex; align-items: center; gap: 10px; padding: 10px 14px; margin: 0;
                      border: 1px solid {BORDER}; border-radius: 10px; font-size: 14px; cursor: pointer; }}
  .segmented label:hover {{ border-color: {ACCENT}; }}
  .segmented label:has(input:checked) {{ background: {ACCENT_BG}; border-color: #257de0; font-weight: 600; }}
  .segmented input {{ margin: 0; accent-color: #257de0; }}

  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .chips label {{ display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; margin: 0;
                 border: 1px solid {BORDER}; border-radius: 999px; font-size: 12.5px; cursor: pointer; background: {SURFACE}; }}
  .chips label:hover {{ border-color: {ACCENT}; }}
  .chips label:has(input:checked) {{ background: {ACCENT_BG}; border-color: #257de0; }}
  .chips input {{ margin: 0; accent-color: #257de0; }}
  .inline {{ display: flex; flex-wrap: wrap; gap: 4px 14px; }}
  .inline label {{ font-size: 13px; cursor: pointer; display: inline-flex; align-items: center; }}
  .inline input {{ margin: 0 5px 0 0; accent-color: #257de0; }}

  /* key numbers above the chart */
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 14px; }}
  .tiles:empty {{ display: none; }}
  .tiles .card + .card {{ margin-top: 0; }}
  .tiles .card {{ border-left: 4px solid #257de0; }}
  .tile-label {{ font-size: 11.5px; color: {INK_2}; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
  .tile-value {{ font-size: 26px; font-weight: 650; margin-top: 6px; letter-spacing: -0.01em; font-variant-numeric: tabular-nums; }}
  .tile-note {{ font-size: 12.5px; color: {INK_2}; margin-top: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .tile-warn {{ background: {WARN_BG}; border-left-color: #f2a600 !important; }}
  .tile-warn .tile-value {{ color: {WARN_INK}; }}
  .tile-good {{ border-left-color: #00b894 !important; }}
  .tile-good .tile-value {{ color: {GOOD_INK}; }}

  .findings h4 {{ font-size: 12px; font-weight: 600; color: {INK_2}; margin: 14px 0 6px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .findings h4:first-child {{ margin-top: 0; }}
  .findings ul {{ margin: 0; padding-left: 20px; }}
  .findings li {{ font-size: 14px; line-height: 1.55; margin-bottom: 3px; }}
  .findings b {{ font-weight: 600; }}

  @media (max-width: 1100px) {{
    .layout {{ grid-template-columns: 1fr; }}
    .sidebar {{ position: static; max-height: none; overflow: visible; }}
  }}
</style>
</head>
<body>{{%app_entry%}}<footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer></body>
</html>"""


def field(label, component, **kwargs):
    return html.Div([html.Label(label, className="field-label"), component], **kwargs)


def step(number, title, sub):
    return html.Div([html.Div([html.Span(str(number), className="step"), title], className="card-title"),
                     html.Div(sub, className="card-sub")])


def tile(label, value, note="", kind=""):
    return html.Div(className=f"card {kind}", children=[
        html.Div(label, className="tile-label"),
        html.Div(value, className="tile-value"),
        html.Div(note, className="tile-note", title=note),
    ])


app.layout = html.Div(children=[
    html.Div(className="topbar", children=[html.Div(className="topbar-inner", children=[
        html.H1("Radix heap benchmarks"),
        html.P("time tests (timeTests/data) · parameter tests (parameterTests/data)"),
    ])]),

    html.Div(className="layout", children=[
        # ================= left: settings
        html.Div(className="sidebar", children=[
            # ---- 1. test type
            html.Div(className="card", children=[
                step(1, "Test type", "Time tests compare the heaps, parameter tests compare settings of the SIMD radix heap."),
                dcc.RadioItems(id="kind", className="segmented", value="real",
                               options=[{"label": label, "value": k} for k, label in TYPE_LABELS.items()]),
                html.Div(style={"marginTop": "12px"}, children=[
                    field("Thesis picture (sets all options below)",
                          dcc.Dropdown(id="preset", placeholder="None – choose everything by hand", optionHeight=52,
                                       options=[{"label": p["label"], "value": k} for k, p in PRESETS.items()])),
                ]),
            ]),

            # ---- 2. files + test
            html.Div(className="card", children=[
                step(2, "Files and test", "Pick several CSV files to compare runs (line style = file)."),
                html.Div(className="stack", children=[
                    field("CSV files", dcc.Dropdown(id="files", multi=True)),
                    field("Test", dcc.Dropdown(id="test", clearable=False)),
                ]),
            ]),

            # ---- 3. x axis + fixed values of the other parameters
            html.Div(className="card", children=[
                step(3, "X axis and fixed values", "Every parameter that is not on the x axis gets one fixed value."),
                html.Div(className="params", children=[
                    field("X axis", dcc.Dropdown(id="x", clearable=False)),
                    *[field(f"Fixed: {DIM_LABELS[d]}", dcc.Dropdown(id=f"fix-{d}", clearable=False),
                            id=f"wrap-{d}", style={"display": "none"}) for d in DIMS],
                ]),
                html.Div(id="no-params", className="card-sub", style={"marginTop": "10px"}),
            ]),

            # ---- 4. what is shown
            html.Div(className="card", children=[
                step(4, "Display", "Heaps, values and axes."),
                html.Div(className="stack", children=[
                    field("Heaps", dcc.Checklist(id="heaps", className="chips")),
                    field("Compare to (relative time)",
                          dcc.Dropdown(id="compare", placeholder="None – show absolute times")),
                    field("Value", dcc.RadioItems(id="metric", className="inline", value="Median (ms)",
                                                  options=[{"label": "Median", "value": "Median (ms)"},
                                                           {"label": "Average", "value": "Average (ms)"}])),
                    field("Unit", dcc.RadioItems(id="perop", className="inline", value="total",
                                                 options=[{"label": "Total time", "value": "total"},
                                                          {"label": "Per operation (ns)", "value": "on"}])),
                    field("Axes", dcc.Checklist(id="axes", className="inline", options=["log x", "log y"],
                                                value=["log x", "log y"])),
                    field("Extras", dcc.Checklist(id="extras", className="inline", value=[],
                                                  options=[{"label": "Cache sizes of the server (x = elements / heap size)",
                                                            "value": "cache"}])),
                ]),
            ]),
        ]),

        # ================= right: results
        html.Div(className="content", children=[
            html.Div(id="tiles", className="tiles"),

            html.Div(className="card", children=[
                dcc.Graph(id="graph", style={"height": "580px"},
                          config={"displaylogo": False,
                                  "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
                                  "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "speedtest"}}),
            ]),

            # ---- automatic analysis of the chart above
            html.Div(className="card", children=[
                html.Div("Analysis", className="card-title"),
                html.Div("Computed from the values in the chart above (first chosen file is the reference file).",
                         className="card-sub"),
                html.Div(id="findings", className="findings"),
            ]),

            # ---- speedup map: two parameters at once
            html.Div(className="card", id="map-card", children=[
                html.Div("Speedup map", className="card-title"),
                html.Div("Time of heap A ÷ time of heap B for the x axis and one more parameter (all other parameters "
                         "fixed as on the left, first chosen file). Blue = A faster, orange = A slower.", className="card-sub"),
                html.Div(className="params", children=[
                    field("Heap A", dcc.Dropdown(id="map-a", clearable=False)),
                    field("Heap B (reference)", dcc.Dropdown(id="map-b", clearable=False)),
                    field("Second parameter (y axis)", dcc.Dropdown(id="map-y", clearable=False)),
                ]),
                dcc.Graph(id="map", style={"height": "460px"},
                          config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3,
                                                                                  "filename": "speedup_map"}}),
            ]),
            html.Div(id="scroll-done", style={"display": "none"}),

            html.Div(className="card", children=[
                html.Div("Values", className="card-title"),
                html.Div("Rows = x value, columns = heap (and file). Fastest value per row in bold.", className="card-sub"),
                dash_table.DataTable(
                    id="table", sort_action="native", export_format="csv", export_headers="display",
                    style_table={"overflowX": "auto"},
                    style_header={"backgroundColor": PAGE, "fontWeight": 600, "color": INK_2, "fontSize": "12px",
                                  "border": "none", "borderBottom": f"1px solid {AXIS}", "whiteSpace": "normal",
                                  "height": "auto", "textAlign": "right"},
                    style_cell={"fontFamily": FONT, "fontSize": "13px", "padding": "7px 12px", "border": "none",
                                "borderBottom": f"1px solid {GRID}", "fontVariantNumeric": "tabular-nums",
                                "textAlign": "right", "color": INK, "minWidth": "90px"},
                    style_data_conditional=[ZEBRA],
                ),
            ]),
        ]),
    ]),
])


# ---------------------------------------------------------------- callbacks
@app.callback(Output("files", "options"), Output("files", "value"), Input("kind", "value"))
def update_files(kind):
    files = csv_files(kind)
    options = [{"label": Path(f).stem, "value": f} for f in files]   # only the name, not the folder
    return options, files[:1]   # newest run of this type


@app.callback(Output("test", "options"), Output("test", "value"),
              Input("kind", "value"), Input("files", "value"), State("test", "value"))
def update_tests(kind, files, current):
    found = set(load_many(files)["Family"])
    options = [{"label": fam["label"], "value": fid} for fid, fam in FAMILIES.items()
               if fam["kind"] == kind and fid in found]
    values = [o["value"] for o in options]
    return options, (current if current in values else (values[0] if values else None))


@app.callback(Output("x", "options"), Output("x", "value"),
              *[Output(f"fix-{d}", "options") for d in DIMS],
              *[Output(f"fix-{d}", "value") for d in DIMS],
              *[Output(f"wrap-{d}", "style") for d in DIMS],
              Output("no-params", "children"), Output("axes", "value"),
              Input("files", "value"), Input("test", "value"), Input("x", "value"),
              *[Input(f"fix-{d}", "value") for d in DIMS], State("axes", "value"), Input("preset", "value"))
def update_params(files, test, x, *rest):
    values, axes, preset = rest[:len(DIMS)], rest[len(DIMS)] or [], rest[len(DIMS) + 1]
    hidden = {"display": "none"}
    rows = family_rows(files, test)
    if rows.empty:
        return [[], None] + [[]] * len(DIMS) + [None] * len(DIMS) + [hidden] * len(DIMS) + ["", axes]
    fam = FAMILIES[test]
    # a new test starts with its default x axis and default values
    chosen = {} if ctx.triggered_id == "test" else dict(zip(DIMS, values))
    x = None if ctx.triggered_id == "test" else x
    # a thesis picture sets its own x axis and fixed values
    picture = PRESETS.get(preset, {})
    use_picture = "x" in picture and picture["test"] == test and ctx.triggered_id in ("preset", "test", "files")
    if use_picture:
        x, chosen = picture["x"], dict(picture["fixed"])
    x, varying, fixed, _ = resolve(rows, fam, x, chosen)

    x_options = [{"label": DIM_LABELS[d], "value": d} for d in (varying or [x])]
    options = [[{"label": dim_value(d, v), "value": v} for v in fixed[d][0]] if d in fixed else [] for d in DIMS]
    chosen_values = [fixed[d][1] if d in fixed else None for d in DIMS]
    styles = [{} if d in fixed else hidden for d in DIMS]
    note = "" if fixed else "This test has no other parameters."
    # a new test / x axis: small linear ranges (group size, buckets) linear, everything else log
    if use_picture:
        axes = list(picture["axes"])
    elif ctx.triggered_id in (None, "test", "x"):
        axes = [a for a in axes if a != "log x"]
        if x not in LINEAR_X:
            axes = ["log x"] + axes
    return [x_options, x] + options + chosen_values + styles + [note, axes]


@app.callback(Output("heaps", "options"), Output("heaps", "value"),
              Output("compare", "options"), Output("compare", "value"),
              Input("files", "value"), Input("test", "value"), State("heaps", "value"), State("compare", "value"))
def update_heaps(files, test, selected, compare):
    rows = family_rows(files, test)
    if rows.empty:
        return [], [], [], None
    heaps = heap_order(rows["Heap"].unique())
    # plain text labels (components as labels break the chips when the options change)
    heap_options = [{"label": display_name(h), "value": h} for h in heaps]
    # keep the user's heap selection when switching files/tests (if those heaps exist)
    kept = [h for h in (selected or []) if h in heaps]
    several = len(files) > 1
    compare_options = [{"label": series_name(h, f, several), "value": f"{f}{SEP}{h}"}
                       for f in files for h in heap_order(rows.loc[rows["File"] == f, "Heap"].unique())]
    # the reference stays if it still exists (same heap in the new test / set by a thesis picture)
    compare = compare if compare in [o["value"] for o in compare_options] else None
    return heap_options, (kept or heaps), compare_options, compare


# ---- a thesis picture sets test, heaps, reference and axes (the other callbacks then run as usual)
# the options are set together with the values, because a dropdown drops a value that is not in its options
@app.callback(Output("kind", "value"), Output("files", "value", allow_duplicate=True),
              Output("test", "value", allow_duplicate=True), Output("heaps", "value", allow_duplicate=True),
              Output("compare", "value", allow_duplicate=True), Output("axes", "value", allow_duplicate=True),
              Output("metric", "value"), Output("perop", "value"),
              Output("files", "options", allow_duplicate=True), Output("test", "options", allow_duplicate=True),
              Output("heaps", "options", allow_duplicate=True), Output("compare", "options", allow_duplicate=True),
              Input("preset", "value"), State("kind", "value"), State("files", "value"),
              prevent_initial_call=True)
def apply_preset(preset, kind, files):
    if preset not in PRESETS:
        return (no_update,) * 12
    chosen = PRESETS[preset]
    new_kind = FAMILIES[chosen["test"]]["kind"]   # time tests or parameter tests
    # keep the chosen files of this test type, otherwise take the newest one
    if kind != new_kind or not files:
        files = csv_files(new_kind)[:1]
    rows = family_rows(files, chosen["test"])
    if rows.empty:
        return (no_update,) * 12
    heaps = [h for h in heap_order(rows["Heap"].unique())
             if h not in chosen.get("exclude", []) and ("only" not in chosen or h in chosen["only"])]
    compare = f"{files[0]}{SEP}{chosen['compare']}" if chosen["compare"] in set(rows["Heap"]) else None
    file_options = update_files(new_kind)[0]
    test_options = update_tests(new_kind, files, None)[0]
    heap_options, _, compare_options, _ = update_heaps(files, chosen["test"], None, None)
    return (new_kind, files, chosen["test"], heaps, compare, chosen["axes"], "Median (ms)", chosen.get("unit", "total"),
            file_options, test_options, heap_options, compare_options)


def axis_value(v, is_log):
    """Annotations on log axes need log10 coordinates."""
    return math.log10(v) if is_log and v > 0 else v


def message_figure(fig, text):
    fig.add_annotation(text=text, showarrow=False, font=dict(size=14, color=INK_2),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig, [], [], [], [], html.Div(text, className="card-sub")


# ---------------------------------------------------------------- automatic analysis
# reference heap for the analysis if nothing is chosen in "Compare to" (first one that exists)
REFERENCE_ORDER = ["AkibaRadixHeap", "PaperRadixHeap", "PartitionThreshold24", "BulkPushPT24",
                   "SimdRadixHeap", "SinglePush"]


TIE = 0.02   # differences below 2 % count as "the same" (measurement noise)


def ratio_text(r):
    if abs(r - 1) < 0.005:
        return f"{r:.2f}× (about the same)"
    if r < 1:
        return f"{r:.2f}× ({(1 - r) * 100:.0f} % faster)"
    return f"{r:.2f}× ({(r - 1) * 100:.0f} % slower)"


def num(v):
    return f"{int(v):,}"


def section(title, items):
    return [html.H4(title), html.Ul(items)] if items else []


def analyze(agg, x, unit, names, ref_key, noise):
    """Text findings for the chart: who is fastest where, speedups vs. a reference heap,
    where lines cross, how the time grows with x (+ jumps, e.g. cache) and how noisy the measurements are."""
    xs = DIM_SHORT[x]
    piv = agg.assign(key=agg["File"] + SEP + agg["Heap"]).pivot_table(index="X", columns="key", values="value")
    piv = piv.sort_index()
    out = []

    # ---- 1. who is the fastest, for which x values
    winners = piv.idxmin(axis=1).dropna()
    if len(piv.columns) > 1 and not winners.empty:
        runs = []
        for x_val, key in winners.items():
            if runs and runs[-1][0] == key:
                runs[-1][2] = x_val
            else:
                runs.append([key, x_val, x_val])
        items = [html.Li([html.B(names[k]), f" at {xs} {num(a)}" + ("" if a == b else f" – {num(b)}")])
                 for k, a, b in runs]
        if len(runs) > 3:
            items.append(html.Li("The winner changes often – check the lead below: "
                                 "if it is only ~1–2 %, these heaps/settings are practically the same."))
        # lead of the winner over the second fastest
        sorted_values = np.sort(piv.values, axis=1)
        lead = pd.Series(sorted_values[:, 1] / sorted_values[:, 0], index=piv.index).dropna()
        if not lead.empty:
            items.append(html.Li(f"Lead over the second fastest: median {lead.median():.2f}×, "
                                 f"largest {lead.max():.2f}× at {xs} {num(lead.idxmax())}"))
        counts = winners.value_counts()
        out += section(f"Fastest heap  ({names[counts.index[0]]} wins {counts.iloc[0]} of {len(winners)} x values)",
                       items)

    # ---- 2. every heap vs. the reference heap
    if ref_key in piv.columns and len(piv.columns) > 1:
        items = []
        for key in piv.columns:
            if key == ref_key:
                continue
            r = (piv[key] / piv[ref_key]).dropna()
            if r.empty:
                continue
            text = [html.B(names[key]), f": median {ratio_text(r.median())}, "
                    f"range {r.min():.2f}× – {r.max():.2f}×, best at {xs} {num(r.idxmin())}"]
            # where the line crosses the reference (faster <-> slower), differences below 2 % are ignored
            side, last_x = 0, None
            for x_val, value in r.items():
                now = -1 if value < 1 - TIE else (1 if value > 1 + TIE else 0)
                if now != 0:
                    if side != 0 and now != side:
                        word = "faster" if now < 0 else "slower"
                        text.append(f"; becomes {word} between {num(last_x)} and {num(x_val)}")
                    side, last_x = now, x_val
            if (r.sub(1).abs() <= TIE).all():
                text.append("; always within ±2 % (no real difference)")
            # trend of the ratio with growing x (rank correlation)
            elif len(r) >= 4:
                trend = pd.Series(r.values).corr(pd.Series(range(len(r))), method="spearman")
                if trend <= -0.6:
                    text.append(f"; gets relatively faster with growing {xs}")
                elif trend >= 0.6:
                    text.append(f"; gets relatively slower with growing {xs}")
            items.append(html.Li(text))
        out += section(f"Compared to {names[ref_key]}  (time ÷ reference time, below 1 = faster)", items)

    # ---- 3. how the time grows with x (log-log slope) and the biggest jump
    if unit != "ratio" and x in ("elements", "heapsize", "nodes") and len(piv) >= 3:
        items = []
        for key in piv.columns:
            s = piv[key].dropna()
            if len(s) < 3:
                continue
            slope = np.polyfit(np.log(s.index.astype(float)), np.log(s.values), 1)[0]
            # per x value: time per element (total time / x) or the per-operation value
            per = s / s.index if unit == "ms" and x != "heapsize" else s
            steps = (per / per.shift(1)).dropna()
            jump = (f"; biggest jump per operation ×{steps.max():.2f} between "
                    f"{num(per.index[per.index.get_loc(steps.idxmax()) - 1])} and {num(steps.idxmax())}"
                    if not steps.empty and steps.max() > 1.15 else "")
            items.append(html.Li([html.B(names[key]),
                                  f": b = {slope:.2f}, per-operation time ×{per.iloc[-1] / per.iloc[0]:.2f} "
                                  f"from {xs} {num(s.index[0])} to {num(s.index[-1])}{jump}"]))
        what = "time per operation ∝ x^b (0 = constant)" if unit == "ns" else "time ∝ x^b (1 = linear)"
        note = "  ·  jumps near 4k / 131k / 2.9M elements = L1 / L2 / L3 of the server" if x in CACHE_X else ""
        out += section(f"Growth with {xs}  ({what}){note}", items)

    # ---- 4. measurement noise: average vs. median of the 11 repetitions
    if noise is not None and not noise.empty:
        bad = noise[noise["diff"] > 0.05]
        worst = noise.loc[noise["diff"].idxmax()]
        items = [html.Li(f"Average and median differ by more than 5 % at {len(bad)} of {len(noise)} points "
                         f"(largest {worst['diff'] * 100:.1f} % – {names.get(worst['key'], worst['key'])}, "
                         f"{xs} {num(worst['X'])})")]
        out += section("Measurement noise", items)

    return out or [html.Div("Not enough data for an analysis.", className="card-sub")]


@app.callback(Output("graph", "figure"), Output("table", "data"), Output("table", "columns"),
              Output("table", "style_data_conditional"), Output("tiles", "children"),
              Output("findings", "children"),
              Input("files", "value"), Input("test", "value"), Input("x", "value"),
              *[Input(f"fix-{d}", "value") for d in DIMS],
              Input("heaps", "value"), Input("metric", "value"), Input("compare", "value"),
              Input("axes", "value"), Input("perop", "value"), Input("extras", "value"), Input("preset", "value"))
def update_graph(files, test, x, *rest):
    values, (heaps, metric, compare, axes, perop, extras, preset) = rest[:len(DIMS)], rest[len(DIMS):]
    fig = go.Figure()
    fig.update_layout(template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family=FONT, color=INK_2, size=12))
    rows = family_rows(files, test)
    if rows.empty or not heaps:
        return message_figure(fig, "Choose at least one CSV file, a test and a heap.")

    fam = FAMILIES[test]
    x, _, fixed, df = resolve(rows, fam, x, dict(zip(DIMS, values)))
    # only heaps that exist here (the selection can still be from the test before)
    heaps = [h for h in heaps if h in set(df["Heap"])]
    if not heaps:
        return message_figure(fig, "None of the chosen heaps exists for these values.")
    several = len(files) > 1
    log_x, log_y = "log x" in (axes or []), "log y" in (axes or [])

    df = df.copy()
    df["X"] = df[x]
    # a thesis picture can show only a part of the x axis (as long as its test is still chosen)
    zoom = PRESETS.get(preset, {}).get("zoom")
    if zoom and PRESETS[preset]["test"] == test:
        df = df[df["X"].between(*zoom)]
    # measurement noise (average vs. median) of the shown heaps, before anything gets scaled
    shown = df[df["Heap"].isin(heaps)].dropna(subset=["Average (ms)", "Median (ms)"])
    noise = None
    if not shown.empty:
        noise = shown.assign(key=shown["File"] + SEP + shown["Heap"],
                             diff=(shown["Average (ms)"] - shown["Median (ms)"]).abs() / shown["Median (ms)"])
        noise = noise[["key", "X", "diff"]].reset_index(drop=True)
    unit, y_title = "ms", "Total time (ms)"
    if perop == "on":
        # total time (ms) / number of operations -> time for ONE operation in nanoseconds
        op_name, ops = fam["per_op"]
        df[metric] = df[metric] * 1e6 / (df[ops] if isinstance(ops, str) else ops)
        unit, y_title = "ns", f"Time per {op_name} (ns)"

    # combine duplicate rows (same file + heap + x) -> median, keep min/max for the error bar
    agg = (df.groupby(["File", "Heap", "X"])[metric]
             .agg(value="median", low="min", high="max", rows="count").reset_index())
    duplicate_points = int((agg["rows"] > 1).sum())
    # rows without a value (e.g. "Average" in a CSV that only has the median) are not shown
    agg = agg.dropna(subset=["value"])
    if agg.empty:
        return message_figure(fig, f"No '{metric.split(' ')[0]}' values in the chosen CSV files – choose Median.")

    # ---- analysis (on the absolute values of the shown heaps)
    names = {f"{f}{SEP}{h}": series_name(h, f, several) for f, h in agg[["File", "Heap"]].drop_duplicates().values}
    if compare:
        ref_key = compare
    else:
        ref_heap = next((h for h in REFERENCE_ORDER if h in heaps), None)
        ref_key = f"{files[0]}{SEP}{ref_heap}" if ref_heap else None
    findings = analyze(agg[agg["Heap"].isin(heaps)], x, unit, names, ref_key, noise)

    if compare:
        ref_file, ref_heap = compare.split(SEP, 1)
        ref = (agg[(agg["File"] == ref_file) & (agg["Heap"] == ref_heap)][["X", "value"]]
               .rename(columns={"value": "ref"}))
        agg = agg.merge(ref, on="X", how="inner")
        for col in ["value", "low", "high"]:
            agg[col] = agg[col] / agg["ref"]
        unit, y_title = "ratio", f"Time relative to {series_name(ref_heap, ref_file, several)}  (below 1 = faster)"
        fig.add_hline(y=1.0, line_width=1, line_dash="dash", line_color=INK_2)

    # one line per (file, heap): color = heap, line style + marker = file
    series = []  # (name, dataframe)
    for i, file_name in enumerate(files):
        for heap in heap_order(heaps):
            d = agg[(agg["File"] == file_name) & (agg["Heap"] == heap)].sort_values("X")
            if d.empty:
                continue
            name = series_name(heap, file_name, several)
            series.append((name, d))
            fig.add_trace(go.Scatter(
                x=d["X"], y=d["value"], mode="lines+markers", name=name,
                line=dict(color=color_of(heap), width=2, dash=DASHES[i % len(DASHES)]),
                marker=dict(symbol=SYMBOLS[i % len(SYMBOLS)], size=8, color=color_of(heap),
                            line=dict(width=2, color=SURFACE)),
                error_y=dict(type="data", symmetric=False, array=d["high"] - d["value"],
                             arrayminus=d["value"] - d["low"], thickness=1, width=0, color=color_of(heap)),
                customdata=d[["rows"]],
                hovertemplate="%{y:.4g}" + ("" if unit == "ratio" else f" {unit}")
                              + "<span style='color:#999'>  · %{customdata[0]} row(s)</span><extra>%{fullData.name}</extra>",
            ))
    if not series:
        return message_figure(fig, "No data for these values.")

    # vertical lines where the elements stop fitting into L1 / L2 / L3 of the server
    # (drawn as traces, so they work on log and linear axes)
    if "cache" in (extras or []) and x in CACHE_X:
        x_min, x_max = agg["X"].min(), agg["X"].max()
        y_min, y_max = agg[["value", "low"]].min().min(), agg[["value", "high"]].max().max()
        for label, size in CACHE_SIZES:
            n = size / BYTES_PER_ELEMENT
            if x_min <= n <= x_max:
                fig.add_trace(go.Scatter(x=[n, n], y=[y_min, y_max], mode="lines", showlegend=False,
                                         hoverinfo="skip", line=dict(color=INK_2, width=1, dash="dot")))
                fig.add_annotation(x=axis_value(n, log_x), y=0.01, yref="paper", text=f"{label}<br>≈ {int(n):,} el.",
                                   showarrow=False, xanchor="left", yanchor="bottom", xshift=4, align="left",
                                   font=dict(size=11, color=INK_2))

    # selective direct labels: only when few lines, at the end of each line, in text ink (not series color)
    if len(series) <= 4:
        for name, d in series:
            last = d.iloc[-1]
            fig.add_annotation(x=axis_value(last["X"], log_x), y=axis_value(last["value"], log_y),
                               text=name, showarrow=False, xanchor="left", xshift=10,
                               font=dict(size=12, color=INK_2))

    subtitle = ", ".join(Path(f).stem for f in files)
    subtitle += "".join(f"  ·  {DIM_SHORT[d]}: {dim_value(d, v)}" for d, (_, v) in fixed.items())
    fig.update_layout(
        title=dict(text=f"<b>{fam['label']}</b><br><span style='font-size:13px;color:{INK_2}'>{subtitle}</span>",
                   x=0, xanchor="left", y=0.98, yref="container", yanchor="top", font=dict(size=16, color=INK)),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, color=INK, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_2, size=12), title_text=""),
        margin=dict(l=70, r=200 if len(series) <= 4 else 30, t=105, b=60),
    )
    axis_style = dict(gridcolor=GRID, gridwidth=1, linecolor=AXIS, linewidth=1, zeroline=False,
                      ticks="outside", tickcolor=AXIS, title_font=dict(size=13, color=INK_2))
    fig.update_xaxes(title=DIM_LABELS[x], type="log" if log_x else "linear",
                     showspikes=True, spikemode="across", spikethickness=1, spikecolor=AXIS, spikedash="solid",
                     **axis_style)
    fig.update_yaxes(title=y_title, type="log" if log_y else "linear", **axis_style)

    # ---- table: x value x series, fastest value per row in bold
    table, table_cols = None, []
    for idx, (name, d) in enumerate(series):
        col_id = f"c{idx}"
        table_cols.append((col_id, name))
        part = d[["X", "value"]].rename(columns={"value": col_id})
        table = part if table is None else table.merge(part, on="X", how="outer")
    table = table.sort_values("X")
    value_cols = [cid for cid, _ in table_cols]
    best = table.set_index("X")[value_cols].idxmin(axis=1).dropna()
    styles = [ZEBRA] + [{"if": {"filter_query": f"{{X}} = {int(n)}", "column_id": cid}, "fontWeight": 700}
                        for n, cid in best.items()]
    columns = [{"name": DIM_LABELS[x], "id": "X", "type": "numeric", "format": {"specifier": ",d"}}]
    columns += [{"name": title, "id": cid, "type": "numeric", "format": {"specifier": ".4g"}}
                for cid, title in table_cols]

    # ---- summary tiles at the largest x value that every shown series has
    common = set.intersection(*(set(d["X"]) for _, d in series))
    x_top = max(common) if common else max(table["X"])
    at_top = [(name, d.loc[d["X"] == x_top, "value"].iloc[0]) for name, d in series if (d["X"] == x_top).any()]
    fastest = min(at_top, key=lambda t: t[1])
    slowest = max(at_top, key=lambda t: t[1])
    x_txt = f"{DIM_SHORT[x]} {int(x_top):,}"
    tiles = [
        tile(f"Fastest at {x_txt}", fmt(fastest[1], unit), fastest[0], "tile-good"),
        tile(f"Slowest at {x_txt}", fmt(slowest[1], unit), slowest[0]),
        tile("Slowest ÷ fastest", f"{slowest[1] / fastest[1]:.2f}×" if fastest[1] > 0 else "–",
             f"{len(at_top)} series compared"),
        tile("⚠ Duplicate rows", f"{duplicate_points} points",
             "same measurement several times in a CSV – shown as median, error bar = min/max", "tile-warn")
        if duplicate_points else
        tile("✓ Data check", "One row per point", f"{len(series)} series · {len(df)} rows", ""),
    ]
    return fig, table.to_dict("records"), columns, styles, tiles, findings


# ---------------------------------------------------------------- speedup map (heatmap)
DEFAULT_MAP_A = ["SimdRadixHeap", "BulkPushPT24", "SimdRadixHeapWithBulkPush"]


@app.callback(Output("map-a", "options"), Output("map-a", "value"),
              Output("map-b", "options"), Output("map-b", "value"),
              Output("map-y", "options"), Output("map-y", "value"), Output("map-card", "style"),
              Input("files", "value"), Input("test", "value"), Input("x", "value"),
              State("map-a", "value"), State("map-b", "value"), State("map-y", "value"), Input("preset", "value"))
def update_map_controls(files, test, x, a, b, y, preset):
    rows = family_rows((files or [])[:1], test)
    if rows.empty:
        return [], None, [], None, [], None, {"display": "none"}
    fam = FAMILIES[test]
    x, varying, _, _ = resolve(rows, fam, x, {})
    second = [d for d in varying if d != x]
    if not second:   # only one parameter -> no map
        return [], None, [], None, [], None, {"display": "none"}
    heaps = heap_order(rows["Heap"].unique())
    options = [{"label": display_name(h), "value": h} for h in heaps]
    # a thesis picture with a speedup map sets heap A, heap B and the y axis
    picture = PRESETS.get(preset, {})
    if "map" in picture and picture["test"] == test and (ctx.triggered_id != "x" or x == picture.get("x")):
        a, b, y = picture["map"]
    if a not in heaps:
        a = next((h for h in DEFAULT_MAP_A if h in heaps), heaps[0])
    if b not in heaps or b == a:
        b = next((h for h in REFERENCE_ORDER if h in heaps and h != a), heaps[-1])
    # default y: the parameter that gives the most filled cells together with x
    y = y if y in second else max(second, key=lambda d: len(rows[[d, x]].drop_duplicates()))
    return (options, a, options, b, [{"label": DIM_LABELS[d], "value": d} for d in second], y, {})


@app.callback(Output("map", "figure"),
              Input("files", "value"), Input("test", "value"), Input("x", "value"),
              *[Input(f"fix-{d}", "value") for d in DIMS],
              Input("map-a", "value"), Input("map-b", "value"), Input("map-y", "value"), Input("metric", "value"))
def update_map(files, test, x, *rest):
    values, (a, b, y, metric) = rest[:len(DIMS)], rest[len(DIMS):]
    fig = go.Figure()
    fig.update_layout(template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family=FONT, color=INK_2, size=12), margin=dict(l=90, r=30, t=30, b=60))
    rows = family_rows((files or [])[:1], test)
    if rows.empty or not (a and b and y):
        return fig
    fam = FAMILIES[test]
    x, _, fixed, _ = resolve(rows, fam, x, dict(zip(DIMS, values)))
    # all fixed values except the one on the y axis of the map
    for dim, (_, value) in fixed.items():
        if dim != y:
            rows = rows[rows[dim] == value]
    times = rows.groupby(["Heap", y, x])[metric].median()
    if a not in times.index.get_level_values(0) or b not in times.index.get_level_values(0):
        return fig
    ratio = (times.loc[a] / times.loc[b]).dropna().unstack(x).sort_index()   # rows = y, columns = x
    if ratio.empty:
        return fig

    log_ratio = np.log2(ratio.values.astype(float))
    limit = max(np.nanmax(np.abs(log_ratio)), 0.1)
    ticks = [t for t in [0.25, 0.5, 0.71, 0.85, 1, 1.18, 1.41, 2, 4] if abs(math.log2(t)) <= limit * 1.05]
    text = [[("" if math.isnan(v) else f"{v:.2f}") for v in row] for row in ratio.values]
    fig.add_trace(go.Heatmap(
        x=[num(v) for v in ratio.columns], y=[dim_value(y, v) for v in ratio.index], z=log_ratio,
        text=text, zmid=0, zmin=-limit, zmax=limit, xgap=2, ygap=2,
        # diverging: blue = A faster, light gray = same, orange = A slower
        colorscale=[[0, "#165297"], [0.25, "#7aaeec"], [0.5, "#f0f0f0"], [0.75, "#f8b98f"], [1, "#b8501b"]],
        colorbar=dict(title=dict(text="A ÷ B", side="right"), tickvals=[math.log2(t) for t in ticks],
                      ticktext=[f"{t:g}×" for t in ticks], outlinewidth=0, thickness=12),
        hovertemplate=f"{DIM_SHORT[x]} %{{x}}<br>{DIM_SHORT[y]} %{{y}}<br>A ÷ B = %{{text}}<extra></extra>",
    ))
    # write the value into every cell: white on the dark cells, dark text on the light ones
    # (position by row and column number: labels like "100" would be read as a position on the axis)
    for i in range(len(ratio.index)):
        for j in range(len(ratio.columns)):
            if text[i][j]:
                dark = abs(log_ratio[i][j]) > 0.5 * limit
                fig.add_annotation(x=j, y=i, text=text[i][j], showarrow=False,
                                   font=dict(size=12, color="white" if dark else INK))
    fig.update_xaxes(title=DIM_LABELS[x], type="category", showgrid=False)
    fig.update_yaxes(title=DIM_LABELS[y], type="category", showgrid=False)
    fig.update_layout(title=dict(text=f"{display_name(a)}  ÷  {display_name(b)}", x=0, xanchor="left",
                                 font=dict(size=14, color=INK)), margin=dict(t=50))
    return fig


# pictures with a speedup map: jump down to the map, otherwise it is easy to miss below the chart
app.clientside_callback(
    """function (picture) {
        if (MAP_PICTURES.includes(picture)) {
            setTimeout(() => document.getElementById("map-card").scrollIntoView({behavior: "smooth"}), 800);
        }
        return "";
    }""".replace("MAP_PICTURES", str([key for key, picture in PRESETS.items() if "map" in picture])),
    Output("scroll-done", "children"), Input("preset", "value"))


if __name__ == "__main__":
    app.run(debug=True)
