# Experiment_RadixHeap

Experiments for my bachelor thesis in computer science:

- Title: **Optimizing Radix Heaps with SIMD Instructions**

The repository contains my own radix heap (scalar and with AVX2/SIMD), two baseline heaps,
unit tests and a speed test with an interactive dashboard to compare all of them.


## Folder structure

```
Experiment_RadixHeap/
├── README.md                     this file
├── Experiment/
│   ├── priorityQueues/
│   │   ├── StructuredHeap.cpp        common interface wrapper (StructuredHeap)
│   │   ├── ScalarRadixHeap.cpp       my scalar radix heap
│   │   ├── SimdRadixHeap.cpp         my radix heap with SIMD (AVX2)
│   │   ├── SimdRadixHeapForTesting.cpp  copy of SimdRadixHeap with changeable thresholds + bulkPushNoPartition
│   │   ├── BinaryHeap.cpp            binary heap (std::priority_queue)
│   │   ├── AkibaRadixHeap.cpp        wrapper around Takuya Akiba's radix heap
│   │   └── external/radix_heap.h     Akiba's radix heap (github.com/iwiwi/radix-heap)
│   ├── dijkstra/
│   │   ├── generateGraph.cpp         random graph generator (Edge, Graph)
│   │   ├── runDijkstra.cpp           Dijkstra (single push / bulkPush)
│   │   └── dijkstraTrace.cpp         heap trace of a Dijkstra run (record and replay)
│   ├── unitTests/HeapUnitTests.cpp   unit tests for all heaps and Dijkstra
│   └── speedTests/
│       ├── runBothTests.cpp          runs the parameter tests and then the time tests
│       ├── dashboardRuntimes.py      interactive viewer for the results of both tests
│       ├── timeTests/
│       │   ├── timeTests.cpp             all speed tests
│       │   ├── createTimePlots.py        pictures (PNG) -> plots/
│       │   ├── data/                     result CSV files (+ log of the run)
│       │   └── plots/                    plots (PNG)
│       └── parameterTests/
│           ├── parameterTests.cpp        speed tests for the thresholds and the two bulkPush versions
│           ├── createParameterPlots.py   pictures (PNG) -> plots/
│           ├── data/                     result CSV files (+ log of the run)
│           └── plots/                    plots (PNG)
└── LaTeX_Bachelorarbeit/         the thesis (main.tex, chapters/, figures/) - not in git for now
```


## Interface

All heaps share the same interface, so tests and benchmarks can use any of them as a template parameter.
Keys and values are `unsigned int` (32 bit):

```cpp
    // SIZE function
    unsigned int size() const;

    // PUSH function
    void push(unsigned int key, unsigned int value);

    // POP function - removes and returns the element with the smallest key
    std::pair<unsigned int, unsigned int> pop();
```

`SimdRadixHeap` additionally offers a bulk push function:

```cpp
    // partitions all elements level by level with SIMD (fast for large batches)
    // ATTENTION: the input arrays are used as working memory and get overwritten
    void bulkPush(unsigned int* keys, unsigned int* values, unsigned int n);
```

Like every radix heap, the heaps are **monotone**: a pushed key must not be smaller than the last popped key
(this holds for Dijkstra). This is checked with `assert` in debug builds.


## Heap implementations

The following heaps get compared to the radix heap implementation with SIMD, to check if the heap is actually faster with SIMD.

| File | Class | Description |
|---|---|---|
| `SimdRadixHeap.cpp` | `SimdRadixHeap` | My radix heap with SIMD (AVX2) - see below |
| `ScalarRadixHeap.cpp` | `ScalarRadixHeap` | My radix heap without SIMD, same bucket structure |
| `AkibaRadixHeap.cpp` | `AkibaRadixHeap` | Wrapper around the radix heap by Takuya Akiba, a standard radix heap as a baseline |
| `BinaryHeap.cpp` | `BinaryHeap` | Wrapper around `std::priority_queue`, the general baseline |
| `StructuredHeap.cpp` | `StructuredHeap<Heap>` | Wrapper that brings every heap into the same interface and throws if `pop()` is called on an empty heap |

### How my radix heap works
- 33 buckets (one per bit of a 32 bit key + bucket 0 for keys equal to the last removed key).
  An element goes into bucket `32 - countl_zero(key ^ lastRemovedKey)`.
- Keys and values are stored in separate vectors per bucket (structure of arrays), so SIMD can load 8 keys at once.
- `bucketMin` stores the minimum of every bucket, so the new `lastRemovedKey` is known without searching.
- `occupied` is a 64 bit mask of the non-empty buckets - the first non-empty bucket is found with one `countr_zero`.

### What SIMD does (`SimdRadixHeap`)
When bucket 0 is empty, `pop()` has to redistribute the first non-empty bucket. Instead of pushing every element again,
`partitionIntoBuckets` splits the elements **level by level** from the highest possible bucket down:
- 8 keys are compared at once with a threshold (`_mm256_max_epu32` + `_mm256_cmpeq_epi32`),
- `movemask` + a precomputed pack table + `_mm256_permutevar8x32_epi32` write the matching elements
  directly to the end of the target bucket and the rest back to the front of the input,
- the minimum of the moved keys is computed with SIMD at the same time,
- levels that cannot get any element (the bit of `lastRemovedKey` is 1) are skipped,
- small rests (< 8 elements) are distributed scalar.

`bulkPush` uses the same partition for batches of at least 24 elements, smaller batches are inserted scalar.


## Unit tests

The unit tests check every heap (also the baselines) and make bugs in my implementation really unlikely.

| Test number | Test name | Description |
|---|---|---|
| 1 | `testSinglePushAndPop` | One push and one pop: correct element, correct size, heap empty afterwards |
| 2 | `testAgainstRandomReference` | 1,000,000 random pushes and pops in random blocks, compared with `std::priority_queue` after every pop |
| 3 | `testManyPushAndPopValue` | 1,000,000 pushes and then 1,000,000 pops - the values are checked with a hash function (`key = (value + 1001) % 234`) and the keys must come out sorted |
| 4 | `testBulkPushAgainstReference` | Like test 2, but with `bulkPush` (blocks of 0 - 100 and sometimes 1,000 - 20,000 elements), for `SimdRadixHeap` and `SimdRadixHeapForTesting` |
| 5 | `testDijkstra` | Dijkstra with `SimdRadixHeap` (single push and bulk push) on a small graph with known distances |

Build and run (from `Experiment/`):

```bash
g++ -std=c++20 -O3 -mavx2 unitTests/HeapUnitTests.cpp -o heapUnitTests
./heapUnitTests
```


## Speed tests

`timeTests/timeTests.cpp` measures every heap. Every test point is repeated until at least **3000 ms** are measured,
and this is done **15 times** - the CSV file contains the average and the median of these 15 repetitions.
The results are appended to `resultsPath` (set at the top of `timeTests.cpp`, relative to the `timeTests/` folder, so the file lands in `data/`).

| Test | Name in the CSV | What gets measured | Sizes |
|---|---|---|---|
| T1 | `Bulk-PUSH n` / `Bulk-POP n` | n single pushes into an empty heap / n pops from a filled heap | n = 100 … 10,000,000 |
| T1 bulk | `Bulk-PUSH n` (heap `SimdRadixHeapWithBulkPush`) | the same keys with one `bulkPush` call | n = 100 … 10,000,000 |
| T2 | `PushAndPopOnHeapsizeMaxBatchB m` | heap prefilled with m elements, then 1,000,000 pushes in random batches of 0 … B elements, each followed by the same number of pops | B = 10 … 100,000, m = 100 … 3,000,000 |
| T3 | `DijkstraGraphTestwithNodes{e}EdgesMaxWeight{w} n` | full Dijkstra on a random directed graph with n nodes, e edges per node and weights 1 … w | n = 1,000 … 3,000,000; e = 10 … 2,000 (w = 2^16-1); w = 2^4-1 / 2^8-1 (e = 100) |
| T3 trace | `DijkstraTraceWithNodes{e}EdgesMaxWeight{w} n` | only the heap operations of one Dijkstra run (recorded once, then replayed) - the graph is not part of the time | same as T3 |

Graphs with e ≥ n are skipped, and with 2,000 edges per node only graphs up to 300,000 nodes are measured (memory).

The bulk variant `SimdRadixHeapWithBulkPush` (= `SimdRadixHeap` with `bulkPush`)
is measured in every test where a batch of elements is pushed at once (T2: every batch with one call, T3: all neighbors of a removed node
with one call).

Build and run (from `Experiment/speedTests/timeTests/`, the full run takes several hours):

```bash
g++ -std=c++20 -O3 -mavx2 -DNDEBUG timeTests.cpp -o timeTests
./timeTests
```

`-DNDEBUG` removes the `assert`s - without it, every `push`/`bulkPush` also checks the monotone property and the times are wrong.

> **Before a new run:** change `resultsPath` to a new file name (e.g. `data/timeTestsResults_run2.csv`) - otherwise the new results get appended
> to the old file and every test point appears twice.


## Parameter tests

`parameterTests/parameterTests.cpp` measures the parameters of `SimdRadixHeap` (Chapter 3 of the thesis).
It uses `SimdRadixHeapForTesting` - a copy of `SimdRadixHeap` where the two thresholds are static variables that can be changed before a test
and which still contains the old `bulkPushNoPartition`. Timing works like in the speed tests, but longer (15 × at least 3000 ms, median).

| Test | Heap name in the CSV | What gets measured |
|---|---|---|
| P1 | `PartitionThreshold t` | `partitionIntoBuckets` distributes the rest scalar below t elements, t ∈ {0, 8, 16, 24, 32, 40, 64, 100000}: popping 30 … 10⁵ elements (the threshold is only used when `pop()` redistributes a bucket) |
| P2 | `SinglePush32Buckets` / `BulkPush32BucketsPTx` | 10⁶ elements (keys over the whole 32 bit range) pushed into an empty heap: once one by one and with one `bulkPush` per group of g elements (g = 8 … 96, in steps of 4 between 16 and 40), with partition threshold 16 / 24 / 32 - shows from which group size on `bulkPush` is faster. Older CSV files also contain partition threshold 8 (`BulkPush32Buckets`) and keys in only the first 4 / 8 / 16 buckets |
| P3 | `SimdRadixHeap` / `...WithBulkPush` / `...WithBulkPushNoPartition` | single pushes vs. `bulkPush` vs. `bulkPushNoPartition`: n = 40 … 10⁷ elements into an empty heap |

The values in the project (`SimdRadixHeap.cpp`) are: partition threshold **24**, bulkPush threshold **32**.

Build and run (from `Experiment/speedTests/parameterTests/`, takes about 2.5 hours):

```bash
g++ -std=c++20 -O3 -mavx2 -DNDEBUG parameterTests.cpp -o parameterTests
./parameterTests
```

The results are appended to `resultsPath` (set at the top of `parameterTests.cpp`, a file in `parameterTests/data/`) and can be opened with the dashboard.


## Running both benchmarks

`speedTests/runBothTests.cpp` builds and runs the parameter tests first and then the time tests, each in its own folder
(so the results land in the `data/` folders). If one step fails, it stops.

```bash
cd Experiment/speedTests
g++ -std=c++20 runBothTests.cpp -o runBothTests
./runBothTests
```


## Looking at the results

**Interactive dashboard** (from `Experiment/speedTests/`; compare several CSV files, relative speed-ups, log axes, PNG export):

```bash
pip install dash pandas plotly
python dashboardRuntimes.py  # then open http://127.0.0.1:8050
```

**Static plots:** `python createTimePlots.py` (in `timeTests/`) and `python createParameterPlots.py` (in `parameterTests/`)
read the CSV from `data/` and save the PNG files into their `plots/` folder
(the CSV file is set with `CSV_FILE` at the top of each script).

The result CSV files (and the log of the run) of the measurements used in the thesis are part of the repository,
so all plots can be recreated without running the tests again.


## Requirements

- C++20 compiler with AVX2 support (tested with GCC / MinGW-w64 UCRT64 and GCC on Linux)
- a CPU with AVX2 (Intel Haswell / AMD Excavator or newer)
- Python 3 with `pandas`, `plotly`, `dash` (dashboard) or `matplotlib`, `seaborn` (static plots)
