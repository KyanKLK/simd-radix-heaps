# Optimizing Radix Heaps with SIMD Instructions

Code, measurements and plots for the bachelor thesis
**"Optimizing Radix Heaps with SIMD Instructions – An AVX2 Implementation and Its Evaluation"**
by Kyan Köttner (Goethe University Frankfurt, 2026, supervisor: Prof. Dr. Ulrich Meyer).

**The thesis: [thesis.pdf](thesis.pdf)**. It explains the heap step by step and discusses every measurement in this repository.

A radix heap is a monotone priority queue that is well suited for Dijkstra's algorithm.
Its most expensive step is in `pop()`: when the bucket with the smallest keys is taken apart,
all of its elements have to be redistributed into lower buckets.
This repository contains a radix heap in C++ that does this step with AVX2 (8 keys at once)
and that offers a `bulkPush()`, which inserts many elements at once with the same method.
It is compared with the same heap without SIMD, with the radix heap by Takuya Akiba and with `std::priority_queue`.

**Contents**

1. [Results at a glance](#results-at-a-glance)
2. [Quick start](#quick-start)
3. [Using the heap](#using-the-heap)
4. [How the heap works](#how-the-heap-works)
5. [Repository layout](#repository-layout)
6. [The heaps that are compared](#the-heaps-that-are-compared)
7. [Unit tests](#unit-tests)
8. [Benchmarks](#benchmarks)
9. [Plots and dashboard](#plots-and-dashboard)
10. [Requirements](#requirements)
11. [Credits](#credits)
12. [License](#license)


## Results at a glance

The table gives the speedup of the SIMD heap over the two other radix heaps, as the range over all parameters of a test.
A value above 1 means that the SIMD heap is faster. "SIMD + bulkPush" is the SIMD heap where groups of elements are inserted with `bulkPush()`.

| Test | Variant | Speedup over `ScalarRadixHeap` | Speedup over `AkibaRadixHeap` |
|---|---|---|---|
| T1 push: n elements into an empty heap | SIMD + bulkPush | 2.29 – 5.49 | 1.43 – 3.78 |
| T1 pop: n elements out of a filled heap | SIMD | 1.05 – 1.58 | 1.12 – 1.48 |
| T2: groups of pushes and pops on a filled heap | SIMD + bulkPush | 1.11 – 3.37 | 0.94 – 2.03 |
| T3: Dijkstra, whole algorithm | SIMD + bulkPush | 0.82 – 1.43 | 0.78 – 1.20 |
| T3 trace: Dijkstra, only the heap operations | SIMD + bulkPush | 1.07 – 2.49 | 0.92 – 1.59 |

What the measurements show:

- **Large heaps favor SIMD.** The larger the heap, the more elements a `pop()` redistributes at once, and the more SIMD pays off.
  Against Akiba's heap, the SIMD heap goes from slightly slower on small heaps to about twice as fast on large heaps.
- **`bulkPush()` gives the larger speedup, but on the smaller part of the work.** Pushing becomes up to 5.49 times faster, popping at most 1.58 times.
  `pop()` takes most of the time, so its speedup matters more when pushes and pops alternate.
- **Dijkstra as a whole does not get reliably faster.** In this Dijkstra implementation the heap takes too little of the running time.

The thesis calls these tests 1a (T1 push), 1b (T1 pop), 2 (T2), 3a (T3) and 3b (T3 trace). The names T1 – T3 and P1 – P3 are the ones used in the code and in the file names.

Push and pop in groups (T2): time of SIMD + bulkPush divided by the time of Akiba's heap, for every heap size and group size (below 1 = SIMD + bulkPush is faster):

![T2: speedup map SIMD + bulkPush / Akiba](speedTests/timeTests/plots/T2_picture4.png)

Time per push when n elements are pushed into an empty heap (T1):

![T1: time per push](speedTests/timeTests/plots/T1_picture1.png)

All numbers were measured on this system, with one thread and without AVX-512:

| | |
|---|---|
| CPU | Intel Xeon Gold 6226R, 2.9 GHz (up to 3.9 GHz), 16 cores |
| Caches | L1d 32 KiB and L2 1 MiB per core, L3 22 MiB shared |
| RAM | 503 GiB |
| Operating system | Ubuntu 22.04.5 LTS, Linux kernel 5.15 |
| Compiler and flags | GCC 11.4.0, `-std=c++20 -O3 -mavx2 -DNDEBUG` |

The raw data of these runs are in the repository (`data/` folders), so every plot can be recreated without measuring again.


## Quick start

Everything is built with a single `g++` call, there is no build system.

```bash
# 1. run the unit tests (about 15 seconds), from this folder
g++ -std=c++20 -O3 -mavx2 unitTests/HeapUnitTests.cpp -o heapUnitTests
./heapUnitTests

# 2. recreate the plots of the thesis from the measured data
pip install numpy pandas matplotlib seaborn
cd speedTests/timeTests      && python createTimePlots.py
cd ../parameterTests         && python createParameterPlots.py
```

The benchmarks themselves take many hours, see [Benchmarks](#benchmarks).


## Using the heap

The heap is a single file without dependencies: include `priorityQueues/SimdRadixHeap.cpp` and compile with `-std=c++20 -mavx2`.

```cpp
#include <iostream>
#include <vector>
#include "priorityQueues/SimdRadixHeap.cpp"

int main() {
    SimdRadixHeap heap;

    // single pushes: (key, value)
    heap.push(42, 1);
    heap.push(7, 2);

    // bulkPush: many elements at once (the two input arrays get overwritten)
    std::vector<unsigned int> keys   = {30, 10, 20};
    std::vector<unsigned int> values = {3, 4, 5};
    heap.bulkPush(keys.data(), values.data(), static_cast<unsigned int>(keys.size()));

    // pop returns the element with the smallest key
    while (heap.size() != 0) {
        const auto [key, value] = heap.pop();
        std::cout << key << " (value " << value << ")\n";   // 7, 10, 20, 30, 42
    }
}
```

### Interface

All heaps in this repository have the same interface, so tests and benchmarks take the heap as a template parameter.
Keys and values are `unsigned int` (32 bit).

```cpp
unsigned int size() const;

void push(unsigned int key, unsigned int value);

// removes and returns the element with the smallest key as {key, value}
std::pair<unsigned int, unsigned int> pop();
```

Only `SimdRadixHeap` has the bulk push:

```cpp
// inserts n elements at once, with SIMD if there are at least 32 of them
void bulkPush(unsigned int* keys, unsigned int* values, unsigned int n);
```

### Rules

- **Monotone:** like every radix heap, a pushed key must not be smaller than the last popped key. Dijkstra's algorithm fulfils this.
  Debug builds check it with `assert`; with `-DNDEBUG` a wrong key silently breaks the heap.
- **`bulkPush()` overwrites its input:** both arrays are used as working memory. Pass a copy if the data are needed afterwards.
- **`pop()` on an empty heap is not allowed.** The wrapper `StructuredHeap<Heap>` checks it and throws `std::out_of_range`.
- **x86 with AVX2 only**, and one heap must not be used from several threads at the same time.


## How the heap works

### Structure (`ScalarRadixHeap` and `SimdRadixHeap`)

- There are 33 buckets: one per bit of a 32 bit key, plus bucket 0 for keys equal to the last removed key.
  An element goes into bucket `32 - countl_zero(key ^ lastRemovedKey)`, the position of the highest bit in which the key differs from the last removed key.
- Keys and values are stored in two separate vectors per bucket (structure of arrays), so 8 keys can be loaded into one AVX2 register.
- `bucketMin` holds the smallest key of every bucket, so the new `lastRemovedKey` is known without searching the bucket.
- `occupied` is a bit mask of the non-empty buckets. The first non-empty bucket is found with one `countr_zero`.

### `pop()` with SIMD

If bucket 0 is empty, `pop()` takes the first non-empty bucket, makes its minimum the new `lastRemovedKey` and redistributes its elements.
`ScalarRadixHeap` pushes every element again. `SimdRadixHeap` calls `partitionIntoBuckets`, which splits the elements **bucket by bucket**, from the highest possible bucket down:

1. Eight keys are compared with the smallest key of the target bucket in one instruction (`_mm256_cmpgt_epi32`).
   A signed compare is enough, because all keys share bit 31 with `lastRemovedKey`. For bucket 32 the sign bit itself decides (`_mm256_srai_epi32`).
2. `_mm256_movemask_ps` turns the result into 8 bits. A precomputed table with 256 entries gives the permutation that packs the matching lanes to the front (`_mm256_permutevar8x32_epi32`).
   The matching elements are appended to the target bucket, the others are written back to the front of the input and are handled one bucket lower.
3. The minimum of the moved keys is computed in the same pass (`_mm256_blendv_epi8` + `_mm256_min_epu32`).
4. A bucket that cannot receive any key (its bit in `lastRemovedKey` is 1) is skipped.
5. Below 24 remaining elements the rest is distributed without SIMD, because SIMD does not pay off for so few elements.

The bucket vectors use an allocator that does not zero new memory (`NoInitAllocator`), because every store writes a full register of 8 elements and the unused part is cut off afterwards.

### `bulkPush()`

`bulkPush()` finds the largest key of the group, which gives the highest bucket that can receive an element, and then runs the same partition from that bucket down.
Groups of fewer than 32 elements are inserted one by one.

Both thresholds (24 and 32) come from the [parameter tests](#parameter-tests-p1--p3).


## Repository layout

```
Experiment/
├── README.md                        this file
├── thesis.pdf                       the bachelor thesis
├── LICENSE                          license of the code (MIT)
├── priorityQueues/
│   ├── SimdRadixHeap.cpp            the radix heap with SIMD (AVX2)
│   ├── ScalarRadixHeap.cpp          the same radix heap without SIMD
│   ├── SimdRadixHeapForTesting.cpp  copy of SimdRadixHeap with changeable thresholds + bulkPushNoPartition
│   ├── AkibaRadixHeap.cpp           wrapper around Takuya Akiba's radix heap
│   ├── BinaryHeap.cpp               wrapper around std::priority_queue
│   ├── StructuredHeap.cpp           common interface for all heaps
│   └── external/
│       ├── radix_heap.h             Akiba's radix heap, unmodified
│       └── LICENSE                  its license (MIT)
├── dijkstra/
│   ├── generateGraph.cpp            random graph generator
│   ├── runDijkstra.cpp              Dijkstra with single pushes and with bulkPush
│   └── dijkstraTrace.cpp            records the heap operations of a Dijkstra run and replays them
├── unitTests/
│   └── HeapUnitTests.cpp            unit tests for all heaps and for Dijkstra
└── speedTests/
    ├── runBothTests.cpp             builds and runs both benchmarks
    ├── dashboardRuntimes.py         interactive viewer for the results
    ├── timeTests/
    │   ├── timeTests.cpp            benchmarks T1 – T3 (all heaps)
    │   ├── createTimePlots.py       creates the plots of T1 – T3
    │   ├── data/                    measured results (CSV) and the log of the run
    │   └── plots/                   the plots (PNG)
    └── parameterTests/
        ├── parameterTests.cpp       benchmarks P1 – P3 (thresholds of SimdRadixHeap)
        ├── createParameterPlots.py  creates the plots of P1 – P3
        ├── data/                    measured results (CSV) and the log of the run
        └── plots/                   the plots (PNG)
```


## The heaps that are compared

| Class | File | Description |
|---|---|---|
| `SimdRadixHeap` | `SimdRadixHeap.cpp` | The radix heap of the thesis: `pop()` and `bulkPush()` use AVX2 |
| `ScalarRadixHeap` | `ScalarRadixHeap.cpp` | The same radix heap without SIMD. Shows what SIMD alone changes |
| `AkibaRadixHeap` | `AkibaRadixHeap.cpp` | Wrapper around the radix heap by Takuya Akiba, an optimized radix heap as the baseline |
| `BinaryHeap` | `BinaryHeap.cpp` | Wrapper around `std::priority_queue`, the general baseline |
| `SimdRadixHeapForTesting` | `SimdRadixHeapForTesting.cpp` | Copy of `SimdRadixHeap` for the parameter tests: both thresholds can be changed at run time, and it keeps the older `bulkPushNoPartition` |
| `StructuredHeap<Heap>` | `StructuredHeap.cpp` | Wrapper that gives every heap the same interface and throws if `pop()` is called on an empty heap |

In the results, `SimdRadixHeapWithBulkPush` is not another class: it is `SimdRadixHeap` where every group of elements is inserted with one `bulkPush()` call.


## Unit tests

Every heap is tested, also the baselines. `std::priority_queue` is the reference.

| Test | Name | What is checked | Heaps |
|---|---|---|---|
| 1 | `testSinglePushAndPop` | One push and one pop: correct element, correct size, heap empty afterwards | all |
| 2 | `testAgainstRandomReference` | 1,000,000 random pushes and pops in random blocks, compared with `std::priority_queue` after every pop | all |
| 3 | `testManyPushAndPopValue` | 1,000,000 pushes, then 1,000,000 pops. The key depends on the value (`key = (value + 1001) % 234`), so mixed up key/value pairs are noticed, and the keys must come out sorted | all |
| 4 | `testBulkPushAgainstReference` | Like test 2, but with `bulkPush()`: blocks of 0 – 100 and sometimes 1,000 – 20,000 elements | `SimdRadixHeap`, `SimdRadixHeapForTesting` |
| 5 | `testDijkstra` | Dijkstra with single pushes and with `bulkPush()` on a small graph with known distances and paths | `SimdRadixHeap` |
| 6 | `testDijkstraOnRandomGraph` | Dijkstra and its trace on a random graph (2,000 nodes, 100 edges each), distances and checksum compared with the `BinaryHeap` | `SimdRadixHeap` |

Build and run them as shown in the [Quick start](#quick-start). Every test prints `[PASS-Test…]` or `[FAIL-Test…]`. The last line is `Overall: Did all heaps pass?: yes`, and the exit code is 1 if a test fails.
Do not add `-DNDEBUG` here, so the `assert`s for the monotone property stay active.


## Benchmarks

### How the time is measured

Both benchmark programs use the same timing function:

- The preparation of a test (for example filling the heap) is not timed, only the tested operations are.
- A test is repeated until at least **3000 ms** are measured, and the mean of these runs is one result.
- This is done **15 times**. The CSV file contains the average and the **median** of these 15 results. The plots use the median.
- Every heap gets the same input, because all random generators have a fixed seed.
- On Linux the program sets two options of the memory allocator (`mallopt`: `M_MMAP_MAX = 0`, `M_TRIM_THRESHOLD = 1 GiB`), so freed memory is kept and reused.
  Without this, the same test was sometimes fast and sometimes slow, depending on the tests that ran before. On other systems these two lines are skipped.

The result files have one line per measurement:

```
Test;Heap;Average (ms);Median (ms)
Bulk-PUSH 100;ScalarRadixHeap;0.00146683;0.00146265
```

The number at the end of the test name is the value on the x-axis of the plots.

### Time tests (T1 – T3)

`timeTests/timeTests.cpp` measures all heaps.

| Test | In the thesis | Name in the CSV | What is timed | Parameters |
|---|---|---|---|---|
| T1 push | Test 1a | `Bulk-PUSH n` | n pushes into an empty heap, one by one (with bulkPush: one call for all n). Keys over the whole 32 bit range | n = 100 … 10,000,000 |
| T1 pop | Test 1b | `Bulk-POP n` | n pops from a heap with n elements | n = 100 … 10,000,000 |
| T2 | Test 2 | `PushAndPopOnHeapsizeMaxBatch{g} m` | The heap is filled with m elements. Then 1,000,000 elements are pushed in groups of 0 … g elements, and after every group the same number of elements is popped. New keys are the last popped key plus 0 … 2¹⁶-1 | g = 10 … 100,000; m = 100 … 3,000,000 |
| T3 | Test 3a | `DijkstraGraphTestwithNodes{d}EdgesMaxWeight{w} n` | Dijkstra on a random directed graph with n nodes, d edges per node and weights 1 … w | n = 1,000 … 3,000,000; d = 10 … 2,000 with w = 2¹⁶-1; d = 100 with w = 2⁴-1 and 2⁸-1 |
| T3 trace | Test 3b | `DijkstraTraceWithNodes{d}EdgesMaxWeight{w} n` | Only the heap operations of the same Dijkstra run: they are recorded once and then replayed, so the graph is not part of the time | same as T3 |

Graphs with d ≥ n are skipped, and d = 2,000 is only measured up to 300,000 nodes (memory).

Build and run from `speedTests/timeTests/`:

```bash
g++ -std=c++20 -O3 -mavx2 -DNDEBUG timeTests.cpp -o timeTests
./timeTests
```

The full run has 959 measurements of at least 45 seconds each, so it takes **more than 12 hours**. Single tests can be switched off in `main()` (`if (true)` → `if (false)`).

`-DNDEBUG` is required: without it every `push()` and `bulkPush()` also checks the monotone property, and the times are wrong.

### Parameter tests (P1 – P3)

`parameterTests/parameterTests.cpp` measures the two thresholds of `SimdRadixHeap`. It uses `SimdRadixHeapForTesting`, where both thresholds can be changed before a test.

| Test | Heap name in the CSV | What is timed | Question |
|---|---|---|---|
| P1 | `PartitionThreshold{t}` | Popping n = 30 … 100,000 elements, with partition threshold t ∈ {0, 8, 16, 24, 32, 40, 64, 100000}. 0 means always SIMD, 100000 never SIMD | Below how many elements should the partition work without SIMD? |
| P2 | `SinglePush32Buckets`, `BulkPush32BucketsPT{t}` | Pushing 1,000,000 elements into an empty heap: one by one, and in groups of 8 … 96 elements with one `bulkPush()` per group, with partition threshold t ∈ {16, 24, 32} | From which group size on is `bulkPush()` faster than single pushes? |
| P3 | `SimdRadixHeap`, `SimdRadixHeapWithBulkPush`, `SimdRadixHeapWithBulkPushNoPartition` | Pushing n = 40 … 10,000,000 elements into an empty heap with single pushes, with `bulkPush()` and with the older `bulkPushNoPartition()` | Is the partition in `bulkPush()` worth it? |

The values chosen from these tests are: partition threshold **24**, bulkPush threshold **32** (`PT` and `BT` in `SimdRadixHeap.cpp`).

Build and run from `speedTests/parameterTests/` (about 2.5 hours):

```bash
g++ -std=c++20 -O3 -mavx2 -DNDEBUG parameterTests.cpp -o parameterTests
./parameterTests
```

### Running both

`runBothTests.cpp` builds and runs the parameter tests and then the time tests, each in its own folder. It stops if one step fails.

```bash
cd speedTests
g++ -std=c++20 runBothTests.cpp -o runBothTests
./runBothTests
```

### Before a new run

The results are **appended** to the file in `resultsPath` (at the top of `timeTests.cpp` and `parameterTests.cpp`).
Change `resultsPath` to a new file name first, for example `data/timeTestsResults_run2.csv`.
Otherwise the new results land in the file with the measurements of the thesis and every test point appears twice.
To plot the new file, set `CSV_FILE` at the top of the plot script to its name.


## Plots and dashboard

### Plots of the thesis

`createTimePlots.py` and `createParameterPlots.py` read the CSV file from their `data/` folder and write the PNG files into their `plots/` folder.

| File | Figure in the thesis | Shows |
|---|---|---|
| `timeTests/plots/T1_picture1.png` | 23 | T1: time per push over n |
| `timeTests/plots/T1_picture2.png` | 24 | T1: time per pop over n |
| `timeTests/plots/T2_picture1.png` | 25 | T2: total time over the heap size m (group size up to 1,000), all heaps |
| `timeTests/plots/T2_picture2.png` | 26 | T2: the same without `BinaryHeap` |
| `timeTests/plots/T2_picture3.png` | 27 | T2: total time over the group size (heap size 3,000,000) |
| `timeTests/plots/T2_picture4.png` | 28 | T2: speedup map SIMD + bulkPush / Akiba, heap size × group size |
| `timeTests/plots/T3_picture1.png` | 29 | T3: whole Dijkstra relative to Akiba (100 edges per node) |
| `timeTests/plots/T3_picture2.png` | 30 | T3 trace: only the heap operations relative to Akiba (100 edges per node) |
| `timeTests/plots/T3_picture3.png` | 31 | T3 trace: speedup map SIMD + bulkPush / Akiba, edges per node × nodes |
| `timeTests/plots/T3_picture4.png` | 32 | T3 trace: speedup map SIMD + bulkPush / Akiba, max edge weight × nodes |
| `parameterTests/plots/P1_picture1.png` | 16 | P1: all partition thresholds relative to 24 |
| `parameterTests/plots/P1_picture2.png` | 15 | P1: the same without the thresholds 0 and 100000 |
| `parameterTests/plots/P2_picture1.png` | 20 | P2: `bulkPush()` in groups and single pushes over the group size |
| `parameterTests/plots/P2_picture2.png` | 17 | P2: partition thresholds 16 and 32 relative to 24 |
| `parameterTests/plots/P3_picture1.png` | 21 | P3: single pushes and `bulkPush()` relative to `bulkPushNoPartition()` |

In the speedup maps a value below 1 means that SIMD + bulkPush is faster, and gray cells were not measured.

### Interactive dashboard

`dashboardRuntimes.py` shows the same data interactively: choose the test, the heaps and the axes, compare several CSV files, show times relative to one heap and export a view as PNG.
It is a helper tool that was generated with an AI assistant (Claude) and is not part of the thesis.

```bash
cd speedTests
pip install dash pandas plotly
python dashboardRuntimes.py     # then open http://127.0.0.1:8050
```


## Requirements

- An x86-64 CPU with AVX2 (Intel Haswell or newer, AMD Excavator or newer)
- A C++20 compiler with GCC builtins, tested with GCC 11.4 on Linux and with GCC (MinGW-w64, UCRT64) on Windows
- Python 3 with `numpy`, `pandas`, `matplotlib` and `seaborn` for the plots, and `dash` and `plotly` for the dashboard

The numbers of the thesis come from the Linux system above. On other systems the benchmarks run as well, but the times differ.


## Credits

- **Radix heap by Takuya Akiba:** `priorityQueues/external/radix_heap.h` is taken unmodified from
  [github.com/iwiwi/radix-heap](https://github.com/iwiwi/radix-heap) (commit `f54eba0`), Copyright (c) 2015 Takuya Akiba, MIT License. The license text is in `priorityQueues/external/LICENSE`.
- **SimdQuickHeap:** the idea of splitting a bucket with SIMD comes from
  J. Breitling, R. Groot Koerkamp and M. Williams, *SimdQuickHeap: The QuickHeap Reconsidered*, ESA 2026,
  [doi:10.4230/LIPIcs.ESA.2026.16](https://doi.org/10.4230/LIPIcs.ESA.2026.16).


## License

The code in this repository is released under the [MIT License](LICENSE), Copyright (c) 2026 Kyan Köttner.
`priorityQueues/external/radix_heap.h` belongs to Takuya Akiba and has its own MIT license (`priorityQueues/external/LICENSE`).
The license covers the code, not the thesis (`thesis.pdf`).
