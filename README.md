# Optimizing Radix Heaps with SIMD Instructions

Code, measurements and plots for the bachelor thesis
**"Optimizing Radix Heaps with SIMD Instructions – An AVX2 Implementation and Its Evaluation"**
by Kyan Köttner (Goethe University Frankfurt, 2026, supervisor: Prof. Dr. Ulrich Meyer).

A radix heap is a monotone priority queue that is well suited for Dijkstra's algorithm.
Its most expensive step is in `pop()`: all elements of one bucket have to be redistributed into lower buckets.
`SimdRadixHeap` does this step with AVX2 (8 keys at once) and offers a `bulkPush()` that inserts many elements at once with the same method.
When pushes and pops alternate on a large heap, this makes it two to three times faster than the same heap without SIMD, and up to about twice as fast as the optimized radix heap by Takuya Akiba.

**Read the thesis: [thesis.pdf](thesis.pdf)**


## Quick start

There is no build system, everything is built with one `g++` call.

```bash
# unit tests (about 15 seconds)
g++ -std=c++20 -O3 -mavx2 unitTests/HeapUnitTests.cpp -o heapUnitTests
./heapUnitTests

# recreate all plots of the thesis from the measured data
pip install numpy pandas matplotlib seaborn
cd speedTests/timeTests      && python createTimePlots.py
cd ../parameterTests         && python createParameterPlots.py
```

Requirements: an x86-64 CPU with AVX2, a C++20 compiler (tested with GCC on Linux and with MinGW-w64 on Windows) and Python 3.


## Structure

```
├── thesis.pdf               the bachelor thesis
├── priorityQueues/          the heaps
├── dijkstra/                graph generator, Dijkstra, and the recorded trace of its heap operations
├── unitTests/               unit tests for all heaps and for Dijkstra
└── speedTests/
    ├── timeTests/           benchmarks T1 – T3: code, measured data (CSV), plots
    ├── parameterTests/      benchmarks P1 – P3: code, measured data (CSV), plots
    ├── runBothTests.cpp     builds and runs both benchmarks
    └── dashboardRuntimes.py interactive viewer for the results
```


## The heaps

All heaps are in `priorityQueues/` and have the same interface: `push(key, value)`, `pop()` and `size()`, with 32 bit unsigned keys and values.

| Heap | File | What it is |
|---|---|---|
| `SimdRadixHeap` | `SimdRadixHeap.cpp` | The radix heap of the thesis: `pop()` and `bulkPush()` use AVX2 |
| `ScalarRadixHeap` | `ScalarRadixHeap.cpp` | The same radix heap without SIMD. Shows what SIMD alone changes |
| `AkibaRadixHeap` | `AkibaRadixHeap.cpp` | The radix heap by Takuya Akiba, an optimized radix heap as the baseline |
| `BinaryHeap` | `BinaryHeap.cpp` | `std::priority_queue`, the general baseline |

`SimdRadixHeapForTesting.cpp` is a copy of `SimdRadixHeap` with changeable thresholds for the parameter tests, and `StructuredHeap.cpp` is the common interface.

### Using `SimdRadixHeap`

The heap is a single file without dependencies. Compile with `-std=c++20 -mavx2`.

```cpp
#include <iostream>
#include <vector>
#include "priorityQueues/SimdRadixHeap.cpp"

int main() {
    SimdRadixHeap heap;

    heap.push(42, 1);                      // (key, value)
    heap.push(7, 2);

    std::vector<unsigned int> keys   = {30, 10, 20};
    std::vector<unsigned int> values = {3, 4, 5};
    heap.bulkPush(keys.data(), values.data(), 3);   // many elements at once

    while (heap.size() != 0) {
        const auto [key, value] = heap.pop();       // smallest key first
        std::cout << key << " (value " << value << ")\n";   // 7, 10, 20, 30, 42
    }
}
```

- **Monotone:** a pushed key must not be smaller than the last popped key. Dijkstra's algorithm fulfils this.
- **`bulkPush()` overwrites its two input arrays.** It uses SIMD for 32 or more elements.
- **`pop()` on an empty heap is not allowed.**


## The tests

### Unit tests

`unitTests/HeapUnitTests.cpp` tests every heap against `std::priority_queue` with 1,000,000 random pushes and pops, `bulkPush()` with groups of up to 20,000 elements, and Dijkstra on a small and on a random graph.
Build and run it as shown in the [Quick start](#quick-start). The last line is `Overall: Did all heaps pass?: yes`.

### Benchmarks

| Test | In the thesis | What is timed |
|---|---|---|
| T1 push | Test 1a | n pushes into an empty heap |
| T1 pop | Test 1b | n pops from a heap with n elements |
| T2 | Test 2 | 1,000,000 pushes and pops in groups on a filled heap |
| T3 | Test 3a | Dijkstra on a random graph, whole algorithm |
| T3 trace | Test 3b | only the heap operations of the same Dijkstra run |
| P1 – P3 | Section 3.2 | the two thresholds of `SimdRadixHeap` (24 and 32) |

Every test is repeated until 3 seconds are measured. This is done 15 times, and the median is the result.

```bash
cd speedTests/timeTests
g++ -std=c++20 -O3 -mavx2 -DNDEBUG timeTests.cpp -o timeTests
./timeTests                 # more than 12 hours

cd ../parameterTests
g++ -std=c++20 -O3 -mavx2 -DNDEBUG parameterTests.cpp -o parameterTests
./parameterTests            # about 2.5 hours
```

**Before a new run**, change `resultsPath` at the top of the `.cpp` file to a new file name.
The results are appended, so otherwise they land in the file with the measurements of the thesis.

<details>
<summary>Details: parameters, names in the CSV files, timing</summary>

The result files have one line per measurement. The number at the end of the test name is the value on the x-axis.

```
Test;Heap;Average (ms);Median (ms)
Bulk-PUSH 100;ScalarRadixHeap;0.00146683;0.00146265
```

| Test | Name in the CSV | Parameters |
|---|---|---|
| T1 push | `Bulk-PUSH n` | n = 100 … 10,000,000, keys over the whole 32 bit range |
| T1 pop | `Bulk-POP n` | n = 100 … 10,000,000 |
| T2 | `PushAndPopOnHeapsizeMaxBatch{g} m` | heap size m = 100 … 3,000,000, groups of 0 … g elements with g = 10 … 100,000 |
| T3 | `DijkstraGraphTestwithNodes{d}EdgesMaxWeight{w} n` | n = 1,000 … 3,000,000 nodes, d = 10 … 2,000 edges per node, weights 1 … w |
| T3 trace | `DijkstraTraceWithNodes{d}EdgesMaxWeight{w} n` | same as T3 |

| Test | Heap name in the CSV | Question |
|---|---|---|
| P1 | `PartitionThreshold{t}` | Below how many elements should the partition work without SIMD? |
| P2 | `SinglePush32Buckets`, `BulkPush32BucketsPT{t}` | From which group size on is `bulkPush()` faster than single pushes? |
| P3 | `SimdRadixHeap`, `SimdRadixHeapWithBulkPush`, `SimdRadixHeapWithBulkPushNoPartition` | Is the partition in `bulkPush()` worth it? |

- `SimdRadixHeapWithBulkPush` is not another class: it is `SimdRadixHeap` where every group is inserted with one `bulkPush()` call.
- The preparation of a test (for example filling the heap) is not timed, and all random generators have a fixed seed.
- `-DNDEBUG` is required, otherwise every push also checks the monotone property.
- On Linux the program sets two `mallopt` options (`M_MMAP_MAX = 0`, `M_TRIM_THRESHOLD = 1 GiB`), so freed memory is reused. Without this the times depended on the tests that ran before.
- Single tests can be switched off in `main()` (`if (true)` → `if (false)`).

</details>


## Results

Speedup of the SIMD heap, as the range over all parameters of a test (above 1 = the SIMD heap is faster):

| Test | Over `ScalarRadixHeap` | Over `AkibaRadixHeap` |
|---|---|---|
| T1 push (with `bulkPush()`) | 2.29 – 5.49 | 1.43 – 3.78 |
| T1 pop | 1.05 – 1.58 | 1.12 – 1.48 |
| T2 | 1.11 – 3.37 | 0.94 – 2.03 |
| T3 | 0.82 – 1.43 | 0.78 – 1.20 |
| T3 trace | 1.07 – 2.49 | 0.92 – 1.59 |

- **Large heaps favor SIMD.** The larger the heap, the more elements a `pop()` redistributes at once.
- **`bulkPush()` gives the larger speedup, but `pop()` takes most of the time**, so the speedup of `pop()` matters more.
- **Dijkstra as a whole does not get reliably faster**, because the heap takes too little of its running time.

T2: time of the SIMD heap divided by the time of Akiba's heap (below 1 = the SIMD heap is faster):

![T2: speedup map SIMD + bulkPush / Akiba](speedTests/timeTests/plots/T2_picture4.png)

Measured on an Intel Xeon Gold 6226R with Ubuntu 22.04 and GCC 11.4 (`-std=c++20 -O3 -mavx2 -DNDEBUG`), with one thread.


## Plots and dashboard

The two plot scripts read the CSV file in their `data/` folder and write the PNG files into `plots/` (see [Quick start](#quick-start)).

<details>
<summary>List of all plots and their figure numbers in the thesis</summary>

| File | Figure | Shows |
|---|---|---|
| `timeTests/plots/T1_picture1.png` | 23 | T1: time per push |
| `timeTests/plots/T1_picture2.png` | 24 | T1: time per pop |
| `timeTests/plots/T2_picture1.png` | 25 | T2: time over the heap size, all heaps |
| `timeTests/plots/T2_picture2.png` | 26 | T2: the same without `BinaryHeap` |
| `timeTests/plots/T2_picture3.png` | 27 | T2: time over the group size |
| `timeTests/plots/T2_picture4.png` | 28 | T2: speedup map, heap size × group size |
| `timeTests/plots/T3_picture1.png` | 29 | T3: whole Dijkstra relative to Akiba |
| `timeTests/plots/T3_picture2.png` | 30 | T3 trace: heap operations relative to Akiba |
| `timeTests/plots/T3_picture3.png` | 31 | T3 trace: speedup map, edges per node × nodes |
| `timeTests/plots/T3_picture4.png` | 32 | T3 trace: speedup map, max edge weight × nodes |
| `parameterTests/plots/P1_picture1.png` | 16 | P1: all partition thresholds relative to 24 |
| `parameterTests/plots/P1_picture2.png` | 15 | P1: the same without the thresholds 0 and 100000 |
| `parameterTests/plots/P2_picture1.png` | 20 | P2: `bulkPush()` in groups and single pushes |
| `parameterTests/plots/P2_picture2.png` | 17 | P2: partition thresholds 16 and 32 relative to 24 |
| `parameterTests/plots/P3_picture1.png` | 21 | P3: single pushes and `bulkPush()` relative to `bulkPushNoPartition()` |

</details>

`dashboardRuntimes.py` shows the same data interactively. It is a helper tool that was generated with an AI assistant (Claude) and is not part of the thesis.

```bash
cd speedTests
pip install dash pandas plotly
python dashboardRuntimes.py     # then open http://127.0.0.1:8050
```


## Credits and license

- **Radix heap by Takuya Akiba:** `priorityQueues/external/radix_heap.h` is taken unmodified from
  [github.com/iwiwi/radix-heap](https://github.com/iwiwi/radix-heap) (commit `f54eba0`), MIT License, see `priorityQueues/external/LICENSE`.
- **SimdQuickHeap:** the idea of splitting a bucket with SIMD comes from
  J. Breitling, R. Groot Koerkamp and M. Williams, *SimdQuickHeap: The QuickHeap Reconsidered*, ESA 2026,
  [doi:10.4230/LIPIcs.ESA.2026.16](https://doi.org/10.4230/LIPIcs.ESA.2026.16).
- **This code** is released under the [MIT License](LICENSE), Copyright (c) 2026 Kyan Köttner. The license covers the code, not the thesis.
