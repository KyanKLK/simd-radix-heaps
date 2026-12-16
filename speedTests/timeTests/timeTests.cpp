// Runtime benchmarks for all heaps:
// - T1: push n elements, then pop all of them (timed separately)
// - T2: on a heap that already holds n elements, repeatedly push a random number of elements and pop as many
// - T3: Dijkstra, (a) the whole algorithm and (b) only its heap operations (trace), on random graphs
//   with 1000 ... 3000000 nodes, 10 ... 2000 edges per node and weights up to 2^4-1 / 2^8-1 / 2^16-1
// SimdRadixHeap is also tested with bulkPush (WITH_BULKPUSH = true).

#include <string>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>
#include <fstream>

// only on linux: used to set fixed malloc settings in main
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "../../priorityQueues/StructuredHeap.cpp"
#include "../../priorityQueues/ScalarRadixHeap.cpp"
#include "../../priorityQueues/BinaryHeap.cpp"
#include "../../priorityQueues/AkibaRadixHeap.cpp"
#include "../../priorityQueues/SimdRadixHeap.cpp"
#include "../../dijkstra/runDijkstra.cpp"
#include "../../dijkstra/dijkstraTrace.cpp"

// output file, one line per measurement (read by the plot scripts)
constexpr char resultsPath[] = "data/timeTestsResults.csv";

using HeapSIMD = StructuredHeap<SimdRadixHeap>;

// Timing wrapper: prepare() runs untimed, test() is timed. Each repetition runs the test until
// at least minimumMs have passed and takes the mean; the result is median and average over all repetitions.
template <typename Heap, typename Prepare, typename Test>
void timeTest(const std::string& heapName, const std::string& testName, Prepare prepare, Test test) {
    const unsigned int safetyReps = 15;
    const double minimumMs = 3000.0;

    std::vector<double> times;

    for (unsigned int r = 0; r < safetyReps; r++) {
        double sum = 0.0;
        unsigned int runs = 0;
        while (sum < minimumMs) {
            Heap heapToTest;
            prepare(heapToTest);
            auto start = std::chrono::steady_clock::now();
            test(heapToTest);
            auto end = std::chrono::steady_clock::now();
            sum += std::chrono::duration<double, std::milli>(end - start).count();
            runs++;
        }
        times.push_back(sum / runs);
    }

    std::sort(times.begin(), times.end());
    double median = times[times.size() / 2];
    double average = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    std::cout << heapName << "\t~ " << testName << ": \t\t avg: " << average << " ms, \t med:" << median << " ms\n" << std::flush;

    // append the result to the CSV
    std::ofstream out(resultsPath, std::ios::app);
    out << testName << ";" << heapName << ";" << average << ";" << median << "\n";
}


// ---- helpers: push all elements one by one / pop until empty
template <typename Heap>
void pushOneByOne(Heap& testingHeap, const std::vector<unsigned int>& keys, const std::vector<unsigned int>& values) {
    for (unsigned int i = 0; i < keys.size(); i++) {
        testingHeap.push(keys[i], values[i]);
    }
}

template <typename Heap>
unsigned long long bulkPop(Heap& testingHeap) {
    unsigned long long checkSum = 0;
    while (testingHeap.size() != 0) {
        checkSum += testingHeap.pop().first;
    }
    return checkSum;
}

// ---- T1: push n elements, then pop all
// T1 for one heap
template <typename Heap, bool WITH_BULKPUSH = false>
void timeTest1(const std::string& heapName) {
    for (unsigned int numOfElements: {100, 300, 1000, 3000, 10000, 30000,
                                      100000, 300000, 1000000, 3000000, 10000000}) {
        // random keys and values (same seed for every heap)
        std::mt19937 gen(23456);
        // keys and values over the full unsigned int range [0, 2^32 - 1]
        std::uniform_int_distribution<unsigned int> keyDist(0, std::pow(2, 32) - 1);
        std::uniform_int_distribution<unsigned int> valueDist(0, std::pow(2, 32) - 1);

        std::vector<unsigned int> keys(numOfElements);
        std::vector<unsigned int> values(numOfElements);

        for (unsigned int i = 0; i < keys.size(); i++) {
            keys[i] = keyDist(gen);
            values[i] = valueDist(gen);
        }

        if constexpr (WITH_BULKPUSH) {
            std::vector<unsigned int> trialKeys;
            std::vector<unsigned int> trialValues;
            timeTest<Heap>(heapName, "Bulk-PUSH " + std::to_string(numOfElements),
                    [&](Heap&) { trialKeys = keys; trialValues = values; },
                    [&](Heap& h) { h.bulkPush(trialKeys.data(), trialValues.data(), static_cast<unsigned int>(trialKeys.size())); });
        } else {
            // time the pushes
            timeTest<Heap>(heapName, "Bulk-PUSH " + std::to_string(numOfElements),
                        [](Heap&) {},
                        [&](Heap& h) { pushOneByOne(h, keys, values); });

            // time the pops (the heap gets filled untimed first)
            timeTest<Heap>(heapName, "Bulk-POP " + std::to_string(numOfElements),
                        [&](Heap& h) { pushOneByOne(h, keys, values); },
                        [](Heap& h) { volatile unsigned long long sink = bulkPop(h); (void)sink; });
        }
    }
}

// ---- T2: mixed push/pop on a heap that already holds n elements
// T2 for one heap
template <typename Heap, bool WITH_BULKPUSH = false>
void timeTest2(const std::string& heapName) {
    // random keys and values (same seed for every heap)
    std::mt19937 gen(34567);
    // prefill keys and key deltas are between 0 and 2^16-1
    std::uniform_int_distribution<unsigned int> keyDeltaDis(0, (1u << 16) - 1);
    std::uniform_int_distribution<unsigned int> valueDist(0, std::pow(2, 32) - 1);

    unsigned int numOfOperations = 1000000;
    std::vector<unsigned int> keyDeltas(numOfOperations);
    std::vector<unsigned int> values(numOfOperations);
    std::vector<unsigned int> batchSizes(numOfOperations);

    for (unsigned int i = 0; i < values.size(); i++) {
        keyDeltas[i] = keyDeltaDis(gen);
        values[i] = valueDist(gen);
    }

    for (unsigned int maxBatchSize: {10, 100, 1000, 10000, 100000}) {
        std::uniform_int_distribution<int> batchSizeDis(0, maxBatchSize);

        for (unsigned int i = 0; i < values.size(); i++) {
            batchSizes[i] = batchSizeDis(gen);
        }

        for (unsigned int heapSize: {100, 300, 1000, 3000, 10000,
             30000, 100000, 300000, 1000000, 3000000}) {
            std::vector<unsigned int> prefillKeys(heapSize);
            std::vector<unsigned int> prefillValues(heapSize);

            for (unsigned int i = 0; i < heapSize; i++) {
                prefillKeys[i] = keyDeltaDis(gen);
                prefillValues[i] = valueDist(gen);
            }

            // prefill untimed, then time the push/pop sequence
            const std::string testName = "PushAndPopOnHeapsizeMaxBatch" + std::to_string(maxBatchSize) + " " + std::to_string(heapSize);
            timeTest<Heap>(heapName, testName,
                        [&](Heap& h) { pushOneByOne(h, prefillKeys, prefillValues); },
                        [&](Heap& h) { randomPopAndPushOperations<Heap, WITH_BULKPUSH>(h, numOfOperations, keyDeltas, values, batchSizes); });
        }
    }
}

// Repeatedly pushes a batch of new keys (lastPopped + delta) and then pops the same number.
template <typename Heap, bool WITH_BULKPUSH = false>
void randomPopAndPushOperations(Heap& heap, unsigned int numOfOperations,
                                const std::vector<unsigned int>& keyDeltas,
                                const std::vector<unsigned int>& values,
                                const std::vector<unsigned int>& batchSizes) {
    unsigned int pushed = 0;
    unsigned int nextBatch = 0;
    unsigned int lastPopped = 0;

    std::vector<unsigned int> batchKeys;
    std::vector<unsigned int> batchValues;

    while (pushed < numOfOperations) {
        unsigned int batchSize = std::min(batchSizes[nextBatch++ % batchSizes.size()], numOfOperations - pushed);

        batchKeys.resize(batchSize);
        batchValues.resize(batchSize);
        for (unsigned int i = 0; i < batchSize; ++i) {
            batchKeys[i]   = lastPopped + keyDeltas[pushed + i];
            batchValues[i] = values[pushed + i];
        }

        if constexpr (WITH_BULKPUSH) {
            heap.bulkPush(batchKeys.data(), batchValues.data(), batchSize);
        } else {
            for (unsigned int i = 0; i < batchSize; ++i) {
                heap.push(batchKeys[i], batchValues[i]);
            }
        }
        pushed += batchSize;

        // pop as many elements as were pushed
        for (unsigned int i = 0; i < batchSize && heap.size() != 0; ++i) {
            lastPopped = heap.pop().first;
        }
    }
}


// ---- T3: Dijkstra on random directed graphs, (a) the whole algorithm and (b) only its heap operations (trace)
using Results = std::vector<NodeResult>;

// T3 for one heap
template <typename Heap, bool WITH_BULKPUSH = false>
void timeTest3(const std::string& heapName) {
    // {edges per node, max weight}
    // - 10 ... 2000 edges per node with weights 1 - 2^16-1
    // - 100 edges per node with smaller weights 1 - 2^4-1 and 1 - 2^8-1
    const std::vector<std::pair<unsigned int, unsigned int>> graphTypes = {
        {10, 65535}, {40, 65535}, {70, 65535}, {100, 65535}, {500, 65535}, {2000, 65535},
        {100, 15}, {100, 255}};

    for (const auto& [numOfEdges, maxWeight] : graphTypes) {
        for (unsigned int numOfNodes: {1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000}) {
            // a node can only have edges to the other nodes -> not possible if there are not enough nodes
            if (numOfEdges >= numOfNodes) continue;
            // more than 300000 nodes with 2000 edges are too many edges (1000000 nodes = 2 billion edges, 16 GB) and take too long
            if (numOfEdges >= 2000 && numOfNodes > 300000) continue;

            // the seed of the graph is fixed, so every heap gets the same graph and the same trace
            const Graph graph = generateRandomGraph(numOfNodes, numOfEdges, maxWeight);
            const HeapTrace trace = recordDijkstraTrace(graph);
            // e.g. "Nodes40EdgesMaxWeight65535 100000" -> the number at the end is the x-axis in the plot
            const std::string graphName = "Nodes" + std::to_string(numOfEdges) + "EdgesMaxWeight" + std::to_string(maxWeight) + " " + std::to_string(numOfNodes);

            // (a) whole dijkstra
            timeTest<Results>(
                heapName, "DijkstraGraphTestwith" + graphName,
                [](Results&) {},
                [&](Results& results) {
                    if constexpr (WITH_BULKPUSH) results = dijkstraBulkPush<Heap>(graph);
                    else                         results = dijkstraSinglePush<Heap>(graph);
                });

            // (b) only the heap operations of dijkstra
            // bulkPush changes its input -> it gets a fresh copy of the trace before every run (not timed)
            std::vector<unsigned int> traceKeys;
            std::vector<unsigned int> traceValues;
            timeTest<Heap>(
                heapName, "DijkstraTraceWith" + graphName,
                [&](Heap&) {
                    if constexpr (WITH_BULKPUSH) { traceKeys = trace.keys; traceValues.assign(trace.keys.size(), 0); }
                },
                [&](Heap& h) {
                    unsigned long long checkSum;
                    if constexpr (WITH_BULKPUSH) checkSum = replayTraceBulk(h, trace, traceKeys, traceValues);
                    else                         checkSum = replayTrace(h, trace);
                    volatile unsigned long long sink = checkSum; (void)sink;
                });
        }
    }
}

int main() {
    // ---- fixed memory settings (only on linux, the server)
    // Fresh memory from the OS is slow at its first use, and malloc decides on its own when to ask for it.
    // That made the same test sometimes fast and sometimes slow, so malloc is told to always reuse its memory:
    #ifdef __GLIBC__
        mallopt(M_MMAP_MAX, 0);                 // always take memory from the normal heap (no extra new memory from the OS)
        mallopt(M_TRIM_THRESHOLD, 1073741824);  // keep freed memory (up to 1 GB) and don't give it back to the OS
        std::cout << "malloc settings fixed\n";
    #endif

    // create the CSV file with a header line if it is new
    {
        std::ofstream out(resultsPath, std::ios::app | std::ios::ate);
        if (!out) { std::cerr << "could not open " << resultsPath << "\n"; return 1; }

        if (out.tellp() == std::streampos{0}) {
            out << "Test;Heap;Average (ms);Median (ms)\n";
            std::cout << "new CSV file, header written\n\n";
        }
    }

    if (true) {
        std::cout << " =============== T1: BULK push & pop =============== \n";
        timeTest1<StructuredHeap<ScalarRadixHeap>>("ScalarRadixHeap");
        timeTest1<StructuredHeap<AkibaRadixHeap>>("AkibaRadixHeap");
        timeTest1<StructuredHeap<SimdRadixHeap>>("SimdRadixHeap");
        timeTest1<StructuredHeap<BinaryHeap>>("BinaryHeap");

        timeTest1<HeapSIMD, true>("SimdRadixHeapWithBulkPush");
    }

    if (true) {
        std::cout << " =============== T2: RANDOM PUSH AND POP ON A HEAP WITH ... ELEMENTS =============== \n";
        timeTest2<StructuredHeap<ScalarRadixHeap>>("ScalarRadixHeap");
        timeTest2<StructuredHeap<AkibaRadixHeap>>("AkibaRadixHeap");
        timeTest2<StructuredHeap<SimdRadixHeap>>("SimdRadixHeap");
        timeTest2<StructuredHeap<BinaryHeap>>("BinaryHeap");

        timeTest2<HeapSIMD, true>("SimdRadixHeapWithBulkPush");
    }

    if (true) {
        std::cout << " =============== T3: DIJKSTRA ALGORITHM =============== \n";
        timeTest3<StructuredHeap<ScalarRadixHeap>>("ScalarRadixHeap");
        timeTest3<StructuredHeap<AkibaRadixHeap>>("AkibaRadixHeap");
        timeTest3<StructuredHeap<SimdRadixHeap>>("SimdRadixHeap");
        timeTest3<StructuredHeap<BinaryHeap>>("BinaryHeap");

        timeTest3<HeapSIMD, true>("SimdRadixHeapWithBulkPush");
    }

}
