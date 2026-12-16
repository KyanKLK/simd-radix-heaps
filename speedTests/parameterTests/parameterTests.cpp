// Benchmarks for the tuning parameters of SimdRadixHeap (using the copy SimdRadixHeapForTesting):
// - P1: partition threshold, measured by popping all elements
// - P2: bulkPush threshold, push in groups of different sizes and see from which size bulkPush is faster
// - P3: bulkPush vs. bulkPushNoPartition vs. single pushes
// Build: g++ -std=c++20 -O3 -mavx2 -DNDEBUG parameterTests.cpp -o parameterTests

#include <string>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>
#include <fstream>
#include <cmath>

// only on Linux: used for the malloc settings in main
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "../../priorityQueues/SimdRadixHeapForTesting.cpp"

// output file for the results
constexpr char resultsPath[] = "data/parameterTestsResults.csv";

// heap for all tests (no StructuredHeap needed here)
using Heap = SimdRadixHeapForTesting;

// timing wrapper, same as in timeTests.cpp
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
    while (testingHeap.size() != 0){
        checkSum += testingHeap.pop().first;
    }
    return checkSum;
}

// ---- P1: PARTITION_THRESHOLD, measured by popping all elements
void runTest1PartitionThreshold() {
    for (unsigned int numOfElements : {30, 100, 300, 1000, 3000, 10000, 30000, 100000}) {
        std::mt19937 gen(23456);
        std::uniform_int_distribution<unsigned int> keyDist(0, std::pow(2, 32) - 1);
        std::uniform_int_distribution<unsigned int> valueDist(0, 20000);
        std::vector<unsigned int> keys(numOfElements);
        std::vector<unsigned int> values(numOfElements);

        for (unsigned int i = 0; i < numOfElements; i++) {
            keys[i] = keyDist(gen);
            values[i] = valueDist(gen);
        }

        for (unsigned int partitionThreshold : {0, 8, 16, 24, 32, 40, 64, 100000}) {
            Heap::PARTITION_THRESHOLD = partitionThreshold;
            timeTest<Heap>("PartitionThreshold" + std::to_string(partitionThreshold), "Bulk-POP " + std::to_string(numOfElements),
                        [&](Heap& h) { pushOneByOne(h, keys, values); },
                        [](Heap& h) { volatile unsigned long long sink = bulkPop(h); (void)sink; });
        }
    }
}


// ---- P2: BULKPUSH_THRESHOLD: push 1000000 elements in groups of different sizes
// bulkPush is measured with partition threshold 16, 24 and 32.
void runTest2BulkPushThreshold() {
    // threshold 0, so bulkPush never falls back to single pushes
    Heap::BULKPUSH_THRESHOLD = 0;
    const unsigned int numOfElements = 1000000;

    std::mt19937 gen(23456);
    std::uniform_int_distribution<unsigned int> keyDist(0, std::pow(2, 32) - 1);
    std::uniform_int_distribution<unsigned int> valueDist(0, 20000);
    std::vector<unsigned int> keys(numOfElements);
    std::vector<unsigned int> values(numOfElements);
    for (unsigned int i = 0; i < numOfElements; i++) {
        keys[i] = keyDist(gen);
        values[i] = valueDist(gen);
    }
    // the heap names keep "32Buckets" (keys over the whole 32 bit range), so old and new CSV files fit together
    const std::string name = "32Buckets";

    // single pushes ignore the groups and the partition threshold, so they are timed only once
    timeTest<Heap>("SinglePush" + name, "Bulk-PUSHinGroupsOf ",
                [](Heap&) {},
                [&](Heap& h) { pushOneByOne(h, keys, values); });

    for (unsigned int groupSize : {8, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96}) {
        // one vector per group, filled in the untimed prepare step
        const unsigned int numOfGroups = (numOfElements + groupSize - 1) / groupSize;
        std::vector<std::vector<unsigned int>> groupKeys(numOfGroups);
        std::vector<std::vector<unsigned int>> groupValues(numOfGroups);

        for (unsigned int partitionThreshold : {16, 24, 32}) {
            Heap::PARTITION_THRESHOLD = partitionThreshold;
            // the partition threshold is the end of the name: "PT16" / "PT24" / "PT32"
            const std::string ptName = "PT" + std::to_string(partitionThreshold);

            timeTest<Heap>("BulkPush" + name + ptName, "PUSHinGroupsOf " + std::to_string(groupSize),
                        [&](Heap&) {
                            for (unsigned int g = 0; g < numOfGroups; ++g) {
                                const unsigned int begin = g * groupSize;
                                const unsigned int end = std::min(begin + groupSize, numOfElements);
                                groupKeys[g].assign(keys.begin() + begin, keys.begin() + end);
                                groupValues[g].assign(values.begin() + begin, values.begin() + end);
                            }
                        },
                        [&](Heap& h) {
                            for (unsigned int g = 0; g < numOfGroups; ++g) {
                                h.bulkPush(groupKeys[g].data(), groupValues[g].data(), static_cast<unsigned int>(groupKeys[g].size()));
                            }
                        });
        }
    }
}


// ---- P3: bulkPush vs. bulkPushNoPartition vs. single pushes: n elements into an empty heap
void runTest3CompareBulkPush() {
    // same thresholds as in SimdRadixHeap
    Heap::PARTITION_THRESHOLD = 24;
    Heap::BULKPUSH_THRESHOLD = 32;

    for (unsigned int numOfElements : {40, 48, 56, 64, 72, 80, 88,
                                        100, 300, 1000, 3000, 10000, 30000, 100000, 300000,
                                        1000000, 3000000, 10000000}) {
        std::mt19937 gen(23456);
        std::uniform_int_distribution<unsigned int> keyDist(0, std::pow(2, 32) - 1);
        std::uniform_int_distribution<unsigned int> valueDist(0, 20000);
        std::vector<unsigned int> keys(numOfElements);
        std::vector<unsigned int> values(numOfElements);

        for (unsigned int i = 0; i < numOfElements; i++) {
            keys[i] = keyDist(gen);
            values[i] = valueDist(gen);
        }
        // bulkPush changes the input so it gets copied before every run (not timed)
        std::vector<unsigned int> trialKeys;
        std::vector<unsigned int> trialValues;
        const std::string testName = "Bulk-PUSH " + std::to_string(numOfElements);

        timeTest<Heap>("SimdRadixHeap", testName,
                    [](Heap&) {},
                    [&](Heap& h) { pushOneByOne(h, keys, values); });
        timeTest<Heap>("SimdRadixHeapWithBulkPush", testName,
                    [&](Heap&) { trialKeys = keys; trialValues = values; },
                    [&](Heap& h) { h.bulkPush(trialKeys.data(), trialValues.data(), numOfElements); });
        timeTest<Heap>("SimdRadixHeapWithBulkPushNoPartition", testName,
                    [&](Heap&) { trialKeys = keys; trialValues = values; },
                    [&](Heap& h) { h.bulkPushNoPartition(trialKeys.data(), trialValues.data(), numOfElements); });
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
        std::cout << " =============== P1: PARTITION THRESHOLD =============== \n";
        runTest1PartitionThreshold();
    }

    if (true) {
        std::cout << " =============== P2: BULKPUSH THRESHOLD =============== \n";
        runTest2BulkPushThreshold();
    }

    if (true) {
        std::cout << " =============== P3: bulkPush vs. bulkPushNoPartition =============== \n";
        runTest3CompareBulkPush();
    }
}
