// Unit tests for all heaps:
// - Test 1: one push and one pop
// - Test 2: random pushes and pops, compared against std::priority_queue
// - Test 3: 1000000 pushes, then 1000000 pops; every value determines its key through a hash, so mixed up key/value pairs get noticed
// - Test 4 (only the heaps with bulkPush): random bulkPush blocks and pops, compared against std::priority_queue
// - Test 5: Dijkstra on a small hand-made graph, compared against the known shortest paths
// - Test 6: Dijkstra and its trace on a random graph, SimdRadixHeap compared against the BinaryHeap
// A heap needs size(), push(key, value) and pop() to be tested (see StructuredHeap).

#include "../priorityQueues/StructuredHeap.cpp"
#include "../priorityQueues/ScalarRadixHeap.cpp"
#include "../priorityQueues/BinaryHeap.cpp"
#include "../priorityQueues/AkibaRadixHeap.cpp"
#include "../priorityQueues/SimdRadixHeap.cpp"
#include "../priorityQueues/SimdRadixHeapForTesting.cpp"

#include "../dijkstra/runDijkstra.cpp"
#include "../dijkstra/dijkstraTrace.cpp"

#include <string>
#include <queue>
#include <random>
#include <functional>
#include <algorithm>
#include <iostream>
#include <vector>

// ---- Test 1: one push, one pop
template <typename Heap>
bool testSinglePushAndPop(const std::string& heapName) {
    Heap testingHeap;

    testingHeap.push(13, 1234);

    unsigned int sizeAfterOnePush = testingHeap.size();
    auto ePop = testingHeap.pop();

    if (ePop.first != 13 || ePop.second != 1234) {
        std::cout << "[FAIL-Test1] " << heapName << ": pop returned (" << ePop.first << ", " << ePop.second << ") the wrong element, expected (13, 1234)\n";
    } else if (sizeAfterOnePush != 1) {
        std::cout << "[FAIL-Test1] " << heapName << ": heap size should be one after one push but it is " << sizeAfterOnePush << "\n";
    } else if (testingHeap.size() != 0) {
        std::cout << "[FAIL-Test1] " << heapName << ": heap should be empty after one push and one pop\n";
    } else {
        std::cout << "[PASS-Test1] " << heapName << " - testSinglePushAndPop\n";
        return true;
    }
    return false; // something failed
}

// ---- Test 2: random pushes and pops, compared against std::priority_queue
template <typename Heap>
bool testAgainstRandomReference(const std::string& heapName) {
    Heap testingHeap;

    // reference heap
    std::priority_queue<unsigned int, std::vector<unsigned int>, std::greater<unsigned int>> trustedHeap;

    // fixed seed, so the test is reproducible
    std::mt19937 gen(12345);
    std::uniform_int_distribution<unsigned int> blockToPush(0, 30);
    std::uniform_int_distribution<unsigned int> blockToPop(0, 20);
    std::uniform_int_distribution<unsigned int> keyDist(0, 100);
    std::uniform_int_distribution<unsigned int> valueDist(0, 2000);

    unsigned int highestElementPopped = 0;
    unsigned int pushes = 0;
    unsigned int pops = 0;
    while (pushes < 1000000) {
        unsigned int numPush = blockToPush(gen);
        unsigned int numPop = blockToPop(gen);

        for (unsigned int i = 0; i < numPush; i++) {
            unsigned int keyToPush = keyDist(gen) + highestElementPopped;

            testingHeap.push(keyToPush, valueDist(gen));
            trustedHeap.push(keyToPush);

            pushes ++;
        }

        unsigned int toPop = std::min(pushes - pops, numPop);
        for (unsigned int i = 0; i < toPop; i++) {
            unsigned int testElement = testingHeap.pop().first;
            unsigned int trustedElement = trustedHeap.top();
            trustedHeap.pop();

            pops ++;

            highestElementPopped = std::max(trustedElement, highestElementPopped);
            if (testElement != trustedElement) {
                std::cout << "[FAIL-Test2] " << heapName << ": pop #" << pops << " returned " << testElement << ", expected " << trustedElement << "\n";
                return false;
            }
        }

        if (testingHeap.size() != pushes - pops) {
            std::cout << "[FAIL-Test2] " << heapName << ": size of the heap is #" << testingHeap.size() << ", but it should be #" << pushes - pops << "\n";
            return false;
        }
    }
    // pop the remaining elements
    while (pushes > pops) {
        unsigned int testElement = testingHeap.pop().first;
        unsigned int trustedElement = trustedHeap.top();
        trustedHeap.pop();

        pops ++;

        if (testElement != trustedElement) {
            std::cout << "[FAIL-Test2] " << heapName << ": pop #" << pops << " returned " << testElement << ", expected " << trustedElement << "\n";
            return false;
        }
    }

    if (testingHeap.size() != 0) {
        std::cout << "[FAIL-Test2] " << heapName << ": should be empty after: #" << pushes << " pushes and #" << pops << " pops\n";
        return false;
    }
    std::cout << "[PASS-Test2] " << heapName << " - testAgainstRandomReference\n";
    return true;
}

// ---- Test 3: many pushes, then many pops; key = (value + 1001) % 234, so every popped pair can be checked
template <typename Heap>
bool testManyPushAndPopValue(const std::string& heapName) {
    Heap testingHeap;

    // fixed seed, so the test is reproducible
    std::mt19937 gen(23456);
    std::uniform_int_distribution<unsigned int> valueDist(0, 2000);

    for (unsigned int i = 0; i < 1000000; i++) {
        unsigned int randomValue = valueDist(gen);
        unsigned int calculatedKey = (randomValue+1001) %234;
        testingHeap.push(calculatedKey, randomValue);
    }

    if (testingHeap.size() != 1000000){
        std::cout << "[FAIL-Test3] " << heapName << ": size after 1000000 pushes is #" << testingHeap.size() << "\n";
        return false;
    }

    unsigned int currentMin = 0;
    for (unsigned int i = 0; i < 1000000; i++) {
        auto ePop = testingHeap.pop();

        unsigned int calculatedKey = (ePop.second+1001) %234;

        if (calculatedKey != ePop.first) {
            std::cout << "[FAIL-Test3] " << heapName << ": the key from pop is #" << ePop.first << ", but with calculation the key for the value #" << ePop.second << " should be #" << calculatedKey <<"\n";
            return false;
        } else if (currentMin > ePop.first) {
            std::cout << "[FAIL-Test3] " << heapName << ": the key #" << ePop.first << " which got removed is smaller than the last removed minimum " << currentMin << "\n";
            return false;
        }
        currentMin = ePop.first;
    }

    if (testingHeap.size() != 0){
        std::cout << "[FAIL-Test3] " << heapName << ": size after 1000000 pushes and pops is #" << testingHeap.size() << " and not 0\n";
        return false;
    }

    std::cout << "[PASS-Test3] " << heapName << " - testManyPushAndPopValue\n";
    return true;
}


// ---- Test 4: random bulkPush blocks and pops, compared against std::priority_queue (like Test 2, but with bulkPush)
template <typename Heap>
bool testBulkPushAgainstReference(const std::string& heapName) {
    Heap testingHeap;

    // reference heap
    std::priority_queue<unsigned int, std::vector<unsigned int>, std::greater<unsigned int>> trustedHeap;

    // fixed seed, so the test is reproducible
    std::mt19937 gen(45678);
    std::uniform_int_distribution<unsigned int> blockToPush(0, 100);
    std::uniform_int_distribution<unsigned int> bigBlockToPush(1000, 20000);
    std::uniform_int_distribution<unsigned int> pickBigBlock(0, 49);
    std::uniform_int_distribution<unsigned int> blockToPop(0, 80);
    std::uniform_int_distribution<unsigned int> keyDist(0, 100000);
    std::uniform_int_distribution<unsigned int> valueDist(0, 2000);

    std::vector<unsigned int> keysToPush;
    std::vector<unsigned int> valuesToPush;

    unsigned int highestElementPopped = 0;
    unsigned int pushes = 0;
    unsigned int pops = 0;
    while (pushes < 1000000) {
        unsigned int numPush = (pickBigBlock(gen) == 0) ? bigBlockToPush(gen) : blockToPush(gen);
        unsigned int numPop = blockToPop(gen);

        keysToPush.clear();
        valuesToPush.clear();
        for (unsigned int i = 0; i < numPush; i++) {
            unsigned int keyToPush = keyDist(gen) + highestElementPopped;

            keysToPush.push_back(keyToPush);
            valuesToPush.push_back(valueDist(gen));
            trustedHeap.push(keyToPush);

            pushes ++;
        }
        // bulkPush overwrites keysToPush and valuesToPush, the reference heap already has its own copy
        testingHeap.bulkPush(keysToPush.data(), valuesToPush.data(), numPush);

        unsigned int toPop = std::min(pushes - pops, numPop);
        for (unsigned int i = 0; i < toPop; i++) {
            auto ePop = testingHeap.pop();
            unsigned int trustedElement = trustedHeap.top();
            trustedHeap.pop();

            pops ++;

            highestElementPopped = std::max(trustedElement, highestElementPopped);
            if (ePop.first != trustedElement) {
                std::cout << "[FAIL-Test4] " << heapName << ": pop #" << pops << " returned " << ePop.first << ", expected " << trustedElement << "\n";
                return false;
            }
        }

        if (testingHeap.size() != pushes - pops) {
            std::cout << "[FAIL-Test4] " << heapName << ": size of the heap is #" << testingHeap.size() << ", but it should be #" << pushes - pops << "\n";
            return false;
        }
    }
    // pop the remaining elements
    while (pushes > pops) {
        auto ePop = testingHeap.pop();
        unsigned int trustedElement = trustedHeap.top();
        trustedHeap.pop();

        pops ++;

        if (ePop.first != trustedElement) {
            std::cout << "[FAIL-Test4] " << heapName << ": pop #" << pops << " returned " << ePop.first << ", expected " << trustedElement << "\n";
            return false;
        }
    }

    if (testingHeap.size() != 0) {
        std::cout << "[FAIL-Test4] " << heapName << ": should be empty after: #" << pushes << " pushes and #" << pops << " pops\n";
        return false;
    }
    std::cout << "[PASS-Test4] " << heapName << " - testBulkPushAgainstReference\n";
    return true;
}


// ---- Test 5: Dijkstra on a small hand-made graph, with single pushes and with bulkPush (SimdRadixHeap)
bool testDijkstra() {
    // adjacency list: {target, weight}
    const Graph graph {
        {{1, 12}, {2, 3}, {3, 9}, {6, 4}}, // 0
        {{4, 1}, {5, 8}},                  // 1
        {{1, 4}, {3, 2}, {4, 10}},         // 2
        {{1, 1}, {4, 3}, {5, 10}},         // 3
        {{5, 0}, {2, 1}},                  // 4
        {{3, 2}},                          // 5
        {{4, 8}, {3, 4}},                  // 6
        {}                                 // 7
    };

    // expected {distance, previous node} per node
    const std::vector<NodeResult> expected{
        {0,   -1}, // 0
        {6,    3}, // 1
        {3,    0}, // 2
        {5,    2}, // 3
        {7,    1}, // 4
        {7,    4}, // 5
        {4,    0}, // 6
        {INF, -1}  // 7
    };

    const auto theTestResultForBulkPush = dijkstraBulkPush<StructuredHeap<SimdRadixHeap>>(graph);
    const auto theTestResultForSinglePush = dijkstraSinglePush<StructuredHeap<SimdRadixHeap>>(graph);

    if (theTestResultForBulkPush != expected) {
        std::cout << "[FAIL-Test5] SimdRadixHeap: dijkstraBulkPush returns the wrong result\n";
        return false;
    } else if (theTestResultForSinglePush != expected) {
        std::cout << "[FAIL-Test5] SimdRadixHeap: dijkstraSinglePush returns the wrong result\n";
        return false;
    }

    std::cout << "[PASS-Test5] SimdRadixHeap - testDijkstra\n";
    return true;
}


// ---- Test 6: Dijkstra and its trace on a random graph, SimdRadixHeap compared against the BinaryHeap
// (2000 nodes with 100 edges each, so bulkPush really uses SIMD)

// only the distances get compared (the parents can differ when two paths are equally short)
std::vector<unsigned int> distancesOf(const std::vector<NodeResult>& results) {
    std::vector<unsigned int> distances;
    for (const NodeResult& result : results) distances.push_back(result.distance);
    return distances;
}

bool testDijkstraOnRandomGraph() {
    using SimdHeap = StructuredHeap<SimdRadixHeap>;

    const Graph graph = generateRandomGraph(2000, 100);
    const HeapTrace trace = recordDijkstraTrace(graph);

    // expected results from the BinaryHeap
    const std::vector<unsigned int> expectedDistances = distancesOf(dijkstraSinglePush<StructuredHeap<BinaryHeap>>(graph));
    StructuredHeap<BinaryHeap> binaryHeap;
    const unsigned long long expectedCheckSum = replayTrace(binaryHeap, trace);

    // (a) whole Dijkstra, with single pushes and with bulkPush
    if (distancesOf(dijkstraSinglePush<SimdHeap>(graph)) != expectedDistances) {
        std::cout << "[FAIL-Test6] SimdRadixHeap: dijkstraSinglePush returns wrong distances\n";
        return false;
    }
    if (distancesOf(dijkstraBulkPush<SimdHeap>(graph)) != expectedDistances) {
        std::cout << "[FAIL-Test6] SimdRadixHeap: dijkstraBulkPush returns wrong distances\n";
        return false;
    }

    // (b) only the heap operations, with single pushes and with bulkPush
    SimdHeap heapSinglePush;
    if (replayTrace(heapSinglePush, trace) != expectedCheckSum || heapSinglePush.size() != 0) {
        std::cout << "[FAIL-Test6] SimdRadixHeap: replayTrace pops the wrong keys\n";
        return false;
    }
    // bulkPush overwrites its input, so it gets a copy of the trace
    std::vector<unsigned int> keys = trace.keys;
    std::vector<unsigned int> values(trace.keys.size(), 0);
    SimdHeap heapBulkPush;
    if (replayTraceBulk(heapBulkPush, trace, keys, values) != expectedCheckSum || heapBulkPush.size() != 0) {
        std::cout << "[FAIL-Test6] SimdRadixHeap: replayTraceBulk pops the wrong keys\n";
        return false;
    }

    std::cout << "[PASS-Test6] SimdRadixHeap - testDijkstraOnRandomGraph\n";
    return true;
}

// runs Test 1 - 3 for one heap, used for all heaps:
// ScalarRadixHeap, BinaryHeap, AkibaRadixHeap, SimdRadixHeap and SimdRadixHeapForTesting
template <typename Heap>
bool runAllTests(const std::string& heapName) {
    std::cout << "\n==== " << heapName << " ====\n";
    bool test1Success = testSinglePushAndPop<Heap>(heapName);
    bool test2Success = testAgainstRandomReference<Heap>(heapName);
    bool test3Success = testManyPushAndPopValue<Heap>(heapName);

    bool allPassed = test1Success && test2Success && test3Success;
    std::cout << " ---- Overall the tests pass?: " << (allPassed ? "yes" : "no") << "\n";
    return allPassed;
}


// runs all tests for every heap, exit code 1 if something fails
int main() {
    std::cout << "\n===---*** Testing every heap which got built ***---===\n";
    bool scalarRadixHeapPassed = runAllTests<StructuredHeap<ScalarRadixHeap>>("ScalarRadixHeap");
    bool binaryHeapPassed = runAllTests<StructuredHeap<BinaryHeap>>("BinaryHeap");
    bool akibaRadixHeapPassed = runAllTests<StructuredHeap<AkibaRadixHeap>>("AkibaRadixHeap");
    bool simdRadixHeapPassed = runAllTests<StructuredHeap<SimdRadixHeap>>("SimdRadixHeap");
    bool simdRadixHeapForTestingPassed = runAllTests<StructuredHeap<SimdRadixHeapForTesting>>("SimdRadixHeapForTesting");

    std::cout << "\n==== Test 4: bulkPush ====\n";
    bool bulkPushTestPassed = testBulkPushAgainstReference<StructuredHeap<SimdRadixHeap>>("SimdRadixHeap");
    bool bulkPushForTestingPassed = testBulkPushAgainstReference<StructuredHeap<SimdRadixHeapForTesting>>("SimdRadixHeapForTesting");

    std::cout << "\n==== Test 5: Dijkstra ====\n";
    bool dijkstraTestPassed = testDijkstra();

    std::cout << "\n==== Test 6: Dijkstra on a random graph ====\n";
    bool dijkstraRandomGraphPassed = testDijkstraOnRandomGraph();

    bool allHeapsPassed = scalarRadixHeapPassed && binaryHeapPassed && akibaRadixHeapPassed && simdRadixHeapPassed && simdRadixHeapForTestingPassed
                          && bulkPushTestPassed && bulkPushForTestingPassed && dijkstraTestPassed && dijkstraRandomGraphPassed;

    std::cout << "\n ----------------------------------------------------------------------------------------------- \n";
    std::cout << "Overall: Did all heaps pass?: " << (allHeapsPassed ? "yes" : "no") << "\n";
    return allHeapsPassed ? 0 : 1;
}
