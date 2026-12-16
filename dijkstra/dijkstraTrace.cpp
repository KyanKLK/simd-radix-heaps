#pragma once
#include <vector>
#include <cassert>

#include "../priorityQueues/StructuredHeap.cpp"
#include "../priorityQueues/BinaryHeap.cpp"
#include "runDijkstra.cpp"

// Trace: only the heap operations of one Dijkstra run, so the heap can be timed without the graph
struct HeapTrace {
    std::vector<unsigned int> keys;            // all pushed keys
    std::vector<unsigned int> pushesAfterPop;  // number of pushes after every pop
};

// runs Dijkstra once with the BinaryHeap and writes down its pushes and pops
HeapTrace recordDijkstraTrace(const Graph& graph) {
    assert(!graph.empty());

    HeapTrace trace;
    std::vector<unsigned int> distance(graph.size(), INF);
    StructuredHeap<BinaryHeap> heap;

    distance[0] = 0;
    heap.push(0, 0);
    trace.keys.push_back(0);

    while (heap.size() != 0) {
        const auto [currentDistance, nodeId] = heap.pop();

        // skip old entries, a shorter way to this node was found in the meantime
        if (currentDistance > distance[nodeId]) {
            trace.pushesAfterPop.push_back(0);
            continue;
        }

        unsigned int pushes = 0;
        for (const Edge& edge : graph[nodeId]) {
            const unsigned int totalDistance = currentDistance + edge.weight;

            if (totalDistance < distance[edge.to]) {
                distance[edge.to] = totalDistance;
                heap.push(totalDistance, edge.to);
                trace.keys.push_back(totalDistance);
                ++pushes;
            }
        }
        trace.pushesAfterPop.push_back(pushes);
    }
    return trace;
}

// repeats the trace on a heap with single pushes
// the checksum is only there so the compiler can't remove the pops
template <typename Heap>
unsigned long long replayTrace(Heap& heap, const HeapTrace& trace) {
    assert(!trace.keys.empty());

    unsigned long long checkSum = 0;
    size_t next = 0;

    heap.push(trace.keys[next++], 0);
    for (unsigned int pushes : trace.pushesAfterPop) {
        checkSum += heap.pop().first;
        for (unsigned int i = 0; i < pushes; ++i, ++next) {
            heap.push(trace.keys[next], 0);
        }
    }
    return checkSum;
}

// repeats the trace on a heap with bulkPush
// bulkPush overwrites its input, so keys and values have to be a fresh copy of the trace
template <typename Heap>
unsigned long long replayTraceBulk(Heap& heap, const HeapTrace& trace,
                                   std::vector<unsigned int>& keys, std::vector<unsigned int>& values) {
    assert(!trace.keys.empty());
    assert(keys.size() == trace.keys.size() && values.size() == trace.keys.size());

    unsigned long long checkSum = 0;
    size_t next = 0;

    heap.push(keys[next++], 0);
    for (unsigned int pushes : trace.pushesAfterPop) {
        checkSum += heap.pop().first;
        heap.bulkPush(keys.data() + next, values.data() + next, pushes);
        next += pushes;
    }
    return checkSum;
}
