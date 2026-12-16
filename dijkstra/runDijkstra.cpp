#pragma once
#include <vector>
#include <limits>
#include <cassert>

#include "generateGraph.cpp"

constexpr unsigned int INF = std::numeric_limits<unsigned int>::max();

// what Dijkstra finds out for one node
struct NodeResult {
    unsigned int distance = INF;   // shortest distance from the start node (INF = not reachable)
    int previousNode = -1;         // node before this one on the shortest path
    bool operator==(const NodeResult&) const = default;
};


// ---- Dijkstra (start node 0) with single pushes
template <typename Heap>
std::vector<NodeResult> dijkstraSinglePush(const Graph& graph) {
    assert(!graph.empty());

    std::vector<NodeResult> results(graph.size());

    Heap heap;

    constexpr unsigned int startingNode = 0;
    results[startingNode].distance = 0;
    // the heap holds (distance, node)
    heap.push(results[startingNode].distance, startingNode);

    while (heap.size() != 0) {
        const auto [currentDistance, nodeId] = heap.pop();

        // skip old entries, a shorter way to this node was found in the meantime
        if (currentDistance > results[nodeId].distance) {
            continue;
        }

        for (const Edge& edge : graph[nodeId]) {
            const unsigned int totalDistance = currentDistance + edge.weight;

            if (totalDistance < results[edge.to].distance) {
                results[edge.to] = {totalDistance, static_cast<int>(nodeId)};
                heap.push(totalDistance, edge.to);
            }
        }
    }
    return results;
}

// ---- Dijkstra (start node 0) with bulkPush: the new distances of one node are collected and pushed together
template <typename Heap>
std::vector<NodeResult> dijkstraBulkPush(const Graph& graph) {
    assert(!graph.empty());

    std::vector<NodeResult> results(graph.size());

    Heap heap;

    std::vector<unsigned int> keysToPush;
    std::vector<unsigned int> valuesToPush;

    constexpr unsigned int startingNode = 0;
    results[startingNode].distance = 0;
    // the heap holds (distance, node)
    heap.push(results[startingNode].distance, startingNode);

    while (heap.size() != 0) {
        const auto [currentDistance, nodeId] = heap.pop();

        // skip old entries, a shorter way to this node was found in the meantime
        if (currentDistance > results[nodeId].distance) {
            continue;
        }

        keysToPush.clear();
        valuesToPush.clear();

        for (const Edge& edge : graph[nodeId]) {
            const unsigned int totalDistance = currentDistance + edge.weight;

            if (totalDistance < results[edge.to].distance) {
                results[edge.to] = {totalDistance, static_cast<int>(nodeId)};
                keysToPush.push_back(totalDistance);
                valuesToPush.push_back(edge.to);
            }
        }
        heap.bulkPush(keysToPush.data(), valuesToPush.data(), static_cast<unsigned int>(keysToPush.size()));
    }
    return results;
}
