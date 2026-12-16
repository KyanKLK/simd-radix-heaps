#pragma once
#include <algorithm>
#include <random>
#include <vector>

// one directed edge
struct Edge { unsigned int to; unsigned int weight; };
// graph[node] = all edges that start at this node
using Graph = std::vector<std::vector<Edge>>;

// Random graph: every node gets numOfEdgesPerNode edges to random other nodes, with weights from 1 to maxWeight.
// The same target can be drawn more than once, so two nodes can be connected by several edges.
// The seed is fixed, so the same input always gives the same graph.
// numOfNodes * maxWeight has to stay below 2^32, otherwise a distance can overflow.
Graph generateRandomGraph(unsigned int numOfNodes, unsigned int numOfEdgesPerNode, unsigned int maxWeight = 100) {
    Graph graph(numOfNodes);

    std::mt19937 rng(12345);

    std::uniform_int_distribution<unsigned int> weight(1, maxWeight);
    std::uniform_int_distribution<unsigned int> target(0, numOfNodes - 1);
    const unsigned int edges = std::min(numOfEdgesPerNode, numOfNodes - 1);

    for (unsigned int selectedNode = 0; selectedNode < numOfNodes; selectedNode++) {
        graph[selectedNode].reserve(edges);

        while (graph[selectedNode].size() < edges) {
            const unsigned int to = target(rng);
            if (to == selectedNode) continue;
            graph[selectedNode].push_back({to, weight(rng)});
        }
    }
    return graph;
}
