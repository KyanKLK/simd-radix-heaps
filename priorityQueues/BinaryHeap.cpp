#pragma once
#include <vector>
#include <queue>
#include <utility>
#include <functional>

// Wrapper around std::priority_queue (a binary heap) with the same interface as the other heaps
class BinaryHeap {
    private:
        using Element = std::pair<unsigned int, unsigned int>;
        // std::greater turns the default max-heap into a min-heap
        std::priority_queue<Element, std::vector<Element>, std::greater<Element>> heap;

    public:
        unsigned int size() const {
            return heap.size();
        }

        void push(unsigned int key, unsigned int value) {
            heap.push({key, value});
        }

        Element pop() {
            Element top_elem = heap.top();
            heap.pop();
            return top_elem;
        }
};
