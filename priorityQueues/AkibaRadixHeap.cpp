#pragma once
#include <utility>
#include "external/radix_heap.h"

// Wrapper around Takuya Akiba's radix heap (github.com/iwiwi/radix-heap) with the same interface as the other heaps
class AkibaRadixHeap {
    private:
        using Element = std::pair<unsigned int, unsigned int>;
        radix_heap::pair_radix_heap<unsigned int, unsigned int> heap;

    public:
        unsigned int size() const {
            return heap.size();
        }

        void push(unsigned int key, unsigned int value) {
            heap.push(key, value);
        }

        // Akiba's pop() returns nothing, so read the minimum first
        Element pop() {
            Element top_elem(heap.top_key(), heap.top_value());
            heap.pop();
            return top_elem;
        }
};
