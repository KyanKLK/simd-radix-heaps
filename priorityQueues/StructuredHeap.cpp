#pragma once
#include <utility>
#include <stdexcept>
#include <vector>

// Common interface for all heaps in the tests and benchmarks: size(), push(), pop() and bulkPush().
// pop() checks for an empty heap, so the heaps themselves do not have to.
template <typename TheHeap>
class StructuredHeap {
    private:
        using Element = std::pair<unsigned int, unsigned int>;
        TheHeap theHeap;
    public:
        unsigned int size() const {
            return theHeap.size();
        }

        void push(unsigned int key, unsigned int value) {
            theHeap.push(key, value);
        }

        Element pop() {
            if (size() != 0) {
                return theHeap.pop();
            }
            throw std::out_of_range("heap is empty");
        }

        // only compiles for heaps that have bulkPush (SimdRadixHeap)
        void bulkPush(unsigned int* keys, unsigned int* values, unsigned int n) {
            theHeap.bulkPush(keys, values, n);
        }
};