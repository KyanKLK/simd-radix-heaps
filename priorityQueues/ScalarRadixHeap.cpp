#pragma once
#include <utility>
#include <array>
#include <vector>
#include <bit>
#include <stdexcept>
#include <algorithm>
#include <iostream>
#include <limits>
#include <cassert>
#include <cstdint>

// Plain radix heap without SIMD, the baseline for the SIMD versions.
class ScalarRadixHeap {
    private:
        using Element = std::pair<unsigned int, unsigned int>;

        // one bucket per bit of a 32-bit key, plus bucket 0 for keys equal to lastRemovedKey
        static constexpr int NUM_OF_BUCKETS = 33;

        // keys and values are stored in separate vectors per bucket
        std::array<std::vector<unsigned int>, NUM_OF_BUCKETS> keys;
        std::array<std::vector<unsigned int>, NUM_OF_BUCKETS> values;

        std::array<unsigned int, NUM_OF_BUCKETS> bucketMin;
        // bit b is set if bucket b is not empty
        uint64_t occupied = 0;   

        unsigned int lastRemovedKey = 0;
        unsigned int totalSize = 0;
    public:
        ScalarRadixHeap() {
            bucketMin.fill(std::numeric_limits<unsigned int>::max());
        }

        unsigned int size() const {
            return totalSize;
        }

        void push(unsigned int key, unsigned int value) {
            assert(key >= lastRemovedKey);
            // bucket = position of the highest bit in which key and lastRemovedKey differ
            unsigned int bucketToPush = (NUM_OF_BUCKETS-1) - std::countl_zero(key ^ lastRemovedKey);

            keys[bucketToPush].push_back(key);
            values[bucketToPush].push_back(value);
            bucketMin[bucketToPush] = std::min(bucketMin[bucketToPush], key);
            occupied |= 1ull << bucketToPush;

            ++totalSize;
        }

        // removes and returns an element with the smallest key (the heap must not be empty)
        Element pop() {
            // first non-empty bucket
            unsigned int bucketID = std::countr_zero(occupied);
            if (bucketID != 0) {
                // bucket 0 is empty: the minimum of the first non-empty bucket becomes lastRemovedKey
                // and the elements of that bucket get pushed again into the lower buckets
                lastRemovedKey = bucketMin[bucketID];
                for (unsigned int i = 0; i < keys[bucketID].size(); ++i) {
                    push(keys[bucketID][i], values[bucketID][i]);
                }

                // push() counted these elements a second time
                totalSize -= keys[bucketID].size();
                
                keys[bucketID].clear();
                values[bucketID].clear();
                bucketMin[bucketID] = std::numeric_limits<unsigned int>::max();
                occupied &= ~(1ull << bucketID); 
            }

            // all elements in bucket 0 have the minimum key, so any of them can be returned
            Element topElement = {keys[0].back(), values[0].back()};
            keys[0].pop_back();
            values[0].pop_back();
            if (keys[0].empty()) {
                occupied &= ~1ull;
                bucketMin[0] = std::numeric_limits<unsigned int>::max();
            }
            
            --totalSize;
            return topElement;
        }
};
