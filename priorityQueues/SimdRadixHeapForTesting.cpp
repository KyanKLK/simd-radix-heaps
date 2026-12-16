#pragma once
#include <utility>
#include <array>
#include <vector>
#include <bit>
#include <stdexcept>
#include <algorithm>
#include <iostream>
#include <limits>
#include <immintrin.h>
#include <cassert>
#include <cstdint>
#include <memory>
#include <new>


// for NoInitAllocator
#include "SimdRadixHeap.cpp"

// Copy of SimdRadixHeap for the parameter tests (parameterTests/).
// The code is the same as in SimdRadixHeap.cpp, in the same order, with two differences:
//  - PARTITION_THRESHOLD and BULKPUSH_THRESHOLD (PT and BT in SimdRadixHeap) are public
//    and can be changed at runtime, so the tests can try different values
//  - bulkPushNoPartition: the older bulkPush, kept for comparison
// If SimdRadixHeap changes, this file has to be changed the same way.

class SimdRadixHeapForTesting {
    public:
        // PARTITION_THRESHOLD: below this, partitionIntoBuckets works without SIMD
        // BULKPUSH_THRESHOLD: below this, bulkPush inserts the elements one by one
        static inline unsigned int PARTITION_THRESHOLD = 24;
        static inline unsigned int BULKPUSH_THRESHOLD = 32;

    private:
        using Element = std::pair<unsigned int, unsigned int>;

        // one bucket per bit of a 32-bit key, plus bucket 0 for keys equal to lastRemovedKey
        static constexpr int NUM_OF_BUCKETS = 33;

        // keys and values per bucket; NoInitAllocator, so resize() does not zero the new space
        using KeyVec = std::vector<unsigned int, NoInitAllocator<unsigned int>>;
        using ValVec = std::vector<unsigned int, NoInitAllocator<unsigned int>>;
        std::array<KeyVec, NUM_OF_BUCKETS> keys;
        std::array<ValVec, NUM_OF_BUCKETS> values;

        std::array<unsigned int, NUM_OF_BUCKETS> bucketMin;
        // bit b is set if bucket b is not empty
        uint64_t occupied = 0;

        unsigned int lastRemovedKey = 0;
        unsigned int totalSize = 0;

        // packTable8[mask] lists the lanes whose bit is set in mask (used to pack a vector)
        static constexpr std::array<std::array<int, 8>, 256> packTable8 = []{
            std::array<std::array<int, 8>, 256> table{};
            for (int mask = 0; mask < 256; mask++) {
                int pos = 0;
                for (int lane = 0; lane < 8; lane++) {
                    if (mask & (1 << lane)) table[mask][pos++] = lane;
                }
            }
            return table;
        } ();

    public:
        SimdRadixHeapForTesting() {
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
                // and the elements of that bucket get split into the lower buckets
                lastRemovedKey = bucketMin[bucketID];

                partitionIntoBuckets(keys[bucketID].data(), values[bucketID].data(),
                                     static_cast<unsigned int>(keys[bucketID].size()), bucketID - 1);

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

    private:
        // Moves the elements k/v (all belong to highestBucket or below) into their buckets.
        // One SIMD pass splits off the elements of highestBucket, the rest continues one bucket lower.
        // Used by pop() and bulkPush().
        void partitionIntoBuckets(unsigned int* k, unsigned int* v, unsigned int remaining, int highestBucket) {
            // only a few elements left (or bucket 0): insert them one by one
            if (highestBucket < 1 || remaining < PARTITION_THRESHOLD) {
                for (unsigned int i = 0; i < remaining; ++i) {
                    const unsigned int bucket = (NUM_OF_BUCKETS - 1) - std::countl_zero(k[i] ^ lastRemovedKey);
                    keys[bucket].push_back(k[i]);
                    values[bucket].push_back(v[i]);
                    bucketMin[bucket] = std::min(bucketMin[bucket], k[i]);
                    occupied |= 1ull << bucket;
                }
                return;
            }

            // if lastRemovedKey has bit (highestBucket - 1) set, no key can land in this bucket, so skip it
            if ((lastRemovedKey >> (highestBucket - 1)) & 1u) {
                partitionIntoBuckets(k, v, remaining, highestBucket - 1);
                return;
            }

            // make room in the target bucket (+8 because every store writes a full vector of 8)
            KeyVec& targetKeys = keys[highestBucket];
            ValVec& targetVals = values[highestBucket];

            const size_t oldSize = targetKeys.size();
            targetKeys.resize(oldSize + remaining + 8);
            targetVals.resize(oldSize + remaining + 8);

            // new elements get appended after the old end
            unsigned int* outKeys = targetKeys.data() + oldSize;
            unsigned int* outVals = targetVals.data() + oldSize;


            // smallest key of highestBucket: every key >= threshold goes there
            const unsigned int threshold = ((lastRemovedKey >> (highestBucket - 1)) + 1) << (highestBucket - 1);

            unsigned int moved = 0;
            unsigned int keep  = 0;
            unsigned int alreadyProcessed = 0;

            // threshold is always >= 1, so threshold - 1 does not underflow
            const __m256i thresholdMinusOneVec = _mm256_set1_epi32(static_cast<int>(threshold - 1));
            const __m256i maxVec = _mm256_set1_epi32(-1);
            __m256i minVec = maxVec;

            for (; alreadyProcessed + 8 <= remaining; alreadyProcessed += 8) {
                // load 8 keys and their values
                __m256i keyVec = _mm256_loadu_si256((const __m256i*) &k[alreadyProcessed]);
                __m256i valVec = _mm256_loadu_si256((const __m256i*) &v[alreadyProcessed]);

                // isBig: all bits of a lane are set if key >= threshold
                __m256i isBig;
                if (highestBucket == 32) {
                    // bucket 32: threshold is 2^31, so key >= threshold is the sign bit (full lane mask for blendv)
                    isBig = _mm256_srai_epi32(keyVec, 31);
                } else {
                    // keys and threshold have the same bit 31 as lastRemovedKey, so a signed compare is enough
                    isBig = _mm256_cmpgt_epi32(keyVec, thresholdMinusOneVec);
                }

                // minimum of the keys that move into highestBucket (the other lanes count as max)
                minVec = _mm256_min_epu32(minVec, _mm256_blendv_epi8(maxVec, keyVec, isBig));

                // one bit per lane (the float cast is only needed for movemask_ps)
                int mask = _mm256_movemask_ps(_mm256_castsi256_ps(isBig));

                // permutations that pack the moved and the kept lanes to the front
                __m256i idxBucket = _mm256_loadu_si256((const __m256i*) packTable8[mask].data());
                __m256i idxKeep   = _mm256_loadu_si256((const __m256i*) packTable8[mask ^ 255].data());

                // append the moved elements to the bucket
                _mm256_storeu_si256((__m256i*) &outKeys[moved], _mm256_permutevar8x32_epi32(keyVec, idxBucket));
                _mm256_storeu_si256((__m256i*) &outVals[moved], _mm256_permutevar8x32_epi32(valVec, idxBucket));

                // write the kept elements back to the front of k/v, they get processed again one bucket lower
                _mm256_storeu_si256((__m256i*) &k[keep],             _mm256_permutevar8x32_epi32(keyVec, idxKeep));
                _mm256_storeu_si256((__m256i*) &v[keep],             _mm256_permutevar8x32_epi32(valVec, idxKeep));

                // only the packed lanes count, the rest gets overwritten by the next store
                const int count = __builtin_popcount(mask);
                moved += count;
                keep  += 8 - count;
            }

            // horizontal minimum of the 8 lanes
            unsigned int lanes[8];
            _mm256_storeu_si256((__m256i*) lanes, minVec);
            unsigned int movedMin = *std::min_element(lanes, lanes + 8);

            // the last < 8 elements without SIMD
            for (; alreadyProcessed < remaining; ++alreadyProcessed) {
                if (k[alreadyProcessed] >= threshold) {
                    outKeys[moved] = k[alreadyProcessed];
                    outVals[moved] = v[alreadyProcessed];
                    ++moved;
                    movedMin = std::min(movedMin, k[alreadyProcessed]);
                } else {
                    k[keep] = k[alreadyProcessed];
                    v[keep] = v[alreadyProcessed];
                    ++keep;
                }
            }

            // cut off the unused space at the end
            targetKeys.resize(oldSize + moved);
            targetVals.resize(oldSize + moved);
            bucketMin[highestBucket] = std::min(bucketMin[highestBucket], movedMin);
            if (moved) occupied |= 1ull << highestBucket;

            partitionIntoBuckets(k, v, keep, highestBucket - 1);
        }

    public:
        // Inserts nElements key/value pairs at once. Takes pointers, so a part of a larger array works too.
        // Note: inKeys and inVals are used as scratch space and get overwritten.
        void bulkPush(unsigned int* inKeys, unsigned int* inVals, unsigned int nElements) {
            if (nElements == 0) return;
            assert(*std::min_element(inKeys, inKeys + nElements) >= lastRemovedKey);

            // small batches: SIMD does not pay off, insert them one by one
            if (nElements < BULKPUSH_THRESHOLD) {
                for (unsigned int i = 0; i < nElements; ++i) {
                    const unsigned int bucket = (NUM_OF_BUCKETS - 1) - std::countl_zero(inKeys[i] ^ lastRemovedKey);
                    keys[bucket].push_back(inKeys[i]);
                    values[bucket].push_back(inVals[i]);
                    bucketMin[bucket] = std::min(bucketMin[bucket], inKeys[i]);
                    occupied |= 1ull << bucket;
                }
                totalSize += nElements;
                return;
            }

            // the largest key decides the highest bucket that can get elements
            unsigned int maxKey = inKeys[0];
            for (unsigned int i = 1; i < nElements; ++i) {
                maxKey = std::max(maxKey, inKeys[i]);
            }
            // distribute, starting at the bucket of the largest key
            const int highestBucket = (NUM_OF_BUCKETS - 1) - std::countl_zero(maxKey ^ lastRemovedKey);
            partitionIntoBuckets(inKeys, inVals, nElements, highestBucket);

            totalSize += nElements;
        }

        // Older bulkPush: SIMD only computes the bucket index, the elements are still appended one by one.
        // Appending is the expensive part, so this version is not faster than single pushes.
        // Unlike bulkPush it does not modify the input.
        void bulkPushNoPartition(const unsigned int* inKeys, const unsigned int* inVals, unsigned int nElements) {
            if (nElements == 0) return;

            // keys must not be smaller than lastRemovedKey
            assert(*std::min_element(inKeys, inKeys + nElements) >= lastRemovedKey);

            const __m256i lastVec = _mm256_set1_epi32(static_cast<int>(lastRemovedKey));
            const __m256i zeroVec = _mm256_setzero_si256();
            const __m256i oneVec  = _mm256_set1_epi32(1);

            unsigned int ids[8];

            unsigned int counter = 0;
            for (; counter + 8 <= nElements; counter += 8) {
                __m256i keyVec = _mm256_loadu_si256((const __m256i*) &inKeys[counter]);
                __m256i xOrKey = _mm256_xor_si256(keyVec, lastVec);

                // position of the highest set bit of key ^ lastRemovedKey (binary search with shifts 16, 8, 4, 2, 1)
                __m256i highestBit = zeroVec;
                for (int numberToShift : {16, 8, 4, 2, 1}) {
                    __m256i shiftedKeys = _mm256_srli_epi32(xOrKey, numberToShift);
                    __m256i isZero = _mm256_cmpeq_epi32(shiftedKeys, zeroVec);
                    highestBit = _mm256_add_epi32(highestBit, _mm256_andnot_si256(isZero, _mm256_set1_epi32(numberToShift)));
                    xOrKey = _mm256_blendv_epi8(shiftedKeys, xOrKey, isZero);
                }

                // bucket = highest bit position + 1, or 0 if key == lastRemovedKey
                __m256i isXorKeyZero = _mm256_cmpeq_epi32(xOrKey, zeroVec);
                __m256i bucketVec = _mm256_add_epi32(highestBit, _mm256_andnot_si256(isXorKeyZero, oneVec));

                // store the bucket indices to use them one by one
                _mm256_storeu_si256((__m256i*) ids, bucketVec);

                // put the 8 elements into their buckets
                for (unsigned int j = 0; j < 8; ++j) {
                    keys[ids[j]].push_back(inKeys[counter + j]);
                    values[ids[j]].push_back(inVals[counter + j]);
                    bucketMin[ids[j]] = std::min(bucketMin[ids[j]], inKeys[counter + j]);
                    occupied |= 1ull << ids[j];
                }
            }
            totalSize += counter;

            // the last < 8 elements with push()
            for (; counter < nElements; ++counter) {
                push(inKeys[counter], inVals[counter]);
            }
        }
};
