#pragma once
// Words of 64 bits as bytes: 64 of them at a time, one byte of each side by side.

#include <immintrin.h>

#include <cstdint>

// What a byte of the words makes of a byte of others: with AVX-512 the processor reads
// this table for all 64 at once. The last 64 places are only written (see fill_map() in
// layers.hpp).
struct alignas(64) Map { unsigned char to[320]; };
constexpr int kPlanes = 8;
#if defined(__AVX512VBMI__)
using Plane = __m512i;
inline Plane nothing() { return _mm512_setzero_si512(); }
inline Plane both(Plane a, Plane b) { return _mm512_add_epi8(a, b); }
inline Plane look_up(const Map& m, Plane at) {
    const __m512i low = _mm512_permutex2var_epi8(_mm512_load_si512(m.to), at, _mm512_load_si512(m.to + 64));
    const __m512i high = _mm512_permutex2var_epi8(_mm512_load_si512(m.to + 128), at, _mm512_load_si512(m.to + 192));
    return _mm512_mask_blend_epi8(_mm512_movepi8_mask(at), low, high);
}
inline void transpose(__m512i* r) {
    __m512i a[8], b[8];
    for (int i = 0; i < 8; i += 2) {
        a[i] = _mm512_unpacklo_epi64(r[i], r[i + 1]);
        a[i + 1] = _mm512_unpackhi_epi64(r[i], r[i + 1]);
    }
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 8; k += 4) {
            b[k + i] = _mm512_shuffle_i64x2(a[k + i], a[k + i + 2], 0x88);
            b[k + i + 2] = _mm512_shuffle_i64x2(a[k + i], a[k + i + 2], 0xDD);
        }
        r[i] = _mm512_shuffle_i64x2(b[i], b[i + 4], 0x88);
        r[i + 4] = _mm512_shuffle_i64x2(b[i], b[i + 4], 0xDD);
        r[i + 2] = _mm512_shuffle_i64x2(b[i + 2], b[i + 6], 0x88);
        r[i + 6] = _mm512_shuffle_i64x2(b[i + 2], b[i + 6], 0xDD);
    }
}
inline __m512i by_bytes() {
    alignas(64) unsigned char at[64];
    for (int i = 0; i < 64; ++i) at[i] = static_cast<unsigned char>(i % 8 * 8 + i / 8);
    return _mm512_load_si512(at);
}
inline void to_planes(const std::uint64_t* keys, Plane* planes) {
    const __m512i at = by_bytes();
    __m512i r[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm512_permutexvar_epi8(at, _mm512_loadu_si512(keys + 8 * i));
    transpose(r);
    for (int i = 0; i < 8; ++i) planes[i] = r[i];
}
inline void from_planes(const Plane* planes, std::uint64_t* keys) {
    const __m512i at = by_bytes();
    __m512i r[8];
    for (int i = 0; i < 8; ++i) r[i] = planes[i];
    transpose(r);
    for (int i = 0; i < 8; ++i) _mm512_storeu_si512(keys + 8 * i, _mm512_permutexvar_epi8(at, r[i]));
}
// A hash of keys that have some bits of each byte alone, the lowest: those packed as
// by _pext_u64(), moved up by `free` and multiplied. Every second byte moves down to the
// one below it, then every second pair of them, then the upper half.
class Packer {
public:
    Packer() = default;
    Packer(std::uint64_t bits, int free, std::uint64_t by) : up_(_mm_cvtsi32_si128(free)), times_(_mm512_set1_epi64(static_cast<long long>(by))) {
        alignas(64) std::uint16_t two[32];
        alignas(64) std::uint32_t four[16];
        for (int i = 0; i < 32; ++i) two[i] = static_cast<std::uint16_t>(8 - _mm_popcnt_u64(bits >> (16 * (i % 4)) & 0xFF));
        for (int i = 0; i < 16; ++i) four[i] = static_cast<std::uint32_t>(16 - _mm_popcnt_u64(bits >> (32 * (i % 2)) & 0xFFFF));
        down_[0] = _mm512_load_si512(two);
        down_[1] = _mm512_load_si512(four);
        down_[2] = _mm512_set1_epi64(32 - _mm_popcnt_u64(bits & 0xFFFFFFFF));
    }
    // Of the keys that `which` has a bit for, one behind the other, with `cells` added, and
    // their ways. Both take room for 72. Added to the hashes once they are in memory, the
    // cells took back what this gains: medium/38332 0.98 of the cycles instead of 0.95.
    unsigned operator()(std::uint64_t which, const std::uint64_t* keys, const std::uint64_t* ways, std::uint64_t cells, std::uint64_t* hashes, std::uint64_t* its_ways) const {
        unsigned n = 0;
        for (int i = 0; which != 0; i += 8, which >>= 8) {
            const __mmask8 m = static_cast<__mmask8>(which);
            const __m512i bytes = _mm512_set1_epi16(0xFF), pairs = _mm512_set1_epi32(0xFFFF), halves = _mm512_set1_epi64(0xFFFFFFFF);
            __m512i k = _mm512_loadu_si512(keys + i);
            k = either(k, _mm512_srlv_epi16(_mm512_andnot_si512(bytes, k), down_[0]), bytes);
            k = either(k, _mm512_srlv_epi32(_mm512_andnot_si512(pairs, k), down_[1]), pairs);
            k = either(k, _mm512_srlv_epi64(_mm512_andnot_si512(halves, k), down_[2]), halves);
            k = _mm512_or_si512(_mm512_mullo_epi64(_mm512_sll_epi64(k, up_), times_), _mm512_set1_epi64(static_cast<long long>(cells)));
            _mm512_storeu_si512(hashes + n, _mm512_maskz_compress_epi64(m, k));
            _mm512_storeu_si512(its_ways + n, _mm512_maskz_compress_epi64(m, _mm512_loadu_si512(ways + i)));
            n += static_cast<unsigned>(_mm_popcnt_u32(m));
        }
        return n;
    }
private:
    static __m512i either(__m512i k, __m512i other, __m512i bits) { return _mm512_ternarylogic_epi64(k, other, bits, 0xEC); }  // k & bits | other
    __m128i up_;
    __m512i times_, down_[3];
};
#else
class Packer {
public:
    Packer() = default;
    Packer(std::uint64_t bits, int free, std::uint64_t by) : bits_(bits), by_(by), up_(free) {}
    unsigned operator()(std::uint64_t which, const std::uint64_t* keys, const std::uint64_t* ways, std::uint64_t cells, std::uint64_t* hashes, std::uint64_t* its_ways) const {
        unsigned n = 0;
        for (; which != 0; which &= which - 1) {
            const int i = __builtin_ctzll(which);
            hashes[n] = (_pext_u64(keys[i], bits_) << up_) * by_ | cells;
            its_ways[n++] = ways[i];
        }
        return n;
    }
private:
    std::uint64_t bits_ = 0, by_ = 0;
    int up_ = 0;
};
struct alignas(64) Plane { unsigned char of[64]; };
inline Plane nothing() { return Plane{}; }
inline Plane both(const Plane& a, const Plane& b) {
    Plane sum;
    for (int i = 0; i < 64; ++i) sum.of[i] = static_cast<unsigned char>(a.of[i] + b.of[i]);
    return sum;
}
inline Plane look_up(const Map& m, const Plane& at) {
    Plane to;
    for (int i = 0; i < 64; ++i) to.of[i] = m.to[at.of[i]];
    return to;
}
inline void to_planes(const std::uint64_t* keys, Plane* planes) {
    for (int i = 0; i < 64; ++i)
        for (int b = 0; b < 8; ++b) planes[b].of[i] = static_cast<unsigned char>(keys[i] >> (8 * b));
}
inline void from_planes(const Plane* planes, std::uint64_t* keys) {
    for (int i = 0; i < 64; ++i) {
        keys[i] = 0;
        for (int b = 0; b < 8; ++b) keys[i] |= static_cast<std::uint64_t>(planes[b].of[i]) << (8 * b);
    }
}
#endif
