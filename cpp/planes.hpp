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
#else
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
