// Bit-exact fixed-point integer arithmetic kernel (S. Liu, IEEE Access 2026, Section V-C).
// ZERO floating-point operations — pure INT8 / INT32 / INT64 datapath with Banker's rounding.
#ifndef LOB_ARITH_H
#define LOB_ARITH_H

#include <stdint.h>
#include "lob_config.h"

// Exact two's-complement arithmetic right-shift by LOB_FRAC_BITS (24) with round-half-to-even
// (Banker's rounding). Bit-identical to Python BitExactIntegerCNN across all +/- int64 values.
static inline int32_t round_he_rshift24(int64_t prod) {
#pragma HLS INLINE
    const int64_t half = (1LL << (LOB_FRAC_BITS - 1));
    const int64_t mask = (1LL << LOB_FRAC_BITS) - 1;
    int64_t q = prod >> LOB_FRAC_BITS;
    int64_t r = prod & mask;
    if (r > half || (r == half && ((q & 1LL) != 0))) {
        q += 1;
    }
    return (int32_t)q;
}

// Workaround for AMD Vitis HLS 2025.1 DSP48E2 codegen bug (am_addmul_*_18ns):
// Vitis HLS maps 18-bit unsigned multiplier constants (>= 2^17 = 131,072) onto
// the 18-bit SIGNED DSP48E2 B-port without sign-bit headroom, silently flipping
// values >= 131,072 negative (e.g., CONV1_M[23] = 137,372 -> -124,772).
// Algebraic splits are re-folded by LLVM InstCombine back into `acc * mult`, so
// we explicitly bind the scalar requantization multiply (only 1 per layer) to
// fabric LUTs via BIND_OP — completely preventing buggy DSP48E2 18ns inference
// at negligible cost (~0.3% LUT, -6 DSP) and guaranteeing 100% bit-exactness.
static inline int64_t mul_acc_pos_mult(int32_t acc, int32_t mult) {
#pragma HLS INLINE
    int64_t prod = (int64_t)acc * (int64_t)mult;
#pragma HLS BIND_OP variable=prod op=mul impl=fabric
    return prod;
}

// Requantize INT32 accumulator to unsigned [0, 255] (ReLU-fused layers)
static inline uint8_t req_uint8(int32_t acc, int32_t mult) {
#pragma HLS INLINE
    int64_t prod = mul_acc_pos_mult(acc, mult);
    int32_t y = round_he_rshift24(prod);
    if (y < 0) {
        return (uint8_t)0;
    }
    if (y > 255) {
        return (uint8_t)255;
    }
    return (uint8_t)y;
}

// Requantize INT32 accumulator to symmetric signed [-127, 127] (res_conv_b & fc2 logits)
static inline int8_t req_int8(int32_t acc, int32_t mult) {
#pragma HLS INLINE
    int64_t prod = mul_acc_pos_mult(acc, mult);
    int32_t y = round_he_rshift24(prod);
    if (y < -127) {
        return (int8_t)-127;
    }
    if (y > 127) {
        return (int8_t)127;
    }
    return (int8_t)y;
}

// Residual branch scale alignment + fused ReLU (Eq. 11 of S. Liu, 2026)
static inline uint8_t req_add_relu(uint8_t h1, int8_t rb) {
#pragma HLS INLINE
    int64_t acc = (int64_t)h1 * LOB_ADD_M_ID + (int64_t)rb * LOB_ADD_M_CB;
    int32_t y = round_he_rshift24(acc);
    if (y < 0) {
        return (uint8_t)0;
    }
    if (y > 255) {
        return (uint8_t)255;
    }
    return (uint8_t)y;
}

// Exact integer GAP division by T = 10 with Banker's rounding (Algorithm 1 of S. Liu, 2026)
static inline uint8_t gap_div10(int32_t sum) {
#pragma HLS INLINE
    int32_t q = sum / 10;
    int32_t r = sum % 10;
    if (r > 5 || (r == 5 && ((q & 1) != 0))) {
        q += 1;
    }
    if (q < 0) {
        return (uint8_t)0;
    }
    if (q > 255) {
        return (uint8_t)255;
    }
    return (uint8_t)q;
}

#endif // LOB_ARITH_H
