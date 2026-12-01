// Fully on-chip INT8 Residual 1D-CNN Vitis HLS Accelerator for AMD/Xilinx Kria KV260 (XCK26).
//
// Six-stage feed-forward datapath matching S. Liu (IEEE Access 2026, Fig. 6):
//   Stage 0: Transpose (T=10, C_IN=64) -> centered padded (C_IN, T+2) with per-channel zero points
//   Stage 1: conv_layer1   (C_IN -> C1, K=3, ReLU, folded per-channel input scales)
//   Stage 2: res_conv_a    (C1 -> C1, K=3, ReLU)
//   Stage 3: res_conv_b    (C1 -> C1, K=3, signed output) + res_add_relu (scale-aligned Eq. 11)
//   Stage 4: conv_layer3   (C1 -> C2, K=3, ReLU)
//   Stage 5: global_avg_pool (T=10 -> 1, exact Banker's division by 10)
//   Stage 6: fc1_layer (C2 -> FC_H, ReLU) -> fc2_layer (FC_H -> 3 raw INT8 logits)
//
// Deterministic, branch-free cycle count -> zero run-to-run jitter.

#include "lob_inference.h"
#include "lob_arith.h"

// ---------------------------------------------------------------------------
// Stage 0: Input transpose + per-channel zero-point subtraction + zero padding
// ---------------------------------------------------------------------------
static void preprocess_input(
    const uint8_t in_window[LOB_T * LOB_C_IN],
    int16_t x_pad[LOB_C_IN][LOB_T + 2]
) {
#pragma HLS INLINE off
    // Zero-pad temporal borders t=0 and t=T+1 (centered integer value = 0)
    for (int c = 0; c < LOB_C_IN; ++c) {
#ifdef ARCH_LO
#pragma HLS UNROLL
#else
#pragma HLS PIPELINE II=1
#endif
        x_pad[c][0] = 0;
        x_pad[c][LOB_T + 1] = 0;
    }

    for (int t = 0; t < LOB_T; ++t) {
        for (int c = 0; c < LOB_C_IN; ++c) {
#pragma HLS PIPELINE II=1
            uint8_t raw = in_window[t * LOB_C_IN + c];
            x_pad[c][t + 1] = (int16_t)raw - IN_ZP[c];
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Conv1 (C_IN -> C1, K=3, p=1, ReLU, per-channel input scale folded)
// ---------------------------------------------------------------------------
static void conv_layer1(
    const int16_t x_pad[LOB_C_IN][LOB_T + 2],
    uint8_t out_pad[LOB_C1][LOB_T + 2]
) {
#pragma HLS INLINE off
    for (int oc = 0; oc < LOB_C1; ++oc) {
#ifdef ARCH_LO
#pragma HLS UNROLL
#else
#pragma HLS PIPELINE II=1
#endif
        out_pad[oc][0] = 0;
        out_pad[oc][LOB_T + 1] = 0;
    }

    for (int t = 0; t < LOB_T; ++t) {
        for (int oc = 0; oc < LOB_C1; ++oc) {
#ifdef ARCH_LO
#pragma HLS PIPELINE II=1
            int32_t acc = CONV1_B[oc];
            for (int ic = 0; ic < LOB_C_IN; ++ic) {
#pragma HLS UNROLL
                for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                    acc += (int32_t)x_pad[ic][t + k] * (int32_t)CONV1_W[oc][ic][k];
                }
            }
            out_pad[oc][t + 1] = req_uint8(acc, CONV1_M[oc]);
#else
            int32_t acc = CONV1_B[oc];
            for (int ic = 0; ic < LOB_C_IN; ic += FOLD_C_IN) {
#pragma HLS PIPELINE II=1
                int32_t partial = 0;
                for (int f = 0; f < FOLD_C_IN; ++f) {
#pragma HLS UNROLL
                    for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                        partial += (int32_t)x_pad[ic + f][t + k] * (int32_t)CONV1_W[oc][ic + f][k];
                    }
                }
                acc += partial;
            }
            out_pad[oc][t + 1] = req_uint8(acc, CONV1_M[oc]);
#endif
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: res_conv_a (C1 -> C1, K=3, p=1, ReLU)
// ---------------------------------------------------------------------------
static void res_conv_a_layer(
    const uint8_t in_pad[LOB_C1][LOB_T + 2],
    uint8_t out_pad[LOB_C1][LOB_T + 2]
) {
#pragma HLS INLINE off
    for (int oc = 0; oc < LOB_C1; ++oc) {
#ifdef ARCH_LO
#pragma HLS UNROLL
#else
#pragma HLS PIPELINE II=1
#endif
        out_pad[oc][0] = 0;
        out_pad[oc][LOB_T + 1] = 0;
    }

    for (int t = 0; t < LOB_T; ++t) {
        for (int oc = 0; oc < LOB_C1; ++oc) {
#ifdef ARCH_LO
#pragma HLS PIPELINE II=1
            int32_t acc = RES_CONV_A_B[oc];
            for (int ic = 0; ic < LOB_C1; ++ic) {
#pragma HLS UNROLL
                for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                    acc += (int32_t)in_pad[ic][t + k] * (int32_t)RES_CONV_A_W[oc][ic][k];
                }
            }
            out_pad[oc][t + 1] = req_uint8(acc, RES_CONV_A_M[oc]);
#else
            int32_t acc = RES_CONV_A_B[oc];
            for (int ic = 0; ic < LOB_C1; ic += FOLD_C1) {
#pragma HLS PIPELINE II=1
                int32_t partial = 0;
                for (int f = 0; f < FOLD_C1; ++f) {
#pragma HLS UNROLL
                    for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                        partial += (int32_t)in_pad[ic + f][t + k] * (int32_t)RES_CONV_A_W[oc][ic + f][k];
                    }
                }
                acc += partial;
            }
            out_pad[oc][t + 1] = req_uint8(acc, RES_CONV_A_M[oc]);
#endif
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 3: res_conv_b (C1 -> C1, K=3, signed) + Scale-Aligned Residual Add + ReLU
// ---------------------------------------------------------------------------
static void res_conv_b_and_add(
    const uint8_t ra_pad[LOB_C1][LOB_T + 2],
    const uint8_t h1_pad[LOB_C1][LOB_T + 2],
    uint8_t h2_pad[LOB_C1][LOB_T + 2]
) {
#pragma HLS INLINE off
    for (int oc = 0; oc < LOB_C1; ++oc) {
#ifdef ARCH_LO
#pragma HLS UNROLL
#else
#pragma HLS PIPELINE II=1
#endif
        h2_pad[oc][0] = 0;
        h2_pad[oc][LOB_T + 1] = 0;
    }

    for (int t = 0; t < LOB_T; ++t) {
        for (int oc = 0; oc < LOB_C1; ++oc) {
#ifdef ARCH_LO
#pragma HLS PIPELINE II=1
            int32_t acc = RES_CONV_B_B[oc];
            for (int ic = 0; ic < LOB_C1; ++ic) {
#pragma HLS UNROLL
                for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                    acc += (int32_t)ra_pad[ic][t + k] * (int32_t)RES_CONV_B_W[oc][ic][k];
                }
            }
            int8_t rb = req_int8(acc, RES_CONV_B_M[oc]);
            h2_pad[oc][t + 1] = req_add_relu(h1_pad[oc][t + 1], rb);
#else
            int32_t acc = RES_CONV_B_B[oc];
            for (int ic = 0; ic < LOB_C1; ic += FOLD_C1) {
#pragma HLS PIPELINE II=1
                int32_t partial = 0;
                for (int f = 0; f < FOLD_C1; ++f) {
#pragma HLS UNROLL
                    for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                        partial += (int32_t)ra_pad[ic + f][t + k] * (int32_t)RES_CONV_B_W[oc][ic + f][k];
                    }
                }
                acc += partial;
            }
            int8_t rb = req_int8(acc, RES_CONV_B_M[oc]);
            h2_pad[oc][t + 1] = req_add_relu(h1_pad[oc][t + 1], rb);
#endif
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 4 + 5: Conv3 (C1 -> C2, K=3, ReLU) fused with Global Average Pooling (T=10)
//   Fusing GAP into Conv3 eliminates the entire (C2 x 10) intermediate buffer!
// ---------------------------------------------------------------------------
static void conv3_and_gap(
    const uint8_t h2_pad[LOB_C1][LOB_T + 2],
    uint8_t pooled[LOB_C2]
) {
#pragma HLS INLINE off
    int32_t gap_sum[LOB_C2];
#ifdef ARCH_LO
#pragma HLS ARRAY_PARTITION variable=gap_sum complete dim=1
#endif
    for (int oc = 0; oc < LOB_C2; ++oc) {
#ifdef ARCH_LO
#pragma HLS UNROLL
#else
#pragma HLS PIPELINE II=1
#endif
        gap_sum[oc] = 0;
    }

    for (int t = 0; t < LOB_T; ++t) {
        for (int oc = 0; oc < LOB_C2; ++oc) {
#ifdef ARCH_LO
#pragma HLS PIPELINE II=1
            int32_t acc = CONV3_B[oc];
            for (int ic = 0; ic < LOB_C1; ++ic) {
#pragma HLS UNROLL
                for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                    acc += (int32_t)h2_pad[ic][t + k] * (int32_t)CONV3_W[oc][ic][k];
                }
            }
            uint8_t val = req_uint8(acc, CONV3_M[oc]);
            gap_sum[oc] += (int32_t)val;
#else
            int32_t acc = CONV3_B[oc];
            for (int ic = 0; ic < LOB_C1; ic += FOLD_C1) {
#pragma HLS PIPELINE II=1
                int32_t partial = 0;
                for (int f = 0; f < FOLD_C1; ++f) {
#pragma HLS UNROLL
                    for (int k = 0; k < LOB_KERNEL_SIZE; ++k) {
#pragma HLS UNROLL
                        partial += (int32_t)h2_pad[ic + f][t + k] * (int32_t)CONV3_W[oc][ic + f][k];
                    }
                }
                acc += partial;
            }
            uint8_t val = req_uint8(acc, CONV3_M[oc]);
            gap_sum[oc] += (int32_t)val;
#endif
        }
    }

    for (int oc = 0; oc < LOB_C2; ++oc) {
#pragma HLS PIPELINE II=1
        pooled[oc] = gap_div10(gap_sum[oc]);
    }
}

// ---------------------------------------------------------------------------
// Stage 6: Two-layer fully-connected classifier (FC1 ReLU + FC2 signed logits)
// ---------------------------------------------------------------------------
static void fc_classifier(
    const uint8_t pooled[LOB_C2],
    int8_t out_logits[LOB_NUM_CLASSES]
) {
#pragma HLS INLINE off
    uint8_t h_fc1[LOB_FC_H];
#ifdef ARCH_LO
#pragma HLS ARRAY_PARTITION variable=h_fc1 complete dim=1
#endif

    // FC1: C2 -> FC_H (ReLU)
    for (int o = 0; o < LOB_FC_H; ++o) {
#ifdef ARCH_LO
#pragma HLS PIPELINE II=1
        int32_t acc = FC1_B[o];
        for (int i = 0; i < LOB_C2; ++i) {
#pragma HLS UNROLL
            acc += (int32_t)pooled[i] * (int32_t)FC1_W[o][i];
        }
        h_fc1[o] = req_uint8(acc, FC1_M[o]);
#else
        int32_t acc = FC1_B[o];
        for (int i = 0; i < LOB_C2; i += FOLD_C2) {
#pragma HLS PIPELINE II=1
            int32_t partial = 0;
            for (int f = 0; f < FOLD_C2; ++f) {
#pragma HLS UNROLL
                partial += (int32_t)pooled[i + f] * (int32_t)FC1_W[o][i + f];
            }
            acc += partial;
        }
        h_fc1[o] = req_uint8(acc, FC1_M[o]);
#endif
    }

    // FC2: FC_H -> 3 raw signed INT8 logits (no Softmax on-chip)
    for (int o = 0; o < LOB_NUM_CLASSES; ++o) {
#pragma HLS PIPELINE II=1
        int32_t acc = FC2_B[o];
        for (int i = 0; i < LOB_FC_H; ++i) {
#pragma HLS UNROLL
            acc += (int32_t)h_fc1[i] * (int32_t)FC2_W[o][i];
        }
        out_logits[o] = req_int8(acc, FC2_M[o]);
    }
}

// ---------------------------------------------------------------------------
// Top-level synthesizable IP entry point (AXI4-Lite CTRL for Kria KV260 PYNQ)
// ---------------------------------------------------------------------------
void lob_inference(
    const uint8_t in_window[LOB_T * LOB_C_IN],
    int8_t out_logits[LOB_NUM_CLASSES]
) {
#pragma HLS INTERFACE s_axilite port=in_window  bundle=CTRL
#pragma HLS INTERFACE s_axilite port=out_logits bundle=CTRL
#pragma HLS INTERFACE s_axilite port=return     bundle=CTRL

    // On-chip intermediate buffers (fully resident in registers/BRAM, zero DDR access)
    int16_t x_pad[LOB_C_IN][LOB_T + 2];
    uint8_t h1_pad[LOB_C1][LOB_T + 2];
    uint8_t ra_pad[LOB_C1][LOB_T + 2];
    uint8_t h2_pad[LOB_C1][LOB_T + 2];
    uint8_t pooled[LOB_C2];

#ifdef ARCH_LO
    // Partition channel + temporal-kernel axes for single-cycle parallel MAC fetch
#pragma HLS ARRAY_PARTITION variable=x_pad  complete dim=1
#pragma HLS ARRAY_PARTITION variable=x_pad  complete dim=2
#pragma HLS ARRAY_PARTITION variable=h1_pad complete dim=1
#pragma HLS ARRAY_PARTITION variable=h1_pad complete dim=2
#pragma HLS ARRAY_PARTITION variable=ra_pad complete dim=1
#pragma HLS ARRAY_PARTITION variable=ra_pad complete dim=2
#pragma HLS ARRAY_PARTITION variable=h2_pad complete dim=1
#pragma HLS ARRAY_PARTITION variable=h2_pad complete dim=2
#pragma HLS ARRAY_PARTITION variable=pooled complete dim=1

#pragma HLS ARRAY_PARTITION variable=CONV1_W      complete dim=2
#pragma HLS ARRAY_PARTITION variable=CONV1_W      complete dim=3
#pragma HLS ARRAY_PARTITION variable=RES_CONV_A_W complete dim=2
#pragma HLS ARRAY_PARTITION variable=RES_CONV_A_W complete dim=3
#pragma HLS ARRAY_PARTITION variable=RES_CONV_B_W complete dim=2
#pragma HLS ARRAY_PARTITION variable=RES_CONV_B_W complete dim=3
#pragma HLS ARRAY_PARTITION variable=CONV3_W      complete dim=2
#pragma HLS ARRAY_PARTITION variable=CONV3_W      complete dim=3
#pragma HLS ARRAY_PARTITION variable=FC1_W        complete dim=2
#pragma HLS ARRAY_PARTITION variable=FC2_W        complete dim=2
#else
    // Cyclic partitioning matched to dimension-aware folding factors (zero bank conflicts)
#pragma HLS ARRAY_PARTITION variable=x_pad  cyclic factor=FOLD_C_IN dim=1
#pragma HLS ARRAY_PARTITION variable=x_pad  complete dim=2
#pragma HLS ARRAY_PARTITION variable=h1_pad cyclic factor=FOLD_C1   dim=1
#pragma HLS ARRAY_PARTITION variable=h1_pad complete dim=2
#pragma HLS ARRAY_PARTITION variable=ra_pad cyclic factor=FOLD_C1   dim=1
#pragma HLS ARRAY_PARTITION variable=ra_pad complete dim=2
#pragma HLS ARRAY_PARTITION variable=h2_pad cyclic factor=FOLD_C1   dim=1
#pragma HLS ARRAY_PARTITION variable=h2_pad complete dim=2
#pragma HLS ARRAY_PARTITION variable=pooled cyclic factor=FOLD_C2   dim=1

#pragma HLS ARRAY_PARTITION variable=CONV1_W      cyclic factor=FOLD_C_IN dim=2
#pragma HLS ARRAY_PARTITION variable=CONV1_W      complete dim=3
#pragma HLS ARRAY_PARTITION variable=RES_CONV_A_W cyclic factor=FOLD_C1   dim=2
#pragma HLS ARRAY_PARTITION variable=RES_CONV_A_W complete dim=3
#pragma HLS ARRAY_PARTITION variable=RES_CONV_B_W cyclic factor=FOLD_C1   dim=2
#pragma HLS ARRAY_PARTITION variable=RES_CONV_B_W complete dim=3
#pragma HLS ARRAY_PARTITION variable=CONV3_W      cyclic factor=FOLD_C1   dim=2
#pragma HLS ARRAY_PARTITION variable=CONV3_W      complete dim=3
#pragma HLS ARRAY_PARTITION variable=FC1_W        cyclic factor=FOLD_C2   dim=2
#pragma HLS ARRAY_PARTITION variable=FC2_W        complete dim=2
#endif

    preprocess_input(in_window, x_pad);
    conv_layer1(x_pad, h1_pad);
    res_conv_a_layer(h1_pad, ra_pad);
    res_conv_b_and_add(ra_pad, h1_pad, h2_pad);
    conv3_and_gap(h2_pad, pooled);
    fc_classifier(pooled, out_logits);
}
