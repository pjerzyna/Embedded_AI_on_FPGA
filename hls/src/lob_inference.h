// Top-level Vitis HLS IP header for Kria KV260 (xck26-sfvc784-2LV-c)
#ifndef LOB_INFERENCE_H
#define LOB_INFERENCE_H

#include <stdint.h>
#include "lob_config.h"

// Single-sample streaming LOB inference core (batch = 1, fully on-chip, zero DDR access).
//   in_window : quantized uint8 input tensor laid out row-major as (T=10, C_IN=64) [640 bytes]
//   out_logits: 3 raw signed INT8 logits [Down (-1), Neutral (0), Up (+1)] (no Softmax on-chip)
void lob_inference(
    const uint8_t in_window[LOB_T * LOB_C_IN],
    int8_t out_logits[LOB_NUM_CLASSES]
);

#endif // LOB_INFERENCE_H
