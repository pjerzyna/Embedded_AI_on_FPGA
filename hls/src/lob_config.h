// Compile-time configuration for Vitis HLS LOB Residual 1D-CNN Accelerator (Kria KV260 XCK26)
#ifndef LOB_CONFIG_H
#define LOB_CONFIG_H

// Select pruned/quantized INT8 model variant via compiler flag (-DMODEL_P0 / -DMODEL_P50 / -DMODEL_P75)
#if defined(MODEL_P0)
    #include "../weights/weights_P0_int8.h"
    #define MODEL_NAME "P0_64_128_64"
#elif defined(MODEL_P75)
    #include "../weights/weights_P75_int8.h"
    #define MODEL_NAME "P75_16_32_16"
#else
    // Default: Golden Pareto point P50 (32/64/32, 20.6 KB INT8, -70% MAC, Test F1 = 0.4515)
    #ifndef MODEL_P50
        #define MODEL_P50
    #endif
    #include "../weights/weights_P50_int8.h"
    #define MODEL_NAME "P50_32_64_32"
#endif

// Architecture folding mode:
//   ARCH_LO    (default): Latency-Optimized fully-unrolled inner MAC datapath (<25 us on KV260 @ 100 MHz)
//   ARCH_MIXED          : Dimension-aware mixed-factor cyclic folding (minimal LUT/DSP for multi-stream)
#if !defined(ARCH_LO) && !defined(ARCH_MIXED)
    #define ARCH_LO
#endif

// Dimension-aware cyclic folding factors for ARCH_MIXED (guaranteed divisors of channel widths)
#define FOLD_C_IN 8
#if LOB_C1 >= 16
    #define FOLD_C1 8
#else
    #define FOLD_C1 LOB_C1
#endif
#if LOB_C2 >= 16
    #define FOLD_C2 16
#else
    #define FOLD_C2 LOB_C2
#endif

#define LOB_KERNEL_SIZE 3

#endif // LOB_CONFIG_H
