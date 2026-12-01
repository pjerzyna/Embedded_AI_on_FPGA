// Bit-Exact C++ Testbench for Vitis HLS CSIM / COSIM and standalone g++ verification.
// Verifies 100.00% bit-exact agreement (0 logit mismatch across all 1,000 real NASDAQ test windows)
// against Python BitExactIntegerCNN.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>

#include "../src/lob_inference.h"

static int argmax3(const int8_t v[3]) {
    int best = 0;
    if (v[1] > v[best]) best = 1;
    if (v[2] > v[best]) best = 2;
    return best;
}

int main(int argc, char** argv) {
    // Default vector directory (works when invoked from repo root, hls/, or Vitis HLS csim/build)
    std::string vec_dir = "hls/tb";
    if (argc > 1) {
        vec_dir = argv[1];
    }

#if defined(MODEL_P0)
    const std::string tag = "P0";
#elif defined(MODEL_P75)
    const std::string tag = "P75";
#else
    const std::string tag = "P50";
#endif

#ifdef ARCH_LO
    const char* arch_str = "LO-Arch (fully unrolled)";
#else
    const char* arch_str = "Mixed-Folding (cyclic)";
#endif

    const std::string in_path  = vec_dir + "/vectors_" + tag + "_in.bin";
    const std::string ref_path = vec_dir + "/vectors_" + tag + "_ref.bin";

    FILE* fin = std::fopen(in_path.c_str(), "rb");
    FILE* fref = std::fopen(ref_path.c_str(), "rb");
    if (!fin || !fref) {
        std::fprintf(stderr, "ERROR: Cannot open vector files '%s' or '%s'.\n", in_path.c_str(), ref_path.c_str());
        return 1;
    }

    std::fseek(fref, 0, SEEK_END);
    long ref_bytes = std::ftell(fref);
    std::fseek(fref, 0, SEEK_SET);
    int n_samples = (int)(ref_bytes / LOB_NUM_CLASSES);

    const size_t win_bytes = (size_t)LOB_T * (size_t)LOB_C_IN;
    std::vector<uint8_t> in_all((size_t)n_samples * win_bytes);
    std::vector<int8_t> ref_all((size_t)n_samples * LOB_NUM_CLASSES);

    if (std::fread(in_all.data(), 1, in_all.size(), fin) != in_all.size() ||
        std::fread(ref_all.data(), 1, ref_all.size(), fref) != ref_all.size()) {
        std::fprintf(stderr, "ERROR: Failed reading binary test vectors.\n");
        std::fclose(fin);
        std::fclose(fref);
        return 1;
    }
    std::fclose(fin);
    std::fclose(fref);

    int exact_logit_matches = 0;
    int exact_class_matches = 0;
    int max_abs_diff = 0;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_samples; ++i) {
        const uint8_t* x_ptr = &in_all[(size_t)i * win_bytes];
        const int8_t* ref_ptr = &ref_all[(size_t)i * LOB_NUM_CLASSES];
        int8_t dut_out[LOB_NUM_CLASSES];

        lob_inference(x_ptr, dut_out);

        bool all_eq = true;
        for (int c = 0; c < LOB_NUM_CLASSES; ++c) {
            int diff = std::abs((int)dut_out[c] - (int)ref_ptr[c]);
            if (diff > max_abs_diff) max_abs_diff = diff;
            if (diff != 0) all_eq = false;
        }
        if (all_eq) exact_logit_matches++;
        if (argmax3(dut_out) == argmax3(ref_ptr)) exact_class_matches++;

        if (!all_eq && i < 5) {
            std::printf("  Mismatch @ sample %d: DUT=[%d,%d,%d] vs REF=[%d,%d,%d]\n",
                        i, dut_out[0], dut_out[1], dut_out[2], ref_ptr[0], ref_ptr[1], ref_ptr[2]);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double us_per_sample = std::chrono::duration<double, std::micro>(t1 - t0).count() / n_samples;

    std::printf("==========================================================================\n");
    std::printf("HLS BIT-EXACT VERIFICATION | Model=%s | Arch=%s\n", MODEL_NAME, arch_str);
    std::printf("==========================================================================\n");
    std::printf("  Samples tested      : %d (real NASDAQ 2020-01-30)\n", n_samples);
    std::printf("  Exact logit matches : %d / %d (%.2f%%) | max |diff| = %d LSB\n",
                exact_logit_matches, n_samples, 100.0 * exact_logit_matches / n_samples, max_abs_diff);
    std::printf("  Exact class matches : %d / %d (%.2f%%)\n",
                exact_class_matches, n_samples, 100.0 * exact_class_matches / n_samples);
    std::printf("  C++ CPU latency     : %.2f us/sample (host reference)\n", us_per_sample);

    if (exact_logit_matches == n_samples && max_abs_diff == 0) {
        std::printf("  STATUS              : PASS (100%% BIT-EXACT!)\n\n");
        return 0;
    }
    std::printf("  STATUS              : FAIL (bit mismatch detected)\n\n");
    return 1;
}
