// Native C++ On-Board Benchmark for Kria KV260:
//   1. ARM Cortex-A53 PS (pure C++ -O3 bit-exact INT8 reference)
//   2. Physical FPGA PL Accelerator via /dev/mem mmap (0xA0000000, zero Python overhead)
//
// Prerequisites on Kria KV260:
//   Bitstream lob_kv260_P50.bit must already be loaded (e.g., via PYNQ Overlay).
//
// Build & run on Kria KV260:
//   g++ -O3 -DMODEL_P50 -DARCH_LO -Wno-unknown-pragmas -Isrc bench_kv260_cpp.cpp src/lob_inference.cpp -o bench_kv260
//   sudo ./bench_kv260 ../vectors_P50_in.bin ../vectors_P50_ref.bin

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "lob_inference.h"

static constexpr uintptr_t IP_BASE_ADDR = 0xA0000000UL;
static constexpr size_t    IP_MAP_SIZE  = 0x10000UL;
static constexpr size_t    WORD_CTRL    = 0x000 / 4;
static constexpr size_t    WORD_OUT     = 0x010 / 4;
static constexpr size_t    WORD_IN      = 0x400 / 4;

static int argmax3(const int8_t v[3]) {
    int best = 0;
    if (v[1] > v[best]) best = 1;
    if (v[2] > v[best]) best = 2;
    return best;
}

static double summarize(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double med = (n % 2 == 0) ? 0.5 * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
    double p95 = v[static_cast<size_t>(0.95 * (n - 1))];
    double p99 = v[static_cast<size_t>(0.99 * (n - 1))];
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    double sd = std::sqrt(sq / n);
    std::printf(
        "  %-32s | mean=%8.2f us | median=%8.2f us | p95=%8.2f us | p99=%8.2f us | std=%6.2f us\n",
        name, mean, med, p95, p99, sd
    );
    return med;
}

int main(int argc, char** argv) {
    const char* in_path  = (argc > 1) ? argv[1] : "../vectors_P50_in.bin";
    const char* ref_path = (argc > 2) ? argv[2] : "../vectors_P50_ref.bin";

    FILE* fi = std::fopen(in_path, "rb");
    FILE* fr = std::fopen(ref_path, "rb");
    if (!fi || !fr) {
        std::fprintf(stderr, "ERROR: Cannot open %s or %s\n", in_path, ref_path);
        return 1;
    }

    std::fseek(fr, 0, SEEK_END);
    int n_samples = static_cast<int>(std::ftell(fr) / 3);
    std::fseek(fr, 0, SEEK_SET);

    std::vector<uint8_t> in_all(static_cast<size_t>(n_samples) * 640);
    std::vector<int8_t>  ref_all(static_cast<size_t>(n_samples) * 3);
    if (std::fread(in_all.data(), 1, in_all.size(), fi) != in_all.size() ||
        std::fread(ref_all.data(), 1, ref_all.size(), fr) != ref_all.size()) {
        std::fprintf(stderr, "ERROR: Short read on vector files.\n");
        return 1;
    }
    std::fclose(fi);
    std::fclose(fr);

    // ------------------------------------------------------------------
    // 1. ARM Cortex-A53 PS baseline (pure C++ -O3 bit-exact INT8 model)
    // ------------------------------------------------------------------
    int ps_exact = 0, ps_cls = 0;
    std::vector<double> lat_ps(n_samples);
    int8_t out_ps[3];

    // Warmup
    for (int w = 0; w < 20; ++w) lob_inference(&in_all[0], out_ps);

    for (int i = 0; i < n_samples; ++i) {
        const uint8_t* xp = &in_all[static_cast<size_t>(i) * 640];
        const int8_t*  rp = &ref_all[static_cast<size_t>(i) * 3];
        auto t0 = std::chrono::steady_clock::now();
        lob_inference(xp, out_ps);
        auto t1 = std::chrono::steady_clock::now();
        lat_ps[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (out_ps[0] == rp[0] && out_ps[1] == rp[1] && out_ps[2] == rp[2]) ps_exact++;
        if (argmax3(out_ps) == argmax3(rp)) ps_cls++;
    }

    std::printf("\n[ARM Cortex-A53 PS — C++ -O3] Bit-exact logits: %d/%d (%.2f%%) | classes: %d/%d\n",
                ps_exact, n_samples, 100.0 * ps_exact / n_samples, ps_cls, n_samples);
    double med_ps = summarize("ARM Cortex-A53 PS (C++ -O3)", lat_ps);

    // ------------------------------------------------------------------
    // 2. Physical FPGA PL via native /dev/mem mmap (0xA0000000)
    // ------------------------------------------------------------------
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        std::perror("open(/dev/mem) failed (run with sudo for FPGA PL benchmark)");
        return 0;
    }

    void* map_base = mmap(nullptr, IP_MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, IP_BASE_ADDR);
    if (map_base == MAP_FAILED) {
        std::perror("mmap(/dev/mem) failed");
        close(fd);
        return 1;
    }
    volatile uint32_t* reg = reinterpret_cast<volatile uint32_t*>(map_base);

    // Warmup (ensures TLB & AXI path warm)
    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(&in_all[0]);
    for (int j = 0; j < 160; ++j) reg[WORD_IN + j] = w0[j];
    __sync_synchronize();
    reg[WORD_CTRL] = 1u;
    while ((reg[WORD_CTRL] & 2u) == 0u) {}
    (void)reg[WORD_OUT];

    int pl_exact = 0, pl_cls = 0, max_diff = 0;
    std::vector<double> lat_pl_compute(n_samples);
    std::vector<double> lat_pl_total(n_samples);

    for (int i = 0; i < n_samples; ++i) {
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&in_all[static_cast<size_t>(i) * 640]);
        const int8_t*   rp = &ref_all[static_cast<size_t>(i) * 3];

        auto t0 = std::chrono::steady_clock::now();
        for (int j = 0; j < 160; ++j) {
            reg[WORD_IN + j] = xw[j];
        }
        __sync_synchronize();

        auto t_start = std::chrono::steady_clock::now();
        reg[WORD_CTRL] = 1u;
        while ((reg[WORD_CTRL] & 2u) == 0u) {}
        auto t_done = std::chrono::steady_clock::now();

        uint32_t raw = reg[WORD_OUT];
        int8_t dut[3] = {
            static_cast<int8_t>(raw & 0xFFu),
            static_cast<int8_t>((raw >> 8) & 0xFFu),
            static_cast<int8_t>((raw >> 16) & 0xFFu),
        };
        auto t1 = std::chrono::steady_clock::now();

        lat_pl_compute[i] = std::chrono::duration<double, std::micro>(t_done - t_start).count();
        lat_pl_total[i]   = std::chrono::duration<double, std::micro>(t1 - t0).count();

        bool eq = true;
        for (int c = 0; c < 3; ++c) {
            int d = std::abs(static_cast<int>(dut[c]) - static_cast<int>(rp[c]));
            if (d > max_diff) max_diff = d;
            if (d != 0) eq = false;
        }
        if (eq) pl_exact++;
        if (argmax3(dut) == argmax3(rp)) pl_cls++;
    }

    std::printf("\n[FPGA PL — Kria KV260 C++ /dev/mem] Bit-exact logits: %d/%d (%.2f%%) | classes: %d/%d | max |diff| = %d LSB\n",
                pl_exact, n_samples, 100.0 * pl_exact / n_samples, pl_cls, n_samples, max_diff);
    double med_pl_c = summarize("Kria KV260 PL (C++ compute)", lat_pl_compute);
    double med_pl_t = summarize("Kria KV260 PS+PL (C++ MMIO)", lat_pl_total);

    std::printf("\n=== ON-BOARD SPEEDUP (Same Kria KV260 SoC, 1,000 NASDAQ windows) ===\n");
    std::printf("  ARM Cortex-A53 PS / FPGA PL (compute) : %.2fx\n", med_ps / med_pl_c);
    std::printf("  ARM Cortex-A53 PS / FPGA PS+PL (MMIO) : %.2fx\n", med_ps / med_pl_t);

    munmap(map_base, IP_MAP_SIZE);
    close(fd);
    return (pl_exact == n_samples) ? 0 : 1;
}
