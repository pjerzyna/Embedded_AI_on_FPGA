# ==============================================================================
# Vitis HLS Build Script for AMD/Xilinx Kria KV260 Vision AI Starter Kit (XCK26)
# ==============================================================================
# Usage (from repository root or hls/ directory):
#   vitis_hls -f hls/scripts/run_hls.tcl                           # default: P50, LO-Arch, 100 MHz
#   MODEL=P75 ARCH=ARCH_LO CLK_NS=5.0 vitis_hls -f hls/scripts/run_hls.tcl   # P75 @ 200 MHz
#   MODEL=P50 ARCH=ARCH_MIXED RUN_COSIM=1 vitis_hls -f hls/scripts/run_hls.tcl
# ==============================================================================

set model     [expr {[info exists ::env(MODEL)]     ? $::env(MODEL)     : "P50"}]
set arch      [expr {[info exists ::env(ARCH)]      ? $::env(ARCH)      : "ARCH_LO"}]
set clk_ns    [expr {[info exists ::env(CLK_NS)]    ? $::env(CLK_NS)    : "10.0"}]
set run_cosim [expr {[info exists ::env(RUN_COSIM)] ? $::env(RUN_COSIM) : "0"}]
set do_export [expr {[info exists ::env(DO_EXPORT)] ? $::env(DO_EXPORT) : "1"}]

# Resolve repo root cleanly regardless of current working directory
set script_dir [file dirname [file normalize [info script]]]
set hls_dir    [file dirname $script_dir]

set proj_name "kv260_lob_${model}_${arch}_clk${clk_ns}ns"
set part_name "xck26-sfvc784-2LV-c"
set cflags    "-DMODEL_${model} -D${arch} -I${hls_dir}/src -I${hls_dir}/weights"

puts "=============================================================================="
puts " Vitis HLS Kria KV260 Build: ${proj_name}"
puts " Part=${part_name} | Clock=${clk_ns} ns | Flags=${cflags}"
puts "=============================================================================="

open_project -reset $proj_name
set_top lob_inference

add_files "${hls_dir}/src/lob_inference.cpp" -cflags $cflags
add_files "${hls_dir}/src/lob_inference.h"
add_files "${hls_dir}/src/lob_arith.h"
add_files "${hls_dir}/src/lob_config.h"

add_files -tb "${hls_dir}/tb/tb_lob_inference.cpp" -cflags $cflags

open_solution -reset "sol_kv260" -flow_target vivado
set_part $part_name
create_clock -period $clk_ns -name default

# 1. C Simulation (bit-exact verification against 1,000 real NASDAQ 2020-01-30 samples)
csim_design -argv "${hls_dir}/tb"

# 2. High-Level Synthesis (generates LUT/DSP/BRAM/FF & deterministic latency reports)
csynth_design

# 3. Optional C/RTL Co-Simulation (set RUN_COSIM=1 for cycle-accurate RTL verification)
if {$run_cosim == "1"} {
    cosim_design -argv "${hls_dir}/tb" -rtl verilog
}

# 4. Export Vivado IP Catalog package (ready for Vivado Block Design + Kria KV260 PYNQ)
if {$do_export == "1"} {
    export_design -rtl verilog -format ip_catalog \
        -description "Bit-exact INT8 Residual 1D-CNN LOB Predictor (${model}, ${arch})" \
        -vendor "agh_eai" -library "lob_fpga" -version "1.0"
}

exit
