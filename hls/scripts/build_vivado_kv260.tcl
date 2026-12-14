# =============================================================================
# Clean From-Scratch Vivado 2025.1 Build Script for Kria KV260 (XCK26)
# Builds: Zynq UltraScale+ MPSoC (AXI HPM0 FPD, PL0=100 MHz) + lob_inference_0
#         + AXI SmartConnect + Proc Sys Reset -> Synthesis -> Impl -> Bitstream
#         -> Copies ready-to-deploy .bit + .hwh bundle into deploy_kv260/
#
# Usage (from repo root):
#   mkdir -p ~/.Xilinx/Vivado && echo "set_param general.maxThreads 1" > ~/.Xilinx/Vivado/Vivado_init.tcl
#   /tools/Xilinx/2025.1/Vivado/bin/vivado -mode batch -source hls/scripts/build_vivado_kv260.tcl
#
# Optional env vars: MODEL=P50|P75|P0  ARCH=ARCH_LO|ARCH_MIXED  CLK_NS=10.0  JOBS=1
# =============================================================================

set_param general.maxThreads 1

set model  [expr {[info exists ::env(MODEL)]  ? $::env(MODEL)  : "P50"}]
set arch   [expr {[info exists ::env(ARCH)]   ? $::env(ARCH)   : "ARCH_LO"}]
set clk_ns [expr {[info exists ::env(CLK_NS)] ? $::env(CLK_NS) : "10.0"}]
set jobs   [expr {[info exists ::env(JOBS)]   ? $::env(JOBS)   : 1}]

set freq_mhz [expr {int(round(1000.0 / double($clk_ns)))}]

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir .. ..]]

set hls_ip_dir [file join $repo_root "kv260_lob_${model}_${arch}_clk${clk_ns}ns" "sol_kv260" "impl" "ip"]
if {![file isdirectory $hls_ip_dir]} {
    error "ERROR: HLS IP directory not found: $hls_ip_dir (run hls/scripts/run_hls.tcl first!)"
}

set proj_name "lob_kv260_${model}"
set proj_dir  [file join $repo_root "kv260_lob_vivado_${model}_clean"]
set deploy_dir [file join $repo_root "deploy_kv260"]

puts "=================================================================="
puts " Clean Vivado Build | Model=$model | Arch=$arch | PL0=${freq_mhz} MHz"
puts " HLS IP Repo : $hls_ip_dir"
puts " Project Dir : $proj_dir"
puts " Jobs / Thrd : jobs=$jobs, maxThreads=1"
puts "=================================================================="

# 1. Clean from-scratch project directory
if {[file exists $proj_dir]} {
    file delete -force $proj_dir
}
create_project -force $proj_name $proj_dir -part xck26-sfvc784-2LV-c

# Apply Kria KV260 SOM board part if available in Vivado installation
set has_board 0
if {![catch {set_property board_part xilinx.com:kv260_som:part0:1.4 [current_project]}]} {
    set has_board 1
    puts "INFO: Applied board_part xilinx.com:kv260_som:part0:1.4"
} else {
    puts "INFO: Kria KV260 board files not found; using bare part xck26-sfvc784-2LV-c"
}

# 2. Register freshly built Vitis HLS IP repository
set_property ip_repo_paths [list $hls_ip_dir] [current_project]
update_ip_catalog -rebuild

# 3. Create Block Design (Zynq UltraScale+ MPSoC + lob_inference_0)
create_bd_design "design_1"

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0
if {$has_board} {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
        -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]
}

# Enforce clean PS-PL interface: ONLY AXI HPM0 FPD + PL0 @ target MHz
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__FPGA_PL1_ENABLE {0} \
    CONFIG.PSU__FPGA_PL2_ENABLE {0} \
    CONFIG.PSU__FPGA_PL3_ENABLE {0} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $freq_mhz \
] [get_bd_cells zynq_ultra_ps_e_0]

create_bd_cell -type ip -vlnv agh_eai:lob_fpga:lob_inference:1.0 lob_inference_0

# Auto-connect AXI4-Lite CTRL via AXI SmartConnect + Processor System Reset
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
    Clk_master {Auto} \
    Clk_slave  {Auto} \
    Clk_xbar   {Auto} \
    Master     {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} \
    Slave      {/lob_inference_0/s_axi_CTRL} \
    ddr_seg    {Auto} \
    intc_ip    {New AXI SmartConnect} \
    master_apm {0} \
} [get_bd_intf_pins lob_inference_0/s_axi_CTRL]

validate_bd_design
save_bd_design

# 4. Generate HDL wrapper and set as top
set bd_file [get_files design_1.bd]
set wrapper_files [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_files
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

# 5. Synthesize -> Implement -> Generate Bitstream (single-threaded for RAM safety)
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1

set status [get_property STATUS [get_runs impl_1]]
puts "=== FINAL STATUS: $status ==="
if {$status ne "write_bitstream Complete!"} {
    close_project
    error "ERROR: Bitstream build failed with status: $status"
}

# 6. Export clean .bit + .hwh + test vectors into deploy_kv260/
file mkdir $deploy_dir
set bit_src [file join $proj_dir "${proj_name}.runs" "impl_1" "design_1_wrapper.bit"]
set hwh_src [file join $proj_dir "${proj_name}.gen" "sources_1" "bd" "design_1" "hw_handoff" "design_1.hwh"]

file copy -force $bit_src [file join $deploy_dir "lob_kv260_${model}.bit"]
file copy -force $hwh_src [file join $deploy_dir "lob_kv260_${model}.hwh"]
file copy -force [file join $repo_root "hls" "scripts" "pynq_kv260_bench.py"] [file join $deploy_dir "pynq_kv260_bench.py"]
file copy -force [file join $repo_root "hls" "tb" "vectors_${model}_in.bin"]  [file join $deploy_dir "vectors_${model}_in.bin"]
file copy -force [file join $repo_root "hls" "tb" "vectors_${model}_ref.bin"] [file join $deploy_dir "vectors_${model}_ref.bin"]

set onnx_src [file join $repo_root "checkpoints" "onnx" "cnn1d_${model}_fused.onnx"]
if {[file exists $onnx_src]} {
    file copy -force $onnx_src [file join $deploy_dir "cnn1d_${model}_fused.onnx"]
}

puts "=================================================================="
puts " SUCCESS! Ready-to-copy Kria KV260 bundle written to: $deploy_dir"
puts "   - lob_kv260_${model}.bit"
puts "   - lob_kv260_${model}.hwh"
puts "   - pynq_kv260_bench.py + vectors_${model}_{in,ref}.bin"
puts "=================================================================="

close_project
exit
