# Out-of-context synthesis + implementation of one ShapeShift design.
#
#   vivado -mode batch -source rtl/vivado/build.tcl \
#          -tclargs <fixed|config> <part> <period_ns> <out_dir>
#
# Both designs use the same harness (ss_synth_top: every port registered), the
# same constraints, and the same flow. Writes reports plus summary.txt
# (key=value) into <out_dir>.
if {[llength $argv] != 4} {
  puts "usage: -tclargs <fixed|config> <part> <period_ns> <out_dir>"
  exit 2
}
lassign $argv design part period out_dir
if {$design eq "fixed"} {
  set cfg 0
} elseif {$design eq "config"} {
  set cfg 1
} else {
  puts "design must be fixed or config"
  exit 2
}
set here [file normalize [file dirname [info script]]]
set src  [file normalize [file join $here .. src]]
file mkdir $out_dir
set out_dir [file normalize $out_dir]
set_part $part
foreach f {ss_pkg.sv ss_pe.sv ss_block.sv ss_fabric.sv ss_synth_top.sv} {
  read_verilog -sv [file join $src $f]
}
set xdc [file join $out_dir constraints.xdc]
set fh [open $xdc w]
puts $fh "create_clock -name clk -period $period \[get_ports clk\]"
puts $fh "set_property HD.CLK_SRC BUFGCTRL_X0Y0 \[get_ports clk\]"
puts $fh "set_input_delay -clock clk 0 \[get_ports -filter {DIRECTION == IN && NAME != clk}\]"
puts $fh "set_output_delay -clock clk 0 \[get_ports -filter {DIRECTION == OUT}\]"
close $fh
read_xdc -mode out_of_context $xdc
synth_design -top ss_synth_top -part $part -mode out_of_context \
  -generic CONFIGURABLE=$cfg -flatten_hierarchy rebuilt
report_utilization -file [file join $out_dir synth_utilization.rpt]
report_timing_summary -file [file join $out_dir synth_timing_summary.rpt]
opt_design
place_design
phys_opt_design
route_design
report_timing_summary -max_paths 10 -file [file join $out_dir route_timing_summary.rpt]
report_utilization -file [file join $out_dir route_utilization.rpt]
report_utilization -hierarchical -file [file join $out_dir route_utilization_hier.rpt]
check_timing -verbose -file [file join $out_dir check_timing.rpt]
report_timing -setup -max_paths 10 -nworst 1 -path_type full \
  -file [file join $out_dir critical_paths.rpt]
report_drc -file [file join $out_dir drc.rpt]
write_checkpoint -force [file join $out_dir routed.dcp]

proc count_cells {filter} {
  return [llength [get_cells -hierarchical -quiet -filter $filter]]
}
set setup [get_timing_paths -setup -max_paths 1]
set hold  [get_timing_paths -hold -max_paths 1]
set crit_cells {}
foreach c [get_cells -quiet -of_objects $setup] {
  lappend crit_cells [regsub -all {\[[0-9]+\]} [get_property NAME $c] {[*]}]
}
set crit_cells [lsort -unique $crit_cells]
set tns 0.0
foreach p [get_timing_paths -quiet -setup -max_paths 100000 -nworst 1 -slack_lesser_than 0] {
  set tns [expr {$tns + [get_property SLACK $p]}]
}
set unconstrained [llength [get_timing_paths -quiet -unconstrained -max_paths 1000 -nworst 1]]
set fh [open [file join $out_dir summary.txt] w]
puts $fh "tool=[version -short]"
puts $fh "design=$design"
puts $fh "part=$part"
puts $fh "period_ns=$period"
puts $fh "wns_ns=[get_property SLACK $setup]"
puts $fh "whs_ns=[get_property SLACK $hold]"
puts $fh "tns_ns=$tns"
puts $fh "unconstrained_paths=$unconstrained"
puts $fh "lut=[count_cells {PRIMITIVE_GROUP == LUT}]"
puts $fh "lutram=[count_cells {PRIMITIVE_GROUP == DMEM}]"
puts $fh "ff=[count_cells {PRIMITIVE_GROUP == REGISTER}]"
puts $fh "dsp=[count_cells {PRIMITIVE_GROUP == ARITHMETIC}]"
puts $fh "bram=[count_cells {PRIMITIVE_GROUP == BLOCKRAM}]"
puts $fh "carry=[count_cells {PRIMITIVE_GROUP == CARRY}]"
puts $fh "crit_start=[get_property STARTPOINT_PIN $setup]"
puts $fh "crit_end=[get_property ENDPOINT_PIN $setup]"
puts $fh "crit_levels=[get_property LOGIC_LEVELS $setup]"
puts $fh "crit_datapath_ns=[get_property DATAPATH_DELAY $setup]"
puts $fh "crit_cells=[join $crit_cells { }]"
close $fh
puts "ShapeShift build done: [file join $out_dir summary.txt]"
