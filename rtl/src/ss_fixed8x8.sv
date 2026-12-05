// Fixed 8x8 baseline: the fabric with every boundary hard-wired to combined.
module ss_fixed8x8
  import ss_pkg::*;
#(
  parameter bit TAG_CHECK = 1'b0,
  parameter int NWR       = 1
) (
  input  logic                      clk,
  input  logic                      rst_n,
  input  logic                      mode_req_valid,
  input  logic [1:0]                mode_req_mode,
  output logic                      mode_req_ready,
  output logic [1:0]                mode_cur,
  output logic                      mode_rdy,
  input  logic                      cmd_valid,
  output logic                      cmd_ready,
  input  logic [CMD_W-1:0]          cmd_data,
  input  logic [NWR-1:0]            a_wr_en,
  input  logic [NWR-1:0]            a_wr_edge,
  input  logic [NWR-1:0]            a_wr_mcast,
  input  logic [NWR-1:0][2:0]       a_wr_row,
  input  logic [NWR-1:0][3:0]       a_wr_m,
  input  logic [NWR-1:0][DW-1:0]    a_wr_data,
  input  logic [NWR-1:0]            b_wr_en,
  input  logic [NWR-1:0]            b_wr_edge,
  input  logic [NWR-1:0]            b_wr_mcast,
  input  logic [NWR-1:0][2:0]       b_wr_col,
  input  logic [NWR-1:0][2:0]       b_wr_k,
  input  logic [NWR-1:0][DW-1:0]    b_wr_data,
  input  logic                      in_stall,
  output logic                      res_valid,
  input  logic                      res_ready,
  output logic [NLANE-1:0]          res_lane_valid,
  output logic [NLANE-1:0][PW-1:0]  res_data,
  output logic [NLANE-1:0][CW-1:0]  res_m,
  output logic [NLANE-1:0][CW-1:0]  res_n,
  output logic [NLANE-1:0][1:0]     res_core,
  output logic                      res_final,
  output logic                      busy,
  output logic                      job_done,
  output logic                      step_o,
  output logic [1:0]                phase_o,
  output logic [15:0]               perf_cycles,
  output logic [15:0]               perf_steps,
  output logic [63:0]               dbg_mac_fire
);
  ss_fabric #(.CONFIGURABLE(1'b0), .TAG_CHECK(TAG_CHECK), .NWR(NWR)) u_fabric (.*);
endmodule
