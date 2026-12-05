// Synthesis harness shared by both designs: every fabric port is registered so
// timing is reported reg-to-reg in out-of-context runs. The result sink and
// stall inputs are external registered ports so no logic is optimized away.
module ss_synth_top
  import ss_pkg::*;
#(
  parameter bit CONFIGURABLE = 1'b1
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
  input  logic                      a_wr_en,
  input  logic                      a_wr_edge,
  input  logic                      a_wr_mcast,
  input  logic [2:0]                a_wr_row,
  input  logic [3:0]                a_wr_m,
  input  logic [DW-1:0]             a_wr_data,
  input  logic                      b_wr_en,
  input  logic                      b_wr_edge,
  input  logic                      b_wr_mcast,
  input  logic [2:0]                b_wr_col,
  input  logic [2:0]                b_wr_k,
  input  logic [DW-1:0]             b_wr_data,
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
  output logic [15:0]               perf_cycles,
  output logic [15:0]               perf_steps
);
  logic                      rst_n_q, mode_req_valid_q, cmd_valid_q, in_stall_q, res_ready_q;
  logic [1:0]                mode_req_mode_q;
  logic [CMD_W-1:0]          cmd_data_q;
  logic                      a_wr_en_q, a_wr_edge_q, a_wr_mcast_q;
  logic                      b_wr_en_q, b_wr_edge_q, b_wr_mcast_q;
  logic [2:0]                a_wr_row_q, b_wr_col_q, b_wr_k_q;
  logic [3:0]                a_wr_m_q;
  logic [DW-1:0]             a_wr_data_q, b_wr_data_q;
  logic                      f_mode_req_ready, f_mode_rdy, f_cmd_ready, f_res_valid;
  logic [1:0]                f_mode_cur;
  logic [NLANE-1:0]          f_res_lane_valid;
  logic [NLANE-1:0][PW-1:0]  f_res_data;
  logic [NLANE-1:0][CW-1:0]  f_res_m, f_res_n;
  logic [NLANE-1:0][1:0]     f_res_core;
  logic                      f_res_final, f_busy, f_job_done;
  logic [15:0]               f_perf_cycles, f_perf_steps;
  always_ff @(posedge clk) begin
    rst_n_q          <= rst_n;
    mode_req_valid_q <= mode_req_valid;
    mode_req_mode_q  <= mode_req_mode;
    cmd_valid_q      <= cmd_valid;
    cmd_data_q       <= cmd_data;
    a_wr_en_q        <= a_wr_en;
    a_wr_edge_q      <= a_wr_edge;
    a_wr_mcast_q     <= a_wr_mcast;
    a_wr_row_q       <= a_wr_row;
    a_wr_m_q         <= a_wr_m;
    a_wr_data_q      <= a_wr_data;
    b_wr_en_q        <= b_wr_en;
    b_wr_edge_q      <= b_wr_edge;
    b_wr_mcast_q     <= b_wr_mcast;
    b_wr_col_q       <= b_wr_col;
    b_wr_k_q         <= b_wr_k;
    b_wr_data_q      <= b_wr_data;
    in_stall_q       <= in_stall;
    res_ready_q      <= res_ready;
    mode_req_ready   <= f_mode_req_ready;
    mode_cur         <= f_mode_cur;
    mode_rdy         <= f_mode_rdy;
    cmd_ready        <= f_cmd_ready;
    res_valid        <= f_res_valid;
    res_lane_valid   <= f_res_lane_valid;
    res_data         <= f_res_data;
    res_m            <= f_res_m;
    res_n            <= f_res_n;
    res_core         <= f_res_core;
    res_final        <= f_res_final;
    busy             <= f_busy;
    job_done         <= f_job_done;
    perf_cycles      <= f_perf_cycles;
    perf_steps       <= f_perf_steps;
  end
  ss_fabric #(.CONFIGURABLE(CONFIGURABLE), .TAG_CHECK(1'b0), .NWR(1)) u_fabric (
    .clk,
    .rst_n(rst_n_q),
    .mode_req_valid(mode_req_valid_q), .mode_req_mode(mode_req_mode_q),
    .mode_req_ready(f_mode_req_ready), .mode_cur(f_mode_cur), .mode_rdy(f_mode_rdy),
    .cmd_valid(cmd_valid_q), .cmd_ready(f_cmd_ready), .cmd_data(cmd_data_q),
    .a_wr_en(a_wr_en_q), .a_wr_edge(a_wr_edge_q), .a_wr_mcast(a_wr_mcast_q), .a_wr_row(a_wr_row_q),
    .a_wr_m(a_wr_m_q), .a_wr_data(a_wr_data_q),
    .b_wr_en(b_wr_en_q), .b_wr_edge(b_wr_edge_q), .b_wr_mcast(b_wr_mcast_q), .b_wr_col(b_wr_col_q),
    .b_wr_k(b_wr_k_q), .b_wr_data(b_wr_data_q),
    .in_stall(in_stall_q),
    .res_valid(f_res_valid), .res_ready(res_ready_q),
    .res_lane_valid(f_res_lane_valid), .res_data(f_res_data),
    .res_m(f_res_m), .res_n(f_res_n), .res_core(f_res_core), .res_final(f_res_final),
    .busy(f_busy), .job_done(f_job_done), .step_o(), .phase_o(),
    .perf_cycles(f_perf_cycles), .perf_steps(f_perf_steps),
    .dbg_mac_fire()
  );
endmodule
