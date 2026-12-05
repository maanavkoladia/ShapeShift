// ShapeShift 64-PE fabric: a 2x2 grid of 4x4 blocks plus the execution and
// configuration controller. CONFIGURABLE=0 constant-folds every boundary to the
// combined 8x8 routing (fixed baseline); CONFIGURABLE=1 keeps all four modes.
// Interface, lane order, storage layout and handshake rules: rtl/README.md.
module ss_fabric
  import ss_pkg::*;
#(
  parameter bit CONFIGURABLE = 1'b1,
  parameter bit TAG_CHECK    = 1'b0,
  parameter int NWR          = 1      // operand write lanes per port
) (
  input  logic                      clk,
  input  logic                      rst_n,
  // Mode request (accepted only while idle; results already transferred).
  input  logic                      mode_req_valid,
  input  logic [1:0]                mode_req_mode,
  output logic                      mode_req_ready,
  output logic [1:0]                mode_cur,
  output logic                      mode_rdy,
  // Job descriptor.
  input  logic                      cmd_valid,
  output logic                      cmd_ready,
  input  logic [CMD_W-1:0]          cmd_data,
  // Local operand storage write ports (host preload while idle). One lane
  // with *_mcast set is one source transfer delivered to both edge banks.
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
  // Operand source not ready for the next enabled clock.
  input  logic                      in_stall,
  // Result beat: up to 16 lanes per transfer.
  output logic                      res_valid,
  input  logic                      res_ready,
  output logic [NLANE-1:0]          res_lane_valid,
  output logic [NLANE-1:0][PW-1:0]  res_data,
  output logic [NLANE-1:0][CW-1:0]  res_m,
  output logic [NLANE-1:0][CW-1:0]  res_n,
  output logic [NLANE-1:0][1:0]     res_core,
  output logic                      res_final,
  // Status and counters.
  output logic                      busy,
  output logic                      job_done,
  output logic                      step_o,
  output logic [1:0]                phase_o,
  output logic [15:0]               perf_cycles,
  output logic [15:0]               perf_steps,
  output logic [63:0]               dbg_mac_fire
);
  localparam int NC = CONFIGURABLE ? NCORE : 1;
  // ---------------------------------------------------------------- control
  logic [1:0]                 state;
  logic [1:0]                 mode_q;
  logic                       row_split, col_split;
  logic [CNTW-1:0]            cnt;
  logic [NCORE-1:0]           cv;
  logic [NCORE-1:0][4:0]      cm;
  logic [NCORE-1:0][3:0]      ck, cn;
  logic [NCORE-1:0][CW-1:0]   cmoff, cnoff;
  logic [NCORE-1:0][7:0]      cexp, crcv;
  logic                       k_last_q;
  logic                       out_taken;
  logic                       idle, load, exec, load_last, step, done;
  logic                       cmd_fire, mode_fire, any_out, xfer, out_ok;
  logic [NLANE-1:0]           lane_v;
  logic [NLANE-1:0][1:0]      lane_core;
  logic [NCORE-1:0][4:0]      add;
  logic [NCORE-1:0]           core_done;
  logic [CNTW-1:0]            r_last;
  assign row_split = CONFIGURABLE && mode_q[0];
  assign col_split = CONFIGURABLE && mode_q[1];
  assign mode_cur  = {col_split, row_split};
  assign idle      = state == S_IDLE;
  assign load      = state == S_LOAD;
  assign exec      = state == S_EXEC;
  assign r_last    = row_split ? 6'd3 : 6'd7;
  assign load_last = load && cnt == r_last;
  assign mode_req_ready = idle;
  assign mode_fire      = mode_req_valid && mode_req_ready;
  assign mode_rdy       = idle && !mode_req_valid;
  assign cmd_ready      = idle && !mode_req_valid && cmd_data[1:0] == mode_cur;
  assign cmd_fire       = cmd_valid && cmd_ready;
  assign any_out   = exec && |lane_v;
  assign res_valid = any_out && !out_taken;
  assign xfer      = res_valid && res_ready;
  assign out_ok    = !any_out || out_taken || res_ready;
  assign step      = !idle && !in_stall && out_ok;
  always_comb begin
    for (int q = 0; q < NCORE; q++) begin
      add[q] = '0;
      for (int l = 0; l < NLANE; l++)
        add[q] = add[q] + 5'(lane_v[l] && lane_core[l] == q[1:0]);
      core_done[q] = !cv[q] || (crcv[q] + (xfer ? 8'(add[q]) : 8'd0) == cexp[q]);
    end
  end
  assign done = step && exec && &core_done;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state     <= S_IDLE;
      mode_q    <= MODE_COMBINED;
      cnt       <= '0;
      cv        <= '0;
      out_taken <= 1'b0;
      job_done  <= 1'b0;
    end else begin
      job_done <= done;
      if (mode_fire) mode_q <= mode_req_mode;
      if (step)      out_taken <= 1'b0;
      else if (xfer) out_taken <= 1'b1;
      if (cmd_fire) begin
        state    <= S_LOAD;
        cnt      <= '0;
        k_last_q <= cmd_data[2];
        for (int q = 0; q < NCORE; q++) begin
          cv[q]    <= (q < NC) && cmd_data[3 + q*CORE_W + F_V];
          cm[q]    <= cmd_data[3 + q*CORE_W + F_M +: 5];
          ck[q]    <= cmd_data[3 + q*CORE_W + F_K +: 4];
          cn[q]    <= cmd_data[3 + q*CORE_W + F_N +: 4];
          cmoff[q] <= cmd_data[3 + q*CORE_W + F_MOFF +: CW];
          cnoff[q] <= cmd_data[3 + q*CORE_W + F_NOFF +: CW];
          cexp[q]  <= 8'(cmd_data[3 + q*CORE_W + F_M +: 5]) * 8'(cmd_data[3 + q*CORE_W + F_N +: 4]);
          crcv[q]  <= '0;
        end
      end else begin
        if (step) begin
          if (load) begin
            cnt <= load_last ? '0 : cnt + 1'b1;
            if (load_last) state <= S_EXEC;
          end else if (done) begin
            state <= S_IDLE;
          end else begin
            cnt <= cnt + 1'b1;
          end
        end
        if (xfer)
          for (int q = 0; q < NCORE; q++) crcv[q] <= crcv[q] + 8'(add[q]);
      end
    end
  end
  always_ff @(posedge clk) begin
    if (cmd_fire) begin
      perf_cycles <= '0;
      perf_steps  <= '0;
    end else if (!idle) begin
      perf_cycles <= perf_cycles + 1'b1;
      if (step) perf_steps <= perf_steps + 1'b1;
    end
  end
  assign busy    = !idle;
  assign step_o  = step;
  assign phase_o = state;
  // -------------------------------------------------------- operand storage
  // A: bank = edge | m[3], 8 rows x 8 words per bank (128 B total).
  // B: bank = edge | k[2], 8 cols x 4 words per bank (64 B total).
  // Multicast (configurable design only) writes address m[2:0] / k[1:0] of
  // both banks: the split-edge core receives the same operand as the edge-0
  // core. Lanes must not target the same word in one cycle.
  logic [DW-1:0] a_mem [2][8][8];
  logic [DW-1:0] b_mem [2][8][4];
  always_ff @(posedge clk) begin
    for (int i = 0; i < NWR; i++) begin
      if (a_wr_en[i]) begin
        if (CONFIGURABLE && a_wr_mcast[i]) begin
          a_mem[0][a_wr_row[i]][a_wr_m[i][2:0]] <= a_wr_data[i];
          a_mem[1][a_wr_row[i]][a_wr_m[i][2:0]] <= a_wr_data[i];
        end else begin
          a_mem[a_wr_edge[i] | a_wr_m[i][3]][a_wr_row[i]][a_wr_m[i][2:0]] <= a_wr_data[i];
        end
      end
      if (b_wr_en[i]) begin
        if (CONFIGURABLE && b_wr_mcast[i]) begin
          b_mem[0][b_wr_col[i]][b_wr_k[i][1:0]] <= b_wr_data[i];
          b_mem[1][b_wr_col[i]][b_wr_k[i][1:0]] <= b_wr_data[i];
        end else begin
          b_mem[b_wr_edge[i] | b_wr_k[i][2]][b_wr_col[i]][b_wr_k[i][1:0]] <= b_wr_data[i];
        end
      end
    end
  end
  // ------------------------------------------------------ boundary sources
  // Edge e=0 is the physical left/top edge; e=1 is the internal split edge
  // (column 4 for activations, row 4 for weights and partial sums).
  logic                 nx_exec;
  logic [CNTW-1:0]      nx_t;
  logic [1:0][7:0]            ai_v_nx, ai_v, pi_v_nx, pi_v;
  logic [1:0][7:0][DW-1:0]    ai_d_nx, ai_d, wi;
  logic [1:0][7:0][TAGW-1:0]  ai_t_nx, ai_t, pi_t_nx, pi_t;
  assign nx_exec = load_last || exec;
  assign nx_t    = load_last ? '0 : cnt + 1'b1;
  always_comb begin
    for (int e = 0; e < 2; e++) begin
      for (int i = 0; i < 8; i++) begin
        logic [1:0]      cq;
        logic [2:0]      li;
        logic [CNTW:0]   tg;
        logic [2:0]      sr;
        // Activation lane: physical row i entering block column e.
        cq = core_of(row_split, col_split, i[2], e[0]);
        li = row_split ? {1'b0, i[1:0]} : i[2:0];
        tg = {1'b0, nx_t} - (CNTW+1)'(li);
        ai_v_nx[e][i] = nx_exec && (e == 0 || col_split) && cv[cq] && 4'(li) < ck[cq] &&
                        !tg[CNTW] && tg < (CNTW+1)'(cm[cq]);
        ai_d_nx[e][i] = a_mem[e[0] | tg[3]][i][tg[2:0]];
        ai_t_nx[e][i] = TAGW'(tg);
        // Weight and partial-sum lanes: physical column i entering block row e.
        cq = core_of(row_split, col_split, e[0], i[2]);
        li = col_split ? {1'b0, i[1:0]} : i[2:0];
        tg = {1'b0, nx_t} - (CNTW+1)'(li);
        pi_v_nx[e][i] = nx_exec && (e == 0 || row_split) && cv[cq] && 4'(li) < cn[cq] &&
                        !tg[CNTW] && tg < (CNTW+1)'(cm[cq]);
        pi_t_nx[e][i] = TAGW'(tg);
        sr = 3'(r_last - cnt);
        wi[e][i] = (load && (e == 0 || row_split) && cv[cq] && 4'(sr) < ck[cq] && 4'(li) < cn[cq])
                   ? b_mem[e[0] | sr[2]][i][sr[1:0]] : '0;
      end
    end
  end
  // Next-step injections are registered so the PE MAC path starts at a flop.
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ai_v <= '0;
      pi_v <= '0;
    end else if (step) begin
      ai_v <= ai_v_nx;
      pi_v <= pi_v_nx;
    end
  end
  always_ff @(posedge clk) begin
    if (step) begin
      ai_d <= ai_d_nx;
      ai_t <= ai_t_nx;
      pi_t <= pi_t_nx;
    end
  end
  // Static per-job enables for block (br,bc) row/column i, registered during LOAD.
  logic [1:0][1:0][3:0] row_act_q, col_act_q;
  always_ff @(posedge clk) begin
    if (load) begin
      for (int br = 0; br < 2; br++) begin
        for (int bc = 0; bc < 2; bc++) begin
          for (int i = 0; i < 4; i++) begin
            logic [1:0] cq;
            logic [2:0] lr, lc;
            cq = core_of(row_split, col_split, br[0], bc[0]);
            lr = row_split ? {1'b0, i[1:0]} : {br[0], i[1:0]};
            lc = col_split ? {1'b0, i[1:0]} : {bc[0], i[1:0]};
            row_act_q[br][bc][i] <= 4'(lr) < ck[cq];
            col_act_q[br][bc][i] <= 4'(lc) < cn[cq];
          end
        end
      end
    end
  end
  // ------------------------------------------------------------ 2x2 blocks
  logic [1:0][1:0][3:0][DW-1:0]    b_w_n, b_w_s, b_a_w, b_a_e;
  logic [1:0][1:0][3:0]            b_av_w, b_av_e, b_pv_n, b_pv_s, b_pv_sx;
  logic [1:0][1:0][3:0][TAGW-1:0]  b_at_w, b_at_e, b_pt_n, b_pt_s, b_pt_sx;
  logic [1:0][1:0][3:0][PW-1:0]    b_p_n, b_p_s, b_p_sx;
  logic [1:0][1:0][15:0]           b_mac;
  for (genvar br = 0; br < 2; br++) begin : g_br
    for (genvar bc = 0; bc < 2; bc++) begin : g_bc
      for (genvar i = 0; i < 4; i++) begin : g_i
        // West: left edge for block column 0; split edge or east neighbor.
        if (bc == 0) begin : g_wl
          assign b_av_w[br][bc][i] = ai_v[0][br*4+i];
          assign b_a_w[br][bc][i]  = ai_d[0][br*4+i];
          assign b_at_w[br][bc][i] = ai_t[0][br*4+i];
        end else begin : g_wm
          assign b_av_w[br][bc][i] = col_split ? ai_v[1][br*4+i] : b_av_e[br][0][i];
          assign b_a_w[br][bc][i]  = col_split ? ai_d[1][br*4+i] : b_a_e[br][0][i];
          assign b_at_w[br][bc][i] = col_split ? ai_t[1][br*4+i] : b_at_e[br][0][i];
        end
        // North: top edge for block row 0; split edge or south neighbor.
        if (br == 0) begin : g_nt
          assign b_w_n[br][bc][i]  = wi[0][bc*4+i];
          assign b_pv_n[br][bc][i] = pi_v[0][bc*4+i];
          assign b_p_n[br][bc][i]  = '0;
          assign b_pt_n[br][bc][i] = pi_t[0][bc*4+i];
        end else begin : g_nm
          assign b_w_n[br][bc][i]  = row_split ? wi[1][bc*4+i]   : b_w_s[0][bc][i];
          assign b_pv_n[br][bc][i] = row_split ? pi_v[1][bc*4+i] : b_pv_s[0][bc][i];
          assign b_p_n[br][bc][i]  = row_split ? '0              : b_p_s[0][bc][i];
          assign b_pt_n[br][bc][i] = row_split ? pi_t[1][bc*4+i] : b_pt_s[0][bc][i];
        end
      end
      ss_block #(.TAG_CHECK(TAG_CHECK)) u_blk (
        .clk, .rst_n, .step, .load,
        .row_act(row_act_q[br][bc]), .col_act(col_act_q[br][bc]),
        .w_n(b_w_n[br][bc]),   .w_s(b_w_s[br][bc]),
        .a_v_w(b_av_w[br][bc]), .a_w(b_a_w[br][bc]), .at_w(b_at_w[br][bc]),
        .a_v_e(b_av_e[br][bc]), .a_e(b_a_e[br][bc]), .at_e(b_at_e[br][bc]),
        .p_v_n(b_pv_n[br][bc]), .p_n(b_p_n[br][bc]), .pt_n(b_pt_n[br][bc]),
        .p_v_s(b_pv_s[br][bc]), .p_s(b_p_s[br][bc]), .pt_s(b_pt_s[br][bc]),
        .p_v_sx(b_pv_sx[br][bc]), .p_sx(b_p_sx[br][bc]), .pt_sx(b_pt_sx[br][bc]),
        .mac_fire(b_mac[br][bc])
      );
      for (genvar i = 0; i < 16; i++) begin : g_mac
        assign dbg_mac_fire[(br*4 + i/4)*8 + bc*4 + i%4] = b_mac[br][bc][i];
      end
    end
  end
  // ----------------------------------------------------------- result lanes
  // Lane ob*8+c carries the token committed into physical row ob*4+3,
  // column c on this step (ob=0 is used only by row splits).
  for (genvar ob = 0; ob < 2; ob++) begin : g_ob
    for (genvar c = 0; c < 8; c++) begin : g_oc
      localparam int L = ob*8 + c;
      localparam logic [2:0] LC_SPLIT = 3'(c % 4);
      localparam logic [2:0] LC_FULL  = 3'(c);
      logic [1:0]      cq;
      logic [2:0]      lc;
      logic [CNTW-1:0] tg;
      assign cq = core_of(row_split, col_split, ob[0], c[2]);
      assign lc = col_split ? LC_SPLIT : LC_FULL;
      assign tg = cnt - r_last - CNTW'(lc);
      assign lane_core[L] = cq;
      assign lane_v[L] = exec && (ob == 1 || row_split) && b_pv_sx[ob][c/4][c%4];
      assign res_lane_valid[L] = lane_v[L] && !out_taken;
      assign res_data[L] = b_p_sx[ob][c/4][c%4];
      assign res_m[L]    = cmoff[cq] + CW'(tg);
      assign res_n[L]    = cnoff[cq] + CW'(lc);
      assign res_core[L] = cq;
`ifndef SYNTHESIS
      if (TAG_CHECK) begin : g_chk
        always_ff @(posedge clk)
          if (rst_n && step && lane_v[L] && b_pt_sx[ob][c/4][c%4] != tg[TAGW-1:0])
            $error("ss_fabric lane %0d: output tag %0d != coordinate tag %0d",
                   L, b_pt_sx[ob][c/4][c%4], tg);
      end
`endif
    end
  end
  assign res_final = k_last_q;
endmodule
