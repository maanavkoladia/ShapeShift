// Stimulus-driven testbench shared by the fixed and configurable designs.
// Inputs are driven at negedge; the monitor samples at negedge+2 and the
// command driver samples handshakes at negedge+4, so every logged event
// belongs to the following posedge, whose index is `cyc`.
// Stimulus opcodes are documented in rtl/README.md and rtl/tb/gen_vectors.py.
module tb_ss;
  import ss_pkg::*;
  parameter int CONFIGURABLE = 1;
  logic clk = 1'b0;
  always #5 clk = ~clk;
  logic                      rst_n = 1'b0;
  logic                      mode_req_valid = 1'b0;
  logic [1:0]                mode_req_mode = 2'd0;
  logic                      mode_req_ready;
  logic [1:0]                mode_cur;
  logic                      mode_rdy;
  logic                      cmd_valid = 1'b0;
  logic                      cmd_ready;
  logic [CMD_W-1:0]          cmd_data = '0;
  logic                      a_wr_en = 1'b0, a_wr_edge = 1'b0;
  logic [2:0]                a_wr_row = '0;
  logic [3:0]                a_wr_m = '0;
  logic [DW-1:0]             a_wr_data = '0;
  logic                      b_wr_en = 1'b0, b_wr_edge = 1'b0;
  logic [2:0]                b_wr_col = '0, b_wr_k = '0;
  logic [DW-1:0]             b_wr_data = '0;
  logic                      in_stall = 1'b0;
  logic                      res_valid;
  logic                      res_ready = 1'b1;
  logic [NLANE-1:0]          res_lane_valid;
  logic [NLANE-1:0][PW-1:0]  res_data;
  logic [NLANE-1:0][CW-1:0]  res_m, res_n;
  logic [NLANE-1:0][1:0]     res_core;
  logic                      res_final, busy, job_done, step_o;
  logic [1:0]                phase_o;
  logic [15:0]               perf_cycles, perf_steps;
  logic [63:0]               dbg_mac_fire;
  if (CONFIGURABLE != 0) begin : g_dut
    ss_config64 #(.TAG_CHECK(1'b1)) dut (.*);
  end else begin : g_dut
    ss_fixed8x8 #(.TAG_CHECK(1'b1)) dut (.*);
  end
  longint cyc = 0;
  always @(posedge clk) cyc <= cyc + 1;
  int lf, errors = 0;
  int unsigned beat_cnt = 0, job_step = 0;
  longint max_cycles = 2000000;
  // Result-ready and input-stall generators (decided at negedge).
  longint rdy_base = 0;
  int unsigned rdy_kind = 0, rdy_param = 0, rdy_hold = 0, ist_kind = 0, ist_param = 0, ist_hold = 0;
  logic [15:0] rdy_lfsr = 16'hACE1, ist_lfsr = 16'h1D2B;
  int unsigned rst_beat[$], rst_hold[$], ist_step[$], ist_hold_q[$];
  function automatic logic [15:0] lfsr_next(input logic [15:0] s);
    return {s[14:0], s[15] ^ s[13] ^ s[12] ^ s[10]};
  endfunction
  always @(negedge clk) begin
    logic r, s;
    r = 1'b1;
    if (rdy_kind == 1) begin
      rdy_lfsr = lfsr_next(rdy_lfsr);
      r = 32'(rdy_lfsr[7:0]) >= rdy_param;
    end else if (rdy_kind == 2) begin
      r = ((cyc - rdy_base) % longint'(rdy_param)) == 0;
    end
    if (rdy_hold == 0 && res_valid && rst_beat.size() > 0 && beat_cnt == rst_beat[0]) begin
      rdy_hold = rst_hold[0];
      void'(rst_beat.pop_front());
      void'(rst_hold.pop_front());
    end
    if (rdy_hold > 0) begin
      r = 1'b0;
      rdy_hold--;
    end
    res_ready = r;
    s = 1'b0;
    if (ist_kind == 1) begin
      ist_lfsr = lfsr_next(ist_lfsr);
      s = busy && 32'(ist_lfsr[7:0]) < ist_param;
    end
    if (ist_hold == 0 && busy && ist_step.size() > 0 && job_step == ist_step[0]) begin
      ist_hold = ist_hold_q[0];
      void'(ist_step.pop_front());
      void'(ist_hold_q.pop_front());
    end
    if (ist_hold > 0) begin
      s = 1'b1;
      ist_hold--;
    end
    in_stall = s;
  end
  // Monitor: logs every transfer and enabled step, checks pending stability.
  logic                      prev_pending = 1'b0;
  logic [NLANE-1:0]          prev_lv;
  logic [NLANE-1:0][PW-1:0]  prev_d;
  logic [NLANE-1:0][CW-1:0]  prev_m, prev_n;
  logic                      mwait = 1'b0;
  logic [1:0]                mwant = 2'd0;
  always @(negedge clk) begin
    #2;
    if (rst_n) begin
      if (prev_pending && !(res_valid && res_lane_valid == prev_lv && res_data == prev_d &&
                            res_m == prev_m && res_n == prev_n)) begin
        $display("TB ERROR cyc %0d: pending result changed before transfer", cyc);
        $fdisplay(lf, "E %0d pending_result_changed", cyc);
        errors++;
      end
      prev_pending = res_valid && !res_ready;
      prev_lv = res_lane_valid;
      prev_d  = res_data;
      prev_m  = res_m;
      prev_n  = res_n;
      if (res_valid && res_ready) begin
        for (int l = 0; l < NLANE; l++)
          if (res_lane_valid[l])
            $fdisplay(lf, "O %0d %0d %0d %0d %0d %0d %0d %0d", cyc, job_step, l, res_core[l],
                      res_m[l], res_n[l], $signed(res_data[l]), res_final);
        beat_cnt++;
      end
      if (res_valid && !res_ready) $fdisplay(lf, "B %0d", cyc);
      if (in_stall && busy) $fdisplay(lf, "I %0d", cyc);
      if (step_o) begin
        $fdisplay(lf, "S %0d %0d %0d %h", cyc, job_step, phase_o, dbg_mac_fire);
        job_step++;
      end
      if (job_done) $fdisplay(lf, "JD %0d %0d %0d", cyc, perf_cycles, perf_steps);
      if (mwait && mode_rdy && mode_cur == mwant) begin
        $fdisplay(lf, "MY %0d %0d", cyc, mode_cur);
        mwait = 1'b0;
      end
      if (cyc > max_cycles) begin
        $display("TB ERROR: watchdog timeout");
        $fdisplay(lf, "E %0d watchdog", cyc);
        $fclose(lf);
        $fatal(1, "watchdog");
      end
    end
  end
  // Background mode requester: valid stays high until mode_req_ready.
  logic       mreq_pend = 1'b0;
  logic [1:0] mreq_mode = 2'd0;
  always @(negedge clk) begin
    if (mreq_pend) begin
      if (!mode_req_valid) $fdisplay(lf, "MR %0d %0d", cyc, mreq_mode);
      mode_req_mode  = mreq_mode;
      mode_req_valid = 1'b1;
      #4;
      if (mode_req_ready) begin
        $fdisplay(lf, "MA %0d %0d", cyc, mode_req_mode);
        mwant     = mode_req_mode;
        mwait     = 1'b1;
        mreq_pend = 1'b0;
      end
    end else begin
      mode_req_valid = 1'b0;
    end
  end
  // Command driver.
  int fd, op, rc;
  int unsigned f[0:31];
  task automatic rd(input int n);
    for (int i = 0; i < n; i++) begin
      rc = $fscanf(fd, "%d", f[i]);
      if (rc != 1) $fatal(1, "stimulus parse error after opcode %0d", op);
    end
  endtask
  initial begin
    string stim, logp;
    if (!$value$plusargs("stim=%s", stim)) $fatal(1, "+stim=<file> required");
    if (!$value$plusargs("log=%s", logp)) $fatal(1, "+log=<file> required");
    fd = $fopen(stim, "r");
    lf = $fopen(logp, "w");
    if (fd == 0 || lf == 0) $fatal(1, "cannot open stimulus or log");
    $fdisplay(lf, "H configurable=%0d", CONFIGURABLE);
    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    @(negedge clk);
    forever begin
      rc = $fscanf(fd, "%d", op);
      if (rc != 1 || op == 0) break;
      case (op)
        1: begin  // case_begin id
          rd(1);
          while (busy) @(negedge clk);
          beat_cnt = 0;
          rst_beat.delete(); rst_hold.delete(); ist_step.delete(); ist_hold_q.delete();
          rdy_kind = 0; ist_kind = 0; rdy_hold = 0; ist_hold = 0;
          $fdisplay(lf, "C %0d %0d", cyc, f[0]);
        end
        2: begin  // operand write pair
          rd(10);
          while (busy) @(negedge clk);
          a_wr_en = f[0][0]; a_wr_edge = f[1][0]; a_wr_row = 3'(f[2]); a_wr_m = 4'(f[3]);
          a_wr_data = 8'(f[4]);
          b_wr_en = f[5][0]; b_wr_edge = f[6][0]; b_wr_col = 3'(f[7]); b_wr_k = 3'(f[8]);
          b_wr_data = 8'(f[9]);
          @(negedge clk);
          a_wr_en = 1'b0;
          b_wr_en = 1'b0;
        end
        3: begin  // job: mode k_last {v m k n moff noff} x 4
          rd(2 + 6*NCORE);
          cmd_data = '0;
          cmd_data[1:0] = 2'(f[0]);
          cmd_data[2]   = f[1][0];
          for (int q = 0; q < NCORE; q++) begin
            cmd_data[3 + q*CORE_W + F_V]          = f[2+6*q][0];
            cmd_data[3 + q*CORE_W + F_M +: 5]     = 5'(f[3+6*q]);
            cmd_data[3 + q*CORE_W + F_K +: 4]     = 4'(f[4+6*q]);
            cmd_data[3 + q*CORE_W + F_N +: 4]     = 4'(f[5+6*q]);
            cmd_data[3 + q*CORE_W + F_MOFF +: CW] = CW'(f[6+6*q]);
            cmd_data[3 + q*CORE_W + F_NOFF +: CW] = CW'(f[7+6*q]);
          end
          cmd_valid = 1'b1;
          forever begin
            #4;
            if (cmd_ready) begin
              $fdisplay(lf, "JA %0d %0d", cyc, f[0]);
              job_step = 0;
              @(negedge clk);
              break;
            end
            @(negedge clk);
          end
          cmd_valid = 1'b0;
        end
        4: begin  // mode request; the background requester holds it until accepted
          rd(1);
          while (mreq_pend) @(negedge clk);
          mreq_mode = 2'(f[0]);
          mreq_pend = 1'b1;
          @(negedge clk);
        end
        13: while (mreq_pend || mwait) @(negedge clk);
        5: while (busy) @(negedge clk);
        6: begin  // result-ready pattern: kind param seed
          rd(3);
          rdy_kind = f[0]; rdy_param = f[1]; rdy_base = cyc;
          if (f[2] != 0) rdy_lfsr = 16'(f[2]);
        end
        7: begin  // ready low for hold cycles when beat index is presented
          rd(2);
          rst_beat.push_back(f[0]);
          rst_hold.push_back(f[1]);
        end
        8: begin  // input-stall pattern: kind param seed
          rd(3);
          ist_kind = f[0]; ist_param = f[1];
          if (f[2] != 0) ist_lfsr = 16'(f[2]);
        end
        9: begin  // in_stall for hold cycles before job step index
          rd(2);
          ist_step.push_back(f[0]);
          ist_hold_q.push_back(f[1]);
        end
        11: begin
          rd(1);
          $fdisplay(lf, "K %0d %0d", cyc, f[0]);
        end
        12: begin
          rd(1);
          repeat (f[0]) @(negedge clk);
        end
        default: $fatal(1, "unknown opcode %0d", op);
      endcase
    end
    while (busy) @(negedge clk);
    repeat (4) @(negedge clk);
    $fdisplay(lf, "END %0d %0d", cyc, errors);
    $fclose(lf);
    $display("TB finished: %0d cycles, %0d testbench errors", cyc, errors);
    if (errors != 0) $fatal(1, "testbench errors");
    $finish;
  end
endmodule
