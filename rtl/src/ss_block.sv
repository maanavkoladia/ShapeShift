// 4x4 PE block. West/north ports are the block boundary inputs; the fabric
// decides whether they come from a neighbor block or a split-boundary source.
module ss_block
  import ss_pkg::*;
#(
  parameter bit TAG_CHECK = 1'b0
) (
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    step,
  input  logic                    load,
  input  logic [3:0]              row_act,
  input  logic [3:0]              col_act,
  input  logic [3:0][DW-1:0]      w_n,
  output logic [3:0][DW-1:0]      w_s,
  input  logic [3:0]              a_v_w,
  input  logic [3:0][DW-1:0]      a_w,
  input  logic [3:0][TAGW-1:0]    at_w,
  output logic [3:0]              a_v_e,
  output logic [3:0][DW-1:0]      a_e,
  output logic [3:0][TAGW-1:0]    at_e,
  input  logic [3:0]              p_v_n,
  input  logic [3:0][PW-1:0]      p_n,
  input  logic [3:0][TAGW-1:0]    pt_n,
  output logic [3:0]              p_v_s,
  output logic [3:0][PW-1:0]      p_s,
  output logic [3:0][TAGW-1:0]    pt_s,
  output logic [3:0]              p_v_sx,
  output logic [3:0][PW-1:0]      p_sx,
  output logic [3:0][TAGW-1:0]    pt_sx,
  output logic [15:0]             mac_fire
);
  logic [3:0][3:0]           a_v_q, p_v_q, p_v_nx;
  logic [3:0][3:0][DW-1:0]   w_qd, a_q;
  logic [3:0][3:0][PW-1:0]   p_q, p_nx;
  logic [3:0][3:0][TAGW-1:0] a_tag_q, p_tag_q;
  for (genvar r = 0; r < 4; r++) begin : g_r
    for (genvar c = 0; c < 4; c++) begin : g_c
      logic            a_v_in, p_v_in;
      logic [DW-1:0]   w_in, a_in;
      logic [PW-1:0]   p_in;
      logic [TAGW-1:0] a_tag_in, p_tag_in;
      if (c == 0) begin : g_west
        assign a_v_in   = a_v_w[r];
        assign a_in     = a_w[r];
        assign a_tag_in = at_w[r];
      end else begin : g_inner_a
        assign a_v_in   = a_v_q[r][c-1];
        assign a_in     = a_q[r][c-1];
        assign a_tag_in = a_tag_q[r][c-1];
      end
      if (r == 0) begin : g_north
        assign w_in     = w_n[c];
        assign p_v_in   = p_v_n[c];
        assign p_in     = p_n[c];
        assign p_tag_in = pt_n[c];
      end else begin : g_inner_p
        assign w_in     = w_qd[r-1][c];
        assign p_v_in   = p_v_q[r-1][c];
        assign p_in     = p_q[r-1][c];
        assign p_tag_in = p_tag_q[r-1][c];
      end
      ss_pe #(.TAG_CHECK(TAG_CHECK)) u_pe (
        .clk, .rst_n, .step, .load,
        .row_act(row_act[r]), .col_act(col_act[c]),
        .w_in, .w_q(w_qd[r][c]),
        .a_v_in, .a_in, .a_tag_in,
        .a_v_q(a_v_q[r][c]), .a_q(a_q[r][c]), .a_tag_q(a_tag_q[r][c]),
        .p_v_in, .p_in, .p_tag_in,
        .p_v_q(p_v_q[r][c]), .p_q(p_q[r][c]), .p_tag_q(p_tag_q[r][c]),
        .p_v_nx(p_v_nx[r][c]), .p_nx(p_nx[r][c]),
        .mac_fire(mac_fire[r*4+c])
      );
    end
  end
  for (genvar i = 0; i < 4; i++) begin : g_edge
    assign w_s[i]    = w_qd[3][i];
    assign a_v_e[i]  = a_v_q[i][3];
    assign a_e[i]    = a_q[i][3];
    assign at_e[i]   = a_tag_q[i][3];
    assign p_v_s[i]  = p_v_q[3][i];
    assign p_s[i]    = p_q[3][i];
    assign pt_s[i]   = p_tag_q[3][i];
    assign p_v_sx[i] = p_v_nx[3][i];
    assign p_sx[i]   = p_nx[3][i];
    // Tag of the token being written into the bottom row this step.
    assign pt_sx[i]  = p_tag_q[2][i];
  end
endmodule
