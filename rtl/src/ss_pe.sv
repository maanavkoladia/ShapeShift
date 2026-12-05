// Weight-stationary PE. All state advances only on the shared step enable.
// LOAD steps shift the weight chain and flush token valids; EXEC steps move
// the activation right and the partial sum down by one registered hop.
module ss_pe
  import ss_pkg::*;
#(
  parameter bit TAG_CHECK = 1'b0
) (
  input  logic                   clk,
  input  logic                   rst_n,
  input  logic                   step,
  input  logic                   load,
  input  logic                   row_act,   // local row < K: perform MAC
  input  logic                   col_act,   // local col < N: checker only
  input  logic [DW-1:0]          w_in,
  output logic [DW-1:0]          w_q,
  input  logic                   a_v_in,
  input  logic [DW-1:0]          a_in,
  input  logic [TAGW-1:0]        a_tag_in,
  output logic                   a_v_q,
  output logic [DW-1:0]          a_q,
  output logic [TAGW-1:0]        a_tag_q,
  input  logic                   p_v_in,
  input  logic [PW-1:0]          p_in,
  input  logic [TAGW-1:0]        p_tag_in,
  output logic                   p_v_q,
  output logic [PW-1:0]          p_q,
  output logic [TAGW-1:0]        p_tag_q,
  output logic                   p_v_nx,
  output logic [PW-1:0]          p_nx,
  output logic                   mac_fire
);
  // Signed INT8 x INT8 product, sign-extended into the INT32 accumulator.
  logic signed [2*DW-1:0] prod;
  logic signed [PW-1:0]   sum;
  assign prod     = $signed(a_in) * $signed(w_q);
  assign sum      = $signed(p_in) + PW'(prod);
  assign p_nx     = row_act ? $unsigned(sum) : p_in;
  assign p_v_nx   = p_v_in;
  // LOAD steps see stale tokens from the previous job; they never accumulate.
  assign mac_fire = !load & row_act & a_v_in & p_v_in;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      a_v_q <= 1'b0;
      p_v_q <= 1'b0;
    end else if (step) begin
      a_v_q <= load ? 1'b0 : a_v_in;
      p_v_q <= load ? 1'b0 : p_v_nx;
    end
  end
  always_ff @(posedge clk) begin
    if (step && load) w_q <= w_in;
    if (step && !load) begin
      a_q <= a_in;
      p_q <= p_nx;
    end
  end
  if (TAG_CHECK) begin : g_tag
    always_ff @(posedge clk) begin
      if (step && !load) begin
        a_tag_q <= a_tag_in;
        p_tag_q <= p_tag_in;
      end
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk) begin
      if (rst_n && step && !load && row_act && col_act) begin
        if (a_v_in != p_v_in)
          $error("ss_pe %m: activation/psum validity mismatch");
        else if (a_v_in && a_tag_in != p_tag_in)
          $error("ss_pe %m: tag mismatch a=%0d p=%0d", a_tag_in, p_tag_in);
      end
    end
`endif
  end else begin : g_no_tag
    assign a_tag_q = '0;
    assign p_tag_q = '0;
  end
endmodule
