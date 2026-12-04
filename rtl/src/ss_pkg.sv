// ShapeShift prototype constants and command layout. See rtl/README.md.
package ss_pkg;
  localparam int DW     = 8;   // signed INT8 activations and weights
  localparam int PW     = 32;  // signed partial sums
  localparam int CW     = 16;  // output coordinate width
  localparam int TAGW   = 6;   // simulation-only M-row tag width
  localparam int NCORE  = 4;
  localparam int NLANE  = 16;  // result lanes: 8 for physical row 3, 8 for row 7
  localparam int CNTW   = 6;

  localparam logic [1:0] MODE_COMBINED = 2'd0;
  localparam logic [1:0] MODE_ROW      = 2'd1;
  localparam logic [1:0] MODE_COL      = 2'd2;
  localparam logic [1:0] MODE_FOUR     = 2'd3;

  // Per-core descriptor, LSB first.
  localparam int F_NOFF  = 0;   // [15:0]  output N offset
  localparam int F_MOFF  = 16;  // [31:16] output M offset
  localparam int F_N     = 32;  // [35:32] active N columns, 1..C
  localparam int F_K     = 36;  // [39:36] active K rows, 1..R
  localparam int F_M     = 40;  // [44:40] M rows in the wave, 1..16 or 1..8
  localparam int F_V     = 45;  // [45]    core valid
  localparam int CORE_W  = 46;
  // Command: [1:0] mode, [2] k_last, core q at [3 + q*CORE_W +: CORE_W].
  localparam int CMD_W   = 3 + NCORE * CORE_W;

  localparam logic [1:0] S_IDLE = 2'd0;
  localparam logic [1:0] S_LOAD = 2'd1;
  localparam logic [1:0] S_EXEC = 2'd2;

  // Logical core that owns 4x4 block (br, bc): four-way {br,bc}, row br,
  // column bc, combined 0.
  function automatic logic [1:0] core_of(input logic row_split, input logic col_split,
                                         input logic br, input logic bc);
    core_of = {row_split & col_split & br, col_split ? bc : (row_split & br)};
  endfunction
endpackage
