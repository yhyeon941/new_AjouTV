`timescale 1ns / 1ps

module score_compute (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                start,
    input  wire        [255:0] q,
    input  wire        [255:0] k,
    output reg  signed [255:0] attn_weight,
    output reg                 done
);

    localparam [2:0] IDLE     = 3'd0,
                     MUL      = 3'd1,
                     SUM      = 3'd2,
                     WRITE_S  = 3'd3,
                     ROW_FIN  = 3'd4,
                     DONE     = 3'd5;

    reg [2:0] state;

    reg [1:0] row_idx;
    reg [1:0] col_idx;

    reg signed [31:0] mul0_reg;
    reg signed [31:0] mul1_reg;
    reg signed [31:0] mul2_reg;
    reg signed [31:0] mul3_reg;

    reg signed [32:0] sum01_reg;
    reg signed [32:0] sum23_reg;

    reg signed [15:0] s_row [0:3];

    // +256 : round before >>> 9
    wire signed [33:0] s_round =
        $signed({sum01_reg[32], sum01_reg}) +
        $signed({sum23_reg[32], sum23_reg}) + 34'sd256;

    wire signed [17:0] s_total =
        $signed({{2{s_row[0][15]}}, s_row[0]}) +
        $signed({{2{s_row[1][15]}}, s_row[1]}) +
        $signed({{2{s_row[2][15]}}, s_row[2]}) +
        $signed({{2{s_row[3][15]}}, s_row[3]});
    wire signed [17:0] s_total_r = s_total + 18'sd2;
    wire signed [15:0] s_mean    = s_total_r[17:2];

    always @(posedge clk) begin
        if (rst_n) begin
            case (state)
                MUL: begin
                    mul0_reg <=
                        $signed(q[(row_idx*4+0)*16 +: 16]) *
                        $signed(k[(col_idx*4+0)*16 +: 16]);

                    mul1_reg <=
                        $signed(q[(row_idx*4+1)*16 +: 16]) *
                        $signed(k[(col_idx*4+1)*16 +: 16]);

                    mul2_reg <=
                        $signed(q[(row_idx*4+2)*16 +: 16]) *
                        $signed(k[(col_idx*4+2)*16 +: 16]);

                    mul3_reg <=
                        $signed(q[(row_idx*4+3)*16 +: 16]) *
                        $signed(k[(col_idx*4+3)*16 +: 16]);
                end

                SUM: begin
                    sum01_reg <=
                        $signed({mul0_reg[31], mul0_reg}) +
                        $signed({mul1_reg[31], mul1_reg});

                    sum23_reg <=
                        $signed({mul2_reg[31], mul2_reg}) +
                        $signed({mul3_reg[31], mul3_reg});
                end

                default: begin
                end
            endcase
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin : reset_outputs
            integer i, j;

            state   <= IDLE;
            row_idx <= 2'd0;
            col_idx <= 2'd0;
            done    <= 1'b0;

            for (i = 0; i < 4; i = i + 1) begin
                s_row[i] <= 16'sd0;
                for (j = 0; j < 4; j = j + 1) begin
                    attn_weight[(i*4+j)*16 +: 16] <= 16'd0;
                end
            end

        end else begin
            done <= 1'b0;

            case (state)

                IDLE: begin
                    row_idx <= 2'd0;
                    col_idx <= 2'd0;

                    if (start)
                        state <= MUL;
                end

                MUL: begin
                    state <= SUM;
                end

                SUM: begin
                    state <= WRITE_S;
                end

                WRITE_S: begin
                    s_row[col_idx] <= s_round[24:9];

                    if (col_idx == 2'd3) begin
                        col_idx <= 2'd0;
                        state   <= ROW_FIN;
                    end else begin
                        col_idx <= col_idx + 2'd1;
                        state   <= MUL;
                    end
                end

                ROW_FIN: begin : write_row
                    integer j;

                    for (j = 0; j < 4; j = j + 1) begin
                        // 16'sh0040 : 0.25
                        attn_weight[(row_idx*4+j)*16 +: 16] <=
                            16'sh0040 + (s_row[j] - s_mean);
                    end

                    if (row_idx == 2'd3) begin
                        state <= DONE;
                    end else begin
                        row_idx <= row_idx + 2'd1;
                        state   <= MUL;
                    end
                end

                DONE: begin
                    done  <= 1'b1;
                    state <= IDLE;
                end

                default: begin
                    state <= IDLE;
                end

            endcase
        end
    end

endmodule