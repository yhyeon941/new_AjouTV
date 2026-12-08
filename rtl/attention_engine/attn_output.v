`timescale 1ns / 1ps

module attn_output (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                start,
    input  wire signed [255:0] attn_weight,
    input  wire        [255:0] v,
    output reg         [255:0] attn_out,
    output reg                 done
);
    
    localparam [2:0] IDLE     = 3'd0,
                     MUL      = 3'd1,
                     PAIR_SUM = 3'd2,
                     WRITE    = 3'd3,
                     DONE     = 3'd4;

    reg [2:0] state;
    reg [1:0] row_idx;
    reg [1:0] col_idx;

    reg signed [31:0] mul0_reg;
    reg signed [31:0] mul1_reg;
    reg signed [31:0] mul2_reg;
    reg signed [31:0] mul3_reg;

    reg signed [32:0] sum01_reg;
    reg signed [32:0] sum23_reg;

    wire signed [33:0] mac_val;
    assign mac_val =
        $signed({sum01_reg[32], sum01_reg}) +
        $signed({sum23_reg[32], sum23_reg});

    wire signed [33:0] mac_val_r = mac_val + 34'sd128;

    always @(posedge clk) begin
        if (rst_n) begin
            case (state)
                MUL: begin
                    mul0_reg <=
                        $signed(attn_weight[(4*row_idx + 0)*16 +: 16]) *
                        $signed(v[(4*0 + col_idx)*16 +: 16]);

                    mul1_reg <=
                        $signed(attn_weight[(4*row_idx + 1)*16 +: 16]) *
                        $signed(v[(4 * 1 + col_idx) * 16 +:16]);

                    mul2_reg <=
                        $signed(attn_weight[(4 * row_idx + 2) * 16 +: 16]) *
                        $signed(v[(4 * 2 + col_idx) * 16 +: 16]);

                    mul3_reg <=
                        $signed(attn_weight[(4 * row_idx + 3) * 16 +: 16]) *
                        $signed(v[(4 * 3 + col_idx) * 16 +: 16]);
                end

                PAIR_SUM: begin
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

    // FSM 및 출력 제어
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin : reset_outputs
            integer i;
            integer j;

            state   <= IDLE;
            row_idx <= 2'd0;
            col_idx <= 2'd0;
            done    <= 1'b0;

            for (i = 0; i < 4; i = i + 1) begin
                for (j = 0; j < 4; j = j + 1) begin
                    attn_out[(4 * i + j) * 16 +: 16] <= 16'd0;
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
                    state <= PAIR_SUM;
                end

                PAIR_SUM: begin
                    state <= WRITE;
                end

                WRITE: begin
                    attn_out[(4 * row_idx + col_idx) * 16 +: 16] <= mac_val_r[23:8];

                    if (col_idx == 2'd3) begin
                        col_idx <= 2'd0;
                        if (row_idx == 2'd3) begin
                            state <= DONE;
                        end else begin
                            row_idx <= row_idx + 2'd1;
                            state <= MUL;
                        end
                    end else begin
                        col_idx <= col_idx + 2'd1;
                        state <= MUL;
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