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
    
    // FSM: 각 출력 원소를 3클럭에 걸쳐 계산, 4x4 전체 처리 48클럭
    localparam [2:0] IDLE     = 3'd0,
                     MUL      = 3'd1,
                     PAIR_SUM = 3'd2,
                     WRITE    = 3'd3,
                     DONE     = 3'd4;

    reg [2:0] state;
    reg [1:0] row_idx;
    reg [1:0] col_idx;

    // 16x16 signed multiplication을 위한 레지스터(32bit)
    reg signed [31:0] mul0_reg;
    reg signed [31:0] mul1_reg;
    reg signed [31:0] mul2_reg;
    reg signed [31:0] mul3_reg;

    // 2개의 곱셈 결과 합산을 위한 레지스터(33bit)
    reg signed [32:0] sum01_reg;
    reg signed [32:0] sum23_reg;

    // 4개 곱셈 결과의 최종 합산을 위한 레지스터(34bit)
    wire signed [33:0] mac_val;
    assign mac_val =
        $signed({sum01_reg[32], sum01_reg}) +
        $signed({sum23_reg[32], sum23_reg});

    // 각 행렬의 원소는 [row][col] = [(4 * row + col) * 16 +: 16]로 접근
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
                    // 중간 결과 유지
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
                    // 기존 Golden Model의 비트 슬라이싱 유지
                    attn_out[(4 * row_idx + col_idx) * 16 +: 16] <= mac_val[23:8];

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
