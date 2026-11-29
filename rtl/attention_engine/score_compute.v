`timescale 1ns / 1ps

module score_compute (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                start,
    input  wire        [255:0] q,
    input  wire        [255:0] k,
    output reg  signed [255:0] score,
    output reg                 done
);

    // FSM 정의
    localparam [2:0] IDLE     = 3'd0,
                     MUL      = 3'd1,
                     PAIR_SUM = 3'd2,
                     WRITE    = 3'd3,
                     DONE     = 3'd4;

    reg [2:0] state;

    reg [1:0] row_idx;
    reg [1:0] col_idx;

    // Pipeline 연산 레지스터

    // 16x16 signed multiplication -> 32 bits
    reg signed [31:0] mul0_reg;
    reg signed [31:0] mul1_reg;
    reg signed [31:0] mul2_reg;
    reg signed [31:0] mul3_reg;

    // 2개씩 합산 (33 bits)
    reg signed [32:0] sum01_reg;
    reg signed [32:0] sum23_reg;

    // 최종 합산 및 스케일링(34 bits)
    wire signed [33:0] mac_val;
    wire signed [33:0] shifted_mac;

    assign mac_val =
        $signed({sum01_reg[32], sum01_reg}) +
        $signed({sum23_reg[32], sum23_reg});

    // Scaled Dot-Product: sqrt(4) = 2 shift 구현
    assign shifted_mac = mac_val >>> 1;

    // Pipeline
    always @(posedge clk) begin
        if (rst_n) begin
            case (state)

                // Q의 row_idx행과 K의 col_idx행 내적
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

                // 32비트 곱셈 결과를 33비트로 부호 확장 후 합산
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

    // FSM 및 Score 출력 제어
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin : reset_outputs
            integer i, j;

            state   <= IDLE;
            row_idx <= 2'd0;
            col_idx <= 2'd0;
            done    <= 1'b0;

            // 출력 행렬 초기화
            for (i = 0; i < 4; i = i + 1) begin
                for (j = 0; j < 4; j = j + 1) begin
                    score[(i*4+j)*16 +: 16] <= 16'd0;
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
                    // 스케일링 후 원본과 동일하게 Q8.8
                    score[(row_idx*4+col_idx)*16 +: 16] <=
                        shifted_mac[23:8];

                    if (col_idx == 2'd3) begin
                        col_idx <= 2'd0;

                        if (row_idx == 2'd3) begin
                            state <= DONE;
                        end else begin
                            row_idx <= row_idx + 2'd1;
                            state   <= MUL;
                        end
                    end else begin
                        col_idx <= col_idx + 2'd1;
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