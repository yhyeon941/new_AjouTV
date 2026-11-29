`timescale 1ns / 1ps

module qkv_transform (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire     [255:0]   x,
    output reg      [255:0]   q,
    output reg      [255:0]   k,
    output reg      [255:0]   v,
    output reg                done
);

    // 가중치 불러오기
    reg [15:0] weights_rom [0:47];

    reg signed [15:0] w_q [0:3][0:3];
    reg signed [15:0] w_k [0:3][0:3];
    reg signed [15:0] w_v [0:3][0:3];

    integer i, j;

    initial begin
        // ModelSim용
        $readmemh("../mem/weights.mem", weights_rom);

        // Vivado용 
        // $readmemh("weights.mem", weights_rom);

        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                w_q[i][j] = weights_rom[(i*4) + j];
                w_k[i][j] = weights_rom[16 + (i*4) + j];
                w_v[i][j] = weights_rom[32 + (i*4) + j];
            end
        end
    end

    // FSM
    localparam [2:0] IDLE     = 3'd0,
                     MUL      = 3'd1,
                     PAIR_SUM = 3'd2,
                     WRITE    = 3'd3,
                     DONE     = 3'd4;

    reg [2:0] state;
    reg [1:0] row_idx;
    reg [1:0] col_idx;

    // Pipeline Registers

    // Q/K/V 각각 4개의 32비트 곱셈 결과
    reg signed [31:0] mul_q_reg [0:3];
    reg signed [31:0] mul_k_reg [0:3];
    reg signed [31:0] mul_v_reg [0:3];

    // 부분합 33비트 
    reg signed [32:0] sum_q01_reg;
    reg signed [32:0] sum_q23_reg;

    reg signed [32:0] sum_k01_reg;
    reg signed [32:0] sum_k23_reg;

    reg signed [32:0] sum_v01_reg;
    reg signed [32:0] sum_v23_reg;

    // 최종합 34비트 
    wire signed [33:0] mac_q_elem;
    wire signed [33:0] mac_k_elem;
    wire signed [33:0] mac_v_elem;

    assign mac_q_elem =
        $signed({sum_q01_reg[32], sum_q01_reg}) +
        $signed({sum_q23_reg[32], sum_q23_reg});

    assign mac_k_elem =
        $signed({sum_k01_reg[32], sum_k01_reg}) +
        $signed({sum_k23_reg[32], sum_k23_reg});

    assign mac_v_elem =
        $signed({sum_v01_reg[32], sum_v01_reg}) +
        $signed({sum_v23_reg[32], sum_v23_reg});

    // Pipeline Datapath
    always @(posedge clk) begin
        if (rst_n) begin
            case (state)
                MUL: begin : multiply_elements
                    integer d;

                    for (d = 0; d < 4; d = d + 1) begin
                        mul_q_reg[d] <=
                            $signed(x[(row_idx*4+d)*16 +: 16]) *
                            $signed(w_q[d][col_idx]);

                        mul_k_reg[d] <=
                            $signed(x[(row_idx*4+d)*16 +: 16]) *
                            $signed(w_k[d][col_idx]);

                        mul_v_reg[d] <=
                            $signed(x[(row_idx*4+d)*16 +: 16]) *
                            $signed(w_v[d][col_idx]);
                    end
                end

                PAIR_SUM: begin
                    sum_q01_reg <=
                        $signed({mul_q_reg[0][31], mul_q_reg[0]}) +
                        $signed({mul_q_reg[1][31], mul_q_reg[1]});

                    sum_q23_reg <=
                        $signed({mul_q_reg[2][31], mul_q_reg[2]}) +
                        $signed({mul_q_reg[3][31], mul_q_reg[3]});

                    sum_k01_reg <=
                        $signed({mul_k_reg[0][31], mul_k_reg[0]}) +
                        $signed({mul_k_reg[1][31], mul_k_reg[1]});

                    sum_k23_reg <=
                        $signed({mul_k_reg[2][31], mul_k_reg[2]}) +
                        $signed({mul_k_reg[3][31], mul_k_reg[3]});

                    sum_v01_reg <=
                        $signed({mul_v_reg[0][31], mul_v_reg[0]}) +
                        $signed({mul_v_reg[1][31], mul_v_reg[1]});

                    sum_v23_reg <=
                        $signed({mul_v_reg[2][31], mul_v_reg[2]}) +
                        $signed({mul_v_reg[3][31], mul_v_reg[3]});
                end

                default: begin
                    // 중간 결과 유지
                end
            endcase
        end
    end

    // FSM and Output Control
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin : reset_outputs
            integer r, c;

            state   <= IDLE;
            row_idx <= 2'd0;
            col_idx <= 2'd0;
            done    <= 1'b0;

            // Q/K/V 출력 행렬의 16개 원소 전체 초기화
            for (r = 0; r < 4; r = r + 1) begin
                for (c = 0; c < 4; c = c + 1) begin
                    q[(r*4+c)*16 +: 16] <= 16'd0;
                    k[(r*4+c)*16 +: 16] <= 16'd0;
                    v[(r*4+c)*16 +: 16] <= 16'd0;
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
                    // 기존 Q8.8 슬라이싱 유지
                    q[(row_idx*4+col_idx)*16 +: 16] <= mac_q_elem[23:8];
                    k[(row_idx*4+col_idx)*16 +: 16] <= mac_k_elem[23:8];
                    v[(row_idx*4+col_idx)*16 +: 16] <= mac_v_elem[23:8];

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