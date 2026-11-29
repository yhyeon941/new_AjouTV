`timescale 1ns / 1ps

module softmax_lut (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                start,
    input  wire signed [255:0] score,
    output reg  signed [255:0] attn_weight,
    output reg                 done
);

    // FSM
    localparam [2:0] IDLE      = 3'd0,
                     FIND_MAX  = 3'd1,
                     EXP_INDEX = 3'd2,
                     EXP_READ  = 3'd3,
                     EXP_ACC   = 3'd4,
                     CALC_INV  = 3'd5,
                     CALC_MUL  = 3'd6,
                     DONE      = 3'd7;

    reg [2:0] state;

    reg [2:0] row_idx;
    reg [2:0] col_idx;

    // ROM

    // EXP ROM
    reg [15:0] exp_rom [0:255];

    initial begin
        // ModelSim 용
        $readmemh("../mem/softmax_exp_rom.mem", exp_rom);

        // Vivado 용
        // $readmemh("softmax_exp_rom.mem", exp_rom);
    end

    // Inverse ROM
    reg [15:0] inv_rom [0:1024];

    initial begin
        // ModelSim 용
        $readmemh("../mem/softmax_inv_rom.mem", inv_rom);

        // Vivado 용
        // $readmemh("softmax_inv_rom.mem", inv_rom);
    end

    // Max 찾기
    reg signed [15:0] next_max_score [0:3];
    reg signed [15:0] max_score_reg  [0:3];

    always @* begin : find_row_max
        integer i, j;

        for (i = 0; i < 4; i = i + 1) begin
            next_max_score[i] = $signed(score[(i*4+0)*16 +: 16]);

            for (j = 1; j < 4; j = j + 1) begin
                if ($signed(score[(i*4+j)*16 +: 16]) > next_max_score[i])
                    next_max_score[i] = $signed(score[(i*4+j)*16 +: 16]);
            end
        end
    end

    // EXP Pipeline Registers

    // 각 행의 EXP 합계
    reg [17:0] exp_sum [0:3];

    // 각 원소의 EXP 값
    reg [15:0] exp_buffer [0:3][0:3];

    // ROM Index
    wire signed [15:0] shifted_score;
    reg         [15:0] abs_score;
    reg         [7:0]  exp_rom_index;
    reg         [7:0]  exp_index_reg;

    // ROM Data
    reg [15:0] exp_val_reg;

    localparam integer SLICE_START = 3;

    assign shifted_score =
        $signed(score[(row_idx*4+col_idx)*16 +: 16]) -
        max_score_reg[row_idx];

    // EXP 인덱스 계산
    always @* begin
        abs_score = $unsigned(-shifted_score);

        if (shifted_score < -($signed(16'd255) << SLICE_START)) begin
            exp_rom_index = 8'd0;
        end else begin
            exp_rom_index = 8'd255 - (abs_score >> SLICE_START);
        end
    end

    // Inverse ROM & Multiplication
    wire [10:0] inv_rom_index;
    reg  [15:0] current_inv_val;

    assign inv_rom_index = exp_sum[row_idx][10:0];

    wire [31:0] mul_full;

    assign mul_full =
        exp_buffer[row_idx][col_idx] * current_inv_val;

    // EXP Pipeline Datapath
    always @(posedge clk) begin
        if (rst_n) begin
            case (state)

                // EXP 주소 저장
                EXP_INDEX: begin
                    exp_index_reg <= exp_rom_index;
                end

                // EXP ROM 데이터 저장
                EXP_READ: begin
                    exp_val_reg <= exp_rom[exp_index_reg];
                end

                default: begin
                    // 레지스터 값 유지
                end

            endcase
        end
    end

    // FSM & Output Registers
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin : reset_outputs
            integer i, j;

            state   <= IDLE;
            row_idx <= 3'd0;
            col_idx <= 3'd0;
            done    <= 1'b0;

            current_inv_val <= 16'd0;

            for (i = 0; i < 4; i = i + 1) begin
                max_score_reg[i] <= 16'd0;
                exp_sum[i]       <= 18'd0;

                for (j = 0; j < 4; j = j + 1) begin
                    attn_weight[(i*4+j)*16 +: 16] <= 16'd0;
                    exp_buffer[i][j]              <= 16'd0;
                end
            end

        end else begin
            done <= 1'b0;

            case (state)

                IDLE: begin
                    if (start) begin : start_operation
                        integer i;

                        row_idx <= 3'd0;
                        col_idx <= 3'd0;

                        // 각 행의 합 초기화
                        for (i = 0; i < 4; i = i + 1) begin
                            exp_sum[i] <= 18'd0;
                        end

                        state <= FIND_MAX;
                    end
                end

                // 각 행의 최댓값 저장
                FIND_MAX: begin : store_row_max
                    integer i;

                    for (i = 0; i < 4; i = i + 1) begin
                        max_score_reg[i] <= next_max_score[i];
                    end

                    row_idx <= 3'd0;
                    col_idx <= 3'd0;
                    state   <= EXP_INDEX;
                end

                // exp_index_reg, exp_val_reg 저장
                EXP_INDEX: begin
                    state <= EXP_READ;
                end
                EXP_READ: begin
                    state <= EXP_ACC;
                end

                // EXP 저장 및 행별 합
                EXP_ACC: begin
                    exp_buffer[row_idx][col_idx] <= exp_val_reg;
                    exp_sum[row_idx] <= exp_sum[row_idx] + exp_val_reg;

                    if (col_idx == 3'd3) begin
                        col_idx <= 3'd0;

                        if (row_idx == 3'd3) begin
                            row_idx <= 3'd0;
                            state   <= CALC_INV;
                        end else begin
                            row_idx <= row_idx + 3'd1;
                            state   <= EXP_INDEX;
                        end
                    end else begin
                        col_idx <= col_idx + 3'd1;
                        state   <= EXP_INDEX;
                    end
                end

                // 행별 역수 ROM 읽기
                CALC_INV: begin
                    current_inv_val <= inv_rom[inv_rom_index];

                    col_idx <= 3'd0;
                    state   <= CALC_MUL;
                end

                // EXP * Inverse
                CALC_MUL: begin
                    // Q8.8 * Q8.8 = Q16.16, 결과 [23:8] 선택
                    attn_weight[(row_idx*4+col_idx)*16 +: 16] <=
                        mul_full[23:8];

                    if (col_idx == 3'd3) begin
                        if (row_idx == 3'd3) begin
                            state <= DONE;
                        end else begin
                            row_idx <= row_idx + 3'd1;
                            state   <= CALC_INV;
                        end
                    end else begin
                        col_idx <= col_idx + 3'd1;
                    end
                end

                // 완료 펄스 1클럭 발생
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