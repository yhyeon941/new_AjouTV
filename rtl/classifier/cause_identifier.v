`timescale 1ns / 1ps

module cause_identifier (
    input  wire         clk,
    input  wire         rst_n,
    input  wire [255:0] attn_weight,
    output wire [71:0]  col_sum,
    output reg  [1:0]   cause_index
);

    reg signed [15:0] attn_weight_array [0:3][0:3];
    reg        [17:0] col_sum_array     [0:3];

    // 열 0을 최하위 18비트에 배치한다.
    assign col_sum = {
        col_sum_array[3], col_sum_array[2],
        col_sum_array[1], col_sum_array[0]
    };

    // 1. Stage 1: Column Sum
    reg [16:0] sum01 [0:3];
    reg [16:0] sum23 [0:3];
    reg [17:0] next_col_sum [0:3];

    always @* begin : column_sum
        integer i, j;

        // [0][0]부터 버스의 하위 비트를 16비트씩 읽는다.
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                attn_weight_array[i][j] =
                    attn_weight[(i*4 + j)*16 +: 16];
            end
        end

        // 각 열의 네 항을 두 개씩 묶어 더한 뒤 부분합을 더한다.
        for (j = 0; j < 4; j = j + 1) begin
            sum01[j] =
                {1'b0, attn_weight_array[0][j]} +
                {1'b0, attn_weight_array[1][j]};

            sum23[j] =
                {1'b0, attn_weight_array[2][j]} +
                {1'b0, attn_weight_array[3][j]};

            next_col_sum[j] =
                {1'b0, sum01[j]} +
                {1'b0, sum23[j]};
        end
    end

    // 2. Stage 2: Maximum Finder
    // 두 쌍에서 각각 최댓값을 고른 뒤 비교한다. 동점이면 작은 인덱스 우선.
    reg [17:0] max01_val;
    reg [17:0] max23_val;
    reg [1:0]  max01_idx;
    reg [1:0]  max23_idx;
    reg [1:0]  next_cause_index;

    always @* begin
        if (col_sum_array[0] >= col_sum_array[1]) begin
            max01_val = col_sum_array[0];
            max01_idx = 2'd0;
        end else begin
            max01_val = col_sum_array[1];
            max01_idx = 2'd1;
        end

        if (col_sum_array[2] >= col_sum_array[3]) begin
            max23_val = col_sum_array[2];
            max23_idx = 2'd2;
        end else begin
            max23_val = col_sum_array[3];
            max23_idx = 2'd3;
        end

        if (max01_val >= max23_val) begin
            next_cause_index = max01_idx;
        end else begin
            next_cause_index = max23_idx;
        end
    end

    // 3. Pipeline Registers
    always @(posedge clk or negedge rst_n) begin : pipeline_registers
        integer j;

        if (!rst_n) begin
            cause_index <= 2'd0;

            for (j = 0; j < 4; j = j + 1) begin
                col_sum_array[j] <= 18'd0;
            end
        end else begin
            for (j = 0; j < 4; j = j + 1) begin
                col_sum_array[j] <= next_col_sum[j];
            end

            // 이전 클럭에서 저장한 열 합계의 비교 결과를 저장한다.
            cause_index <= next_cause_index;
        end
    end

endmodule