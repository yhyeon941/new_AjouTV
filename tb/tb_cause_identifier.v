`timescale 1ns / 1ps

module tb_cause_identifier;

    // 1. 입출력 신호
    reg clk;
    reg rst_n;

    reg signed [15:0] attn_weight [0:3][0:3];
    wire       [17:0] col_sum     [0:3];
    wire       [1:0]  cause_index;

    wire [255:0] attn_weight_bus;
    wire [71:0]  col_sum_bus;

    integer errors;

    // [0][0]이 최하위 16비트에 오도록 배열을 이어 붙인다.
    assign attn_weight_bus = {
        attn_weight[3][3], attn_weight[3][2],
        attn_weight[3][1], attn_weight[3][0],
        attn_weight[2][3], attn_weight[2][2],
        attn_weight[2][1], attn_weight[2][0],
        attn_weight[1][3], attn_weight[1][2],
        attn_weight[1][1], attn_weight[1][0],
        attn_weight[0][3], attn_weight[0][2],
        attn_weight[0][1], attn_weight[0][0]
    };

    // 최하위 18비트부터 각 열의 합계를 배열에 연결한다.
    genvar col;
    generate
        for (col = 0; col < 4; col = col + 1) begin : unpack_col_sum
            assign col_sum[col] = col_sum_bus[col*18 +: 18];
        end
    endgenerate

    // 2. DUT
    cause_identifier dut (
        .clk(clk),
        .rst_n(rst_n),
        .attn_weight(attn_weight_bus),
        .col_sum(col_sum_bus),
        .cause_index(cause_index)
    );

    // 100MHz Clock
    always #5 clk = ~clk;

    // 3. 자동 검증 Task
    // Clock 1: col_sum 갱신
    // Clock 2: cause_index 갱신
    task automatic check_case;
        input [8*64-1:0] test_name;
        input [17:0] exp0;
        input [17:0] exp1;
        input [17:0] exp2;
        input [17:0] exp3;
        input [1:0]  exp_idx;

        integer mism;

        begin
            mism = 0;

            repeat (2) @(posedge clk);
            #1;

            $display("========================================");
            $display("%0s", test_name);

            if (col_sum[0] !== exp0) begin
                $display("[FAIL] col_sum[0] = %0d, expected = %0d",
                         col_sum[0], exp0);
                mism = mism + 1;
            end

            if (col_sum[1] !== exp1) begin
                $display("[FAIL] col_sum[1] = %0d, expected = %0d",
                         col_sum[1], exp1);
                mism = mism + 1;
            end

            if (col_sum[2] !== exp2) begin
                $display("[FAIL] col_sum[2] = %0d, expected = %0d",
                         col_sum[2], exp2);
                mism = mism + 1;
            end

            if (col_sum[3] !== exp3) begin
                $display("[FAIL] col_sum[3] = %0d, expected = %0d",
                         col_sum[3], exp3);
                mism = mism + 1;
            end

            if (cause_index !== exp_idx) begin
                $display("[FAIL] cause_index = %0d, expected = %0d",
                         cause_index, exp_idx);
                mism = mism + 1;
            end

            $display("Column Sum = [%0d, %0d, %0d, %0d]",
                     col_sum[0], col_sum[1], col_sum[2], col_sum[3]);

            $display("Cause Index = %0d", cause_index);

            if (mism == 0)
                $display("[PASS] %0s", test_name);
            else
                $display("[FAIL] %0s (%0d mismatches)", test_name, mism);

            errors = errors + mism;

            $display("========================================");
        end
    endtask

    // 4. Test Scenarios
    initial begin : test_scenarios
        integer i, j;

        clk    = 0;
        rst_n  = 0;
        errors = 0;

        // 입력 초기화
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                attn_weight[i][j] = 16'd0;
            end
        end

        // Reset
        repeat (3) @(negedge clk);
        rst_n = 1;

        // Test Case 1: Sensor 1 최대
        @(negedge clk);

        for (i = 0; i < 4; i = i + 1) begin
            attn_weight[i][0] = 16'd10;
            attn_weight[i][1] = 16'd1000;
            attn_weight[i][2] = 16'd20;
            attn_weight[i][3] = 16'd5;
        end

        check_case(
            "Test 1: Sensor 1 Max",
            18'd40,
            18'd4000,
            18'd80,
            18'd20,
            2'd1
        );

        // Test Case 2: 18비트 열 합계와 Sensor 3 최대 검증
        @(negedge clk);

        for (i = 0; i < 4; i = i + 1) begin
            attn_weight[i][0] = 16'hFFFF;
            attn_weight[i][1] = 16'h1000;
            attn_weight[i][2] = 16'h2000;
            attn_weight[i][3] = 16'hFFFF;
        end

        attn_weight[3][0] = 16'hFFFE;

        check_case(
            "Test 2: Overflow & Sensor 3 Max",
            18'd262139,
            18'd16384,
            18'd32768,
            18'd262140,
            2'd3
        );

        // Test Case 3: Sensor 2 최대
        @(negedge clk);

        for (i = 0; i < 4; i = i + 1) begin
            attn_weight[i][0] = 16'd300;
            attn_weight[i][1] = 16'd800;
            attn_weight[i][2] = 16'd2000;
            attn_weight[i][3] = 16'd150;
        end

        check_case(
            "Test 3: Sensor 2 Max",
            18'd1200,
            18'd3200,
            18'd8000,
            18'd600,
            2'd2
        );

        // Test Case 4: Sensor 0과 Sensor 2가 동점이면 0을 선택
        @(negedge clk);

        for (i = 0; i < 4; i = i + 1) begin
            attn_weight[i][0] = 16'd100;
            attn_weight[i][1] = 16'd50;
            attn_weight[i][2] = 16'd100;
            attn_weight[i][3] = 16'd25;
        end

        check_case(
            "Test 4: Tie-Break (Lowest Index)",
            18'd400,
            18'd200,
            18'd400,
            18'd100,
            2'd0
        );

        // 5. Final Result
        $display("");
        $display("========================================");
        $display(" Cause Identifier Pipeline Test");
        $display(" Clock : 100MHz");
        $display(" Total Test Cases : 4");
        $display(" Total Mismatches : %0d", errors);

        if (errors == 0)
            $display(" [RESULT] ALL PASS");
        else
            $display(" [RESULT] FAIL");

        $display("========================================");

        if (errors != 0)
            $display("Cause Identifier Test FAILED");

        $finish;
    end

endmodule