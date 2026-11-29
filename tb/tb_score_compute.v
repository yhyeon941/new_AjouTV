`timescale 1ns / 1ps

module tb_score_compute;

    reg clk;
    reg rst_n;
    reg start;
    reg [255:0] q;
    reg [255:0] k;
    wire signed [255:0] score;
    wire done;

    reg signed [15:0] expected [0:3][0:3];
    integer cycles;
    integer errors;

    score_compute dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .q(q),
        .k(k),
        .score(score),
        .done(done)
    );

    // 100MHz Clock
    always #5 clk = ~clk;

    initial begin : test_scenario
        integer i, j;

        clk = 0;
        rst_n = 0;
        start = 0;

        cycles = 0;
        errors = 0;

        // 입력 및 예상 결과 초기화
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                q[(i*4+j)*16 +: 16] = 16'h0000;
                k[(i*4+j)*16 +: 16] = 16'h0000;
                expected[i][j] = 16'h0000;
            end
        end

        repeat (3) @(negedge clk);
        rst_n = 1;

        // Test 1: Q[0]와 K[0]의 내적을 2로 나눈 값 = 1.0
        q[15:0]  = 16'h0100;  // q[0][0]
        q[31:16] = 16'h0200;  // q[0][1]
        k[15:0]  = 16'h0100;  // k[0][0]
        k[31:16] = 16'h0080;  // k[0][1]
        expected[0][0] = 16'h0100;

        // Test 2: Q[1]와 K[0]의 내적을 2로 나눈 값 = -0.5
        q[79:64] = 16'hFF00;  // q[1][0]
        expected[1][0] = 16'hFF80;

        // Test 3: Q[2]와 K[2]의 내적을 2로 나눈 값 = -1.0
        q[175:160] = 16'h0100;  // q[2][2]
        k[175:160] = 16'hFE00;  // k[2][2]
        expected[2][2] = 16'hFF00;

        // Start: 1클럭 펄스
        @(negedge clk);
        start = 1;
        @(negedge clk);
        start = 0;

        $display("========================================");
        $display(" Score Compute Pipeline Test");
        $display(" Clock : 100MHz (10ns)");
        $display("========================================");

        // done 대기 (최대 100클럭)
        while (done !== 1'b1 && cycles < 100) begin
            @(negedge clk);
            cycles = cycles + 1;
        end

        if (done !== 1'b1) begin
            $display("[FAIL] Timeout! done not asserted.");
            $finish;
        end

        $display("[INFO] done asserted.");
        $display("[INFO] Wait cycles = %0d", cycles);

        // 4x4 결과 자동 비교
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                if (score[(i*4+j)*16 +: 16] !== expected[i][j]) begin
                    $display("[FAIL] score[%0d][%0d] = %h, expected = %h",
                             i, j, score[(i*4+j)*16 +: 16], expected[i][j]);
                    errors = errors + 1;
                end else begin
                    $display("[PASS] score[%0d][%0d] = %h",
                             i, j, score[(i*4+j)*16 +: 16]);
                end
            end
        end

        // done이 1클럭 펄스인지 확인
        @(negedge clk);
        if (done !== 1'b0) begin
            $display("[FAIL] done pulse width error!");
            errors = errors + 1;
        end

        $display("========================================");
        $display(" Total output elements : 16");
        $display(" Mismatch count        : %0d", errors);
        if (errors == 0) begin
            $display(" [RESULT] ALL PASS");
        end else begin
            $display(" [RESULT] FAIL");
        end
        $display("========================================");

        if (errors != 0)
            $display("Score Compute Test FAILED");

        $finish;
    end
endmodule
