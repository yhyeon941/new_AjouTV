`timescale 1ns / 1ps

module tb_qkv_transform;

    // 입출력 신호
    reg clk;
    reg rst_n;
    reg start;

    reg  [255:0] x;
    wire [255:0] q;
    wire [255:0] k;
    wire [255:0] v;
    wire done;

    // 예상 결과
    reg [15:0] expected_q [0:3][0:3];
    reg [15:0] expected_k [0:3][0:3];
    reg [15:0] expected_v [0:3][0:3];

    reg signed [33:0] acc_q;
    reg signed [33:0] acc_k;
    reg signed [33:0] acc_v;

    integer cycles;
    integer errors;

    // DUT 연결
    qkv_transform dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .x(x),
        .q(q),
        .k(k),
        .v(v),
        .done(done)
    );

    // 100MHz clock
    always #5 clk = ~clk;

    // 테스트
    initial begin : test_scenario
        integer i, j;
        integer r, c, d;

        clk = 0;
        rst_n = 0;
        start = 0;

        cycles = 0;
        errors = 0;

        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                x[(i*4+j)*16 +: 16] = 16'h0000;
                expected_q[i][j] = 16'h0000;
                expected_k[i][j] = 16'h0000;
                expected_v[i][j] = 16'h0000;
            end
        end

        // Reset
        repeat (3) @(negedge clk);
        rst_n = 1;

        // 기존 테스트 데이터 유지
        x[15:0]  = 16'h0100;  // x[0][0] = 1.0
        x[95:80] = 16'h0280;  // x[1][1] = 2.5

        // ROM 데이터 확인
        $display("========================================");
        $display(" QKV Transform Pipeline Test");
        $display(" Clock : 100MHz (10ns)");
        $display("========================================");

        $display("=== Loaded weights_rom ===");

        for (i = 0; i < 48; i = i + 1) begin
            $display("weights_rom[%0d] = %h", i, dut.weights_rom[i]);

            if (^dut.weights_rom[i] === 1'bx) begin
                $display("[FAIL] ROM contains X/Z at index %0d", i);
                $finish;
            end
        end

        // Golden Reference 계산
        // signed 16x16 곱셈 결과를 34비트로 누적한 뒤 [23:8] 선택
        for (r = 0; r < 4; r = r + 1) begin
            for (c = 0; c < 4; c = c + 1) begin
                acc_q = 34'sd0;
                acc_k = 34'sd0;
                acc_v = 34'sd0;

                for (d = 0; d < 4; d = d + 1) begin
                    acc_q = acc_q +
                        ($signed(x[(r*4+d)*16 +: 16]) *
                         $signed(dut.weights_rom[d*4+c]));

                    acc_k = acc_k +
                        ($signed(x[(r*4+d)*16 +: 16]) *
                         $signed(dut.weights_rom[16+d*4+c]));

                    acc_v = acc_v +
                        ($signed(x[(r*4+d)*16 +: 16]) *
                         $signed(dut.weights_rom[32+d*4+c]));
                end

                expected_q[r][c] = acc_q[23:8];
                expected_k[r][c] = acc_k[23:8];
                expected_v[r][c] = acc_v[23:8];
            end
        end

        // Start pulse
        @(negedge clk);
        start = 1'b1;

        @(negedge clk);
        start = 1'b0;

        // Wait for done (timeout: 100 clocks)
        while (done !== 1'b1 && cycles < 100) begin
            @(negedge clk);
            cycles = cycles + 1;
        end

        if (done !== 1'b1) begin
            $display("[FAIL] Timeout: done not asserted");
            $finish;
        end

        $display("[INFO] done asserted");
        $display("[INFO] Wait cycles = %0d", cycles);

        // Q/K/V 출력 총 48개 비교
        for (r = 0; r < 4; r = r + 1) begin
            for (c = 0; c < 4; c = c + 1) begin
                if (q[(r*4+c)*16 +: 16] !== expected_q[r][c]) begin
                    $display("[FAIL] Q[%0d][%0d] = %h, expected = %h",
                             r, c, q[(r*4+c)*16 +: 16], expected_q[r][c]);
                    errors = errors + 1;
                end

                if (k[(r*4+c)*16 +: 16] !== expected_k[r][c]) begin
                    $display("[FAIL] K[%0d][%0d] = %h, expected = %h",
                             r, c, k[(r*4+c)*16 +: 16], expected_k[r][c]);
                    errors = errors + 1;
                end

                if (v[(r*4+c)*16 +: 16] !== expected_v[r][c]) begin
                    $display("[FAIL] V[%0d][%0d] = %h, expected = %h",
                             r, c, v[(r*4+c)*16 +: 16], expected_v[r][c]);
                    errors = errors + 1;
                end
            end
        end

        // done 펄스 폭 확인
        @(negedge clk);
        if (done !== 1'b0) begin
            $display("[FAIL] done pulse width error");
            errors = errors + 1;
        end

        // Result
        $display("========================================");
        $display(" Total output elements : 48");
        $display(" Mismatch count        : %0d", errors);

        if (errors == 0)
            $display(" [RESULT] ALL PASS");
        else
            $display(" [RESULT] FAIL");

        $display("========================================");

        if (errors != 0)
            $display("QKV Transform Test FAILED");

        $finish;
    end

endmodule