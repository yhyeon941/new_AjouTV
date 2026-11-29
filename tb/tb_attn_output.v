`timescale 1ns / 1ps

module tb_attn_output;

    // DUT 입출력 신호
    reg clk;
    reg rst_n;
    reg start;

    // 각 행렬의 [i][j]에 해당하는 16비트는 [(4*i+j)*16 +: 16]
    reg signed [255:0] attn_weight;
    reg [255:0] v;
    wire [255:0] attn_out;
    wire done;

    // Golden Model 기대값
    reg [15:0] expected [0:3][0:3];

    integer cycles;
    integer mismatch;

    // DUT 연결
    attn_output dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .attn_weight(attn_weight),
        .v(v),
        .attn_out(attn_out),
        .done(done)
    );

    // 100MHz 클럭
    initial clk = 0;
    always #5 clk = ~clk;

    // 테스트
    initial begin : test_scenario
        integer i;
        integer j;

        rst_n = 0;
        start = 0;
        cycles = 0;
        mismatch = 0;

        // 입력 및 기대값 초기화
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                attn_weight[(4*i+j)*16 +: 16] = 16'h0000;
                v[(4*i+j)*16 +: 16] = 16'h0000;
                expected[i][j] = 16'h0000;
            end
        end

        // Reset 해제
        repeat (3) @(negedge clk);
        rst_n = 1;

        // 테스트 데이터 설정 (Q8.8)
        @(negedge clk);
        attn_weight[15:0] = 16'h0100; // [0][0] = 1.0
        v[15:0]  = 16'h0200;         // [0][0] = 2.0
        v[31:16] = 16'h0300;         // [0][1] = 3.0

        expected[0][0] = 16'h0200;
        expected[0][1] = 16'h0300;
        // 나머지 14개 원소는 0

        $display("=====================================");
        $display(" Attention Output Pipeline Test");
        $display(" Clock : 100MHz");
        $display("=====================================");

        // Start 신호
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        // Done 신호 대기 (Timeout 100클럭)
        cycles = 0;
        while (done !== 1'b1 && cycles < 100) begin
            @(negedge clk);
            cycles = cycles + 1;
        end

        if (done !== 1'b1) begin
            $display("[FAIL] Timeout! done not asserted.");
            $display("Attention Output Timeout");
            $finish;
        end

        $display("[INFO] done asserted.");
        $display("[INFO] Wait cycles = %0d", cycles);

        // 출력값 자동 비교
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                if (attn_out[(4*i+j)*16 +: 16] !== expected[i][j]) begin
                    mismatch = mismatch + 1;
                    $display("[MISMATCH] [%0d][%0d] RTL=%h EXP=%h",
                             i, j, attn_out[(4*i+j)*16 +: 16], expected[i][j]);
                end
            end
        end

        // Done 펄스 폭 확인
        @(negedge clk);
        if (done !== 1'b0) begin
            mismatch = mismatch + 1;
            $display("[MISMATCH] done pulse exceeds 1 clock");
        end

        // 10. 최종 결과
        $display("=====================================");
        $display(" Total output elements : 16");
        $display(" Mismatch count        : %0d", mismatch);
        if (mismatch == 0) begin
            $display(" [RESULT] ALL PASS");
        end else begin
            $display(" [RESULT] FAIL");
            $display("Attention Output Test Failed");
            $finish;
        end
        $display("=====================================");
        $stop;
    end
endmodule
