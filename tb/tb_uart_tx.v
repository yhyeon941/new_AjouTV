`timescale 1ns / 1ps

module tb_uart_tx;

    localparam CLK_PERIOD = 10;
    localparam BIT_PERIOD = 8680;

    reg         clk;
    reg         rst_n;
    reg         start;
    reg         label;
    reg  [71:0] col_sum;
    reg  [1:0]  cause_index;
    wire        tx;
    wire        done;

    uart_tx uut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .label(label),
        .cause_index(cause_index),
        .col_sum(col_sum),
        .tx(tx),
        .done(done)
    );

    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    task capture_byte(output [7:0] captured);
        integer i;
        begin
            @(negedge tx);
            #(BIT_PERIOD / 2);
            for (i = 0; i < 8; i = i + 1) begin
                #(BIT_PERIOD);
                captured[i] = tx;
            end
            #(BIT_PERIOD);
        end
    endtask

    reg [7:0] cap [0:8];
    reg [7:0] exp [0:8];
    integer k;
    reg all_pass;

    task test_packet(
        input        t_label,
        input [17:0] t_cs0,
        input [17:0] t_cs1,
        input [17:0] t_cs2,
        input [17:0] t_cs3
    );
        begin
            @(posedge clk);
            label      = t_label;
            col_sum[0*18 +: 18] = t_cs0;
            col_sum[1*18 +: 18] = t_cs1;
            col_sum[2*18 +: 18] = t_cs2;
            col_sum[3*18 +: 18] = t_cs3;
            start      = 1'b1;
            @(posedge clk);
            start      = 1'b0;
            exp[0] = {5'd0, cause_index, t_label};
            exp[1] = t_cs0[15:8];
            exp[2] = t_cs0[7:0];
            exp[3] = t_cs1[15:8];
            exp[4] = t_cs1[7:0];
            exp[5] = t_cs2[15:8];
            exp[6] = t_cs2[7:0];
            exp[7] = t_cs3[15:8];
            exp[8] = t_cs3[7:0];

            for (k = 0; k < 9; k = k + 1) begin
                capture_byte(cap[k]);
            end

            @(posedge done);
            @(posedge clk);

            all_pass = 1;
            for (k = 0; k < 9; k = k + 1) begin
                if (cap[k] == exp[k])
                    $display("[PASS] byte[%0d] = 0x%02X (expected 0x%02X)", k, cap[k], exp[k]);
                else begin
                    $display("[FAIL] byte[%0d] = 0x%02X (expected 0x%02X)", k, cap[k], exp[k]);
                    all_pass = 0;
                end
            end

            if (all_pass)
                $display(">>> PACKET PASSED <<<");
            else
                $display(">>> PACKET FAILED <<<");
        end
    endtask

    initial begin
        rst_n  = 0;
        start  = 0;
        label  = 0;
        col_sum = 72'd0;
        cause_index = 2'd0;
        #(CLK_PERIOD * 10);
        rst_n = 1;
        #(CLK_PERIOD * 10);

        // ===== Test 1: 정상 판정, 다양한 col_sum =====
        $display("=== Test 1: label=0, col_sum = 0x0100, 0x0200, 0x0300, 0x0400 ===");
        test_packet(
            1'b0,
            18'h00100,   // col_sum[0] = 0x0100 (Q8.8: 1.0)
            18'h00200,   // col_sum[1] = 0x0200 (Q8.8: 2.0)
            18'h00300,   // col_sum[2] = 0x0300 (Q8.8: 3.0)
            18'h00400    // col_sum[3] = 0x0400 (Q8.8: 4.0)
        );
        #(CLK_PERIOD * 20);

        // ===== Test 2: 이상 판정, 모든 col_sum 동일 =====
        cause_index = 2'd2;
        $display("=== Test 2: label=1, col_sum all 0xFF00 ===");
        test_packet(
            1'b1,
            18'h0FF00,
            18'h0FF00,
            18'h0FF00,
            18'h0FF00
        );
        #(CLK_PERIOD * 20);

        // ===== Test 3: 경계값 0x0000 =====
        $display("=== Test 3: label=0, col_sum all 0x0000 ===");
        test_packet(
            1'b0,
            18'h00000,
            18'h00000,
            18'h00000,
            18'h00000
        );
        #(CLK_PERIOD * 20);

        // ===== Test 4: 18비트 상위 비트 버림 확인 =====
        cause_index = 2'd3;
        $display("=== Test 4: 18-bit overflow test (0x3ABCD -> transmit 0xABCD) ===");
        test_packet(
            1'b1,
            18'h3ABCD,
            18'h21234,
            18'h15678,
            18'h09ABC
        );
        #(CLK_PERIOD * 20);

        $display("=== All tests done ===");
        $stop;
    end

endmodule
