`timescale 1ns / 1ps

module tb_top;

    localparam CLK_PERIOD = 10;       // 100 MHz
    localparam BIT_PERIOD = 8680;     // 약 115200 baud

    reg        clk;
    reg        rst_n;
    reg        rx;
    wire       tx;
    wire [3:0] led;

    // 7-Segment 출력
    wire [6:0] seg;
    wire [3:0] an;
    wire       dp;

    top uut (
        .clk(clk),
        .rst_n(rst_n),
        .rx(rx),
        .tx(tx),
        .led(led),
        .seg(seg),
        .an(an),
        .dp(dp)
    );

    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // UART 1바이트 전송 (PC -> FPGA)
    task uart_send(input [7:0] data);
        integer i;
        begin
            rx = 1'b0;           // Start bit
            #(BIT_PERIOD);

            for (i = 0; i < 8; i = i + 1) begin
                rx = data[i];    // LSB first
                #(BIT_PERIOD);
            end

            rx = 1'b1;           // Stop bit
            #(BIT_PERIOD);
        end
    endtask

    // UART 1바이트 수신 (FPGA -> PC)
    task uart_receive(output [7:0] data);
        integer i;
        begin
            @(negedge tx);
            #(BIT_PERIOD / 2);   // Start bit 중앙

            for (i = 0; i < 8; i = i + 1) begin
                #(BIT_PERIOD);
                data[i] = tx;
            end

            #(BIT_PERIOD);       // Stop bit 중앙
        end
    endtask

    reg [7:0] sensor_data [0:15];
    reg [7:0] rx_buf [0:8];
    integer i;

    initial begin
        rst_n = 0;
        rx    = 1'b1;
        #(CLK_PERIOD * 20);
        rst_n = 1;
        #(CLK_PERIOD * 20);

        // Test 1: 정상 패턴
        $display("=== Test 1: Normal pattern (all 100) ===");

        for (i = 0; i < 16; i = i + 1)
            sensor_data[i] = 8'd100;

        $display("[%0t] Starting UART TX and RX concurrently...", $time);

        fork
            begin
                for (i = 0; i < 16; i = i + 1) begin
                    uart_send(sensor_data[i]);
                    $display("[%0t] Sent byte[%0d] = %0d",
                             $time, i, sensor_data[i]);
                end
                $display("[%0t] All 16 bytes sent", $time);
            end

            begin : receive_test1
                integer j;

                for (j = 0; j < 9; j = j + 1) begin
                    uart_receive(rx_buf[j]);
                    $display("[%0t] TX byte[%0d] = 0x%02X (%0d)",
                             $time, j, rx_buf[j], rx_buf[j]);
                end
            end
        join

        $display("[%0t] All UART communication finished.", $time);

        $display("===== Results =====");
        $display("Label       : %0d (%s)",
                 rx_buf[0][0], rx_buf[0][0] ? "ABNORMAL" : "NORMAL");
        $display("Cause Index : %0d", rx_buf[0][2:1]);
        $display("col_sum[0]: 0x%02X%02X", rx_buf[1], rx_buf[2]);
        $display("col_sum[1]: 0x%02X%02X", rx_buf[3], rx_buf[4]);
        $display("col_sum[2]: 0x%02X%02X", rx_buf[5], rx_buf[6]);
        $display("col_sum[3]: 0x%02X%02X", rx_buf[7], rx_buf[8]);
        $display("LED       : 4'b%04b", led);
        $display("7-Segment : seg=%07b an=%04b dp=%b", seg, an, dp);

        #(CLK_PERIOD * 100);
        @(posedge uut.tx_done);

        // Test 2를 독립적으로 검증하기 위해 초기화
        @(negedge clk);
        rst_n = 1'b0;

        repeat (5) @(negedge clk);
        rst_n = 1'b1;

        repeat (5) @(negedge clk);

        // Test 2: 센서0만 비정상적으로 높은 패턴
        $display("");
        $display("=== Test 2: Abnormal pattern (sensor0 = 250) ===");

        for (i = 0; i < 16; i = i + 1) begin
            if (i % 4 == 0)
                sensor_data[i] = 8'd250;
            else
                sensor_data[i] = 8'd100;
        end

        $display("[%0t] Starting UART TX and RX concurrently...", $time);

        fork
            begin
                for (i = 0; i < 16; i = i + 1) begin
                    uart_send(sensor_data[i]);
                    $display("[%0t] Sent byte[%0d] = %0d",
                             $time, i, sensor_data[i]);
                end
                $display("[%0t] All 16 bytes sent", $time);
            end

            begin : receive_test2
                integer j;

                for (j = 0; j < 9; j = j + 1) begin
                    uart_receive(rx_buf[j]);
                    $display("[%0t] TX byte[%0d] = 0x%02X (%0d)",
                             $time, j, rx_buf[j], rx_buf[j]);
                end
            end
        join

        $display("[%0t] All UART communication finished.", $time);

        $display("===== Results =====");
        $display("Label       : %0d (%s)",
                 rx_buf[0][0], rx_buf[0][0] ? "ABNORMAL" : "NORMAL");
        $display("Cause Index : %0d", rx_buf[0][2:1]);
        $display("col_sum[0]: 0x%02X%02X", rx_buf[1], rx_buf[2]);
        $display("col_sum[1]: 0x%02X%02X", rx_buf[3], rx_buf[4]);
        $display("col_sum[2]: 0x%02X%02X", rx_buf[5], rx_buf[6]);
        $display("col_sum[3]: 0x%02X%02X", rx_buf[7], rx_buf[8]);
        $display("LED       : 4'b%04b", led);
        $display("7-Segment : seg=%07b an=%04b dp=%b", seg, an, dp);

        #(CLK_PERIOD * 100);
        $display("");
        $display("=== All integration tests done ===");
        $stop;
    end

    // FSM 상태 모니터
    always @(uut.u_main_sequencer.state) begin
        case (uut.u_main_sequencer.state)
            3'd0: $display("[%0t] FSM -> IDLE",      $time);
            3'd1: $display("[%0t] FSM -> ATTENTION", $time);
            3'd2: $display("[%0t] FSM -> CLASSIFY",  $time);
            3'd3: $display("[%0t] FSM -> OUTPUT",    $time);
        endcase
    end

    always @(posedge uut.u_sliding_window.window_ready)
        $display("[%0t] window_ready!", $time);

endmodule

// 실제 seven_seg RTL이 없는 상태에서 UART 통합 테스트만 실행할 때 사용
`ifdef TB_SEVEN_SEG_STUB
module seven_seg (
    input  wire       clk,
    output wire [6:0] seg,
    output wire [3:0] an,
    output wire       dp
);
    assign seg = 7'bxxxxxxx;
    assign an  = 4'bxxxx;
    assign dp  = 1'bx;
endmodule
`endif