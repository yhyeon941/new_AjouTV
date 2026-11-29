`timescale 1ns / 1ps

// tb_fc_layer: res_square 구조 단위 테스트
// exp_ao.mem과 vec_x.mem을 fc_layer에 직접 입력하고,
// score_abnormal을 exp_z.mem의 기대값과 비교한다.
module tb_fc_layer;

    localparam MAXW = 1024;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;

    reg [15:0] nmem [0:0];
    reg [15:0] vx   [0:MAXW*16-1];
    reg [15:0] e_ao [0:MAXW*16-1];
    reg [15:0] e_z  [0:MAXW-1];

    reg  [255:0] attn_out;
    reg  [255:0] x;
    wire [15:0]  score_abnormal;
    wire         done;

    integer n, w, i, j, bad, timeout;

    fc_layer uut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .attn_out(attn_out),
        .x(x),
        .score_abnormal(score_abnormal),
        .done(done)
    );

    initial begin
        $readmemh("../python/kit_fixed/vec_n.mem", nmem);
        n = nmem[0];

        $readmemh("../python/kit_fixed/vec_x.mem",  vx,   0, n*16-1);
        $readmemh("../python/kit_fixed/exp_ao.mem", e_ao, 0, n*16-1);
        $readmemh("../python/kit_fixed/exp_z.mem",  e_z,  0, n-1);

        bad = 0;

        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                attn_out[(i*4+j)*16 +: 16] = 16'd0;
                x[(i*4+j)*16 +: 16]        = 16'd0;
            end
        end

        #20 rst_n = 1;
        #20;

        for (w = 0; w < n; w = w + 1) begin
            // 같은 윈도우의 attn_out과 x를 같은 비트 위치에 배치
            for (i = 0; i < 4; i = i + 1) begin
                for (j = 0; j < 4; j = j + 1) begin
                    attn_out[(i*4+j)*16 +: 16] = e_ao[w*16 + i*4 + j];
                    x[(i*4+j)*16 +: 16]        = vx[w*16 + i*4 + j];
                end
            end

            @(posedge clk);
            #1 start = 1;

            @(posedge clk);
            #1 start = 0;

            timeout = 0;
            while (!done && timeout < 100) begin
                @(posedge clk);
                timeout = timeout + 1;
            end

            #1;
            if (score_abnormal !== e_z[w]) begin
                bad = bad + 1;

                if (bad <= 5)
                    $display("  [MISMATCH] window %0d: RTL=%h exp=%h",
                             w, score_abnormal, e_z[w]);
            end

            repeat (3) @(posedge clk);
        end

        $display("fc_layer unit test: %0d windows, %0d mismatches -> %0s",
                 n, bad, (bad == 0) ? "PASS" : "FAIL");

        $display("(note) fc_weights.mem[0] = %h, bias fc_extra.mem[0] = %h",
                 uut.w_fc[0], uut.fc_extra[0]);

`ifdef __ICARUS__
        $finish;
`else
        $stop;
`endif
    end

endmodule