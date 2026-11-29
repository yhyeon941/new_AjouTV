`timescale 1ns / 1ps

// UART와 sliding_window를 제외한 코어 데이터패스를 골든 벡터와 비교한다.
// 입력 및 기대값 경로: ../python/kit_fixed/
module tb_core_e2e;

    localparam MAXW = 1024;

    reg clk = 0;
    reg rst_n = 0;
    always #5 clk = ~clk;

    // 1. Golden Model Vectors
    reg [15:0] nmem    [0:0];
    reg [15:0] vx      [0:MAXW*16-1];
    reg [15:0] e_q     [0:MAXW*16-1];
    reg [15:0] e_k     [0:MAXW*16-1];
    reg [15:0] e_v     [0:MAXW*16-1];
    reg [15:0] e_score [0:MAXW*16-1];
    reg [15:0] e_aw    [0:MAXW*16-1];
    reg [15:0] e_ao    [0:MAXW*16-1];
    reg [15:0] e_z     [0:MAXW-1];
    reg [15:0] e_label [0:MAXW-1];
    reg [15:0] e_cause [0:MAXW-1];

    integer n;

    // 2. DUT 신호
    reg         [255:0] x;
    wire        [255:0] q;
    wire        [255:0] k;
    wire        [255:0] v;
    wire signed [255:0] score;
    wire signed [255:0] attn_weight;
    wire        [255:0] attn_out;

    wire [15:0] score_abnormal;
    wire        label;
    wire [71:0] col_sum;
    wire [1:0]  cause_index;

    wire qkv_done, score_done, softmax_done, attn_done, classify_done;
    wire attn_start, classify_start, tx_start;
    wire [2:0] fsm_state;

    reg window_ready = 0;
    reg tx_done = 0;

    // 3. DUT 연결
    main_sequencer u_seq (
        .clk(clk),
        .rst_n(rst_n),
        .window_ready(window_ready),
        .attn_done(attn_done),
        .classify_done(classify_done),
        .tx_done(tx_done),
        .attn_start(attn_start),
        .classify_start(classify_start),
        .tx_start(tx_start),
        .state(fsm_state)
    );

    qkv_transform u_qkv (
        .clk(clk),
        .rst_n(rst_n),
        .start(attn_start),
        .x(x),
        .q(q),
        .k(k),
        .v(v),
        .done(qkv_done)
    );

    score_compute u_sc (
        .clk(clk),
        .rst_n(rst_n),
        .start(qkv_done),
        .q(q),
        .k(k),
        .score(score),
        .done(score_done)
    );

    softmax_lut u_sm (
        .clk(clk),
        .rst_n(rst_n),
        .start(score_done),
        .score(score),
        .attn_weight(attn_weight),
        .done(softmax_done)
    );

    attn_output u_ao (
        .clk(clk),
        .rst_n(rst_n),
        .start(softmax_done),
        .attn_weight(attn_weight),
        .v(v),
        .attn_out(attn_out),
        .done(attn_done)
    );

    fc_layer u_fc (
        .clk(clk),
        .rst_n(rst_n),
        .start(classify_start),
        .attn_out(attn_out),
        .x(x),
        .score_abnormal(score_abnormal),
        .done(classify_done)
    );

    argmax u_am (
        .score_abnormal(score_abnormal),
        .label(label)
    );

    cause_identifier u_ci (
        .clk(clk),
        .rst_n(rst_n),
        .attn_weight(attn_weight),
        .col_sum(col_sum),
        .cause_index(cause_index)
    );

    // 4. 비교 및 성능 측정 변수
    integer bad [0:8];       // 단계별 불일치 윈도우 수
    integer shown [0:8];
    reg [15:0] got [0:15];

    integer w, i, j, s, t, timeout;
    integer lat_min, lat_max, lat_sum;
    integer fd;
    reg [8*10-1:0] sname [0:8];

    integer latency_cycles;

    realtime win_start_ns;
    realtime classify_end_ns;
    realtime first_done_ns;
    realtime last_done_ns;

    real avg_latency_cycles;
    real tb_throughput;
    real ideal_core_upper_bound;

    // 5. 한 단계의 출력 16개를 해당 골든 벡터와 비교
    task automatic compare16(input integer stage, input integer win);
        integer e, mism;
        reg [15:0] exp_v;
        begin
            mism = 0;

            for (e = 0; e < 16; e = e + 1) begin
                case (stage)
                    0:       exp_v = e_q[win*16+e];
                    1:       exp_v = e_k[win*16+e];
                    2:       exp_v = e_v[win*16+e];
                    3:       exp_v = e_score[win*16+e];
                    4:       exp_v = e_aw[win*16+e];
                    default: exp_v = e_ao[win*16+e];
                endcase

                if (got[e] !== exp_v) begin
                    mism = mism + 1;

                    if (shown[stage] < 3) begin
                        $display("  [MISMATCH] %0s window %0d elem %0d: RTL=%h exp=%h",
                                 sname[stage], win, e, got[e], exp_v);
                        shown[stage] = shown[stage] + 1;
                    end
                end
            end

            if (mism != 0)
                bad[stage] = bad[stage] + 1;
        end
    endtask

    // 6. 테스트 시나리오
    initial begin
        sname[0] = "q";
        sname[1] = "k";
        sname[2] = "v";
        sname[3] = "score";
        sname[4] = "attn_w";
        sname[5] = "attn_out";
        sname[6] = "z";
        sname[7] = "label";
        sname[8] = "cause";

        for (s = 0; s < 9; s = s + 1) begin
            bad[s] = 0;
            shown[s] = 0;
        end

        $readmemh("../python/kit_fixed/vec_n.mem", nmem);
        n = nmem[0];

        if (n > MAXW) begin
            $display("[ERROR] window count %0d exceeds MAXW(%0d). Increase MAXW.",
                     n, MAXW);
            $finish;
        end

        $readmemh("../python/kit_fixed/vec_x.mem",     vx,      0, n*16-1);
        $readmemh("../python/kit_fixed/exp_q.mem",     e_q,     0, n*16-1);
        $readmemh("../python/kit_fixed/exp_k.mem",     e_k,     0, n*16-1);
        $readmemh("../python/kit_fixed/exp_v.mem",     e_v,     0, n*16-1);
        $readmemh("../python/kit_fixed/exp_score.mem", e_score, 0, n*16-1);
        $readmemh("../python/kit_fixed/exp_aw.mem",    e_aw,    0, n*16-1);
        $readmemh("../python/kit_fixed/exp_ao.mem",    e_ao,    0, n*16-1);
        $readmemh("../python/kit_fixed/exp_z.mem",     e_z,     0, n-1);
        $readmemh("../python/kit_fixed/exp_label.mem", e_label, 0, n-1);
        $readmemh("../python/kit_fixed/exp_cause.mem", e_cause, 0, n-1);

        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                x[(i*4+j)*16 +: 16] = 16'd0;
            end
        end

        fd = $fopen("rtl_trace.txt", "w");
        lat_min = 1000000;
        lat_max = 0;
        lat_sum = 0;

        #50 rst_n = 1;
        #50;

        for (w = 0; w < n; w = w + 1) begin
            // 4x4 윈도우 입력: 행 = 센서, 열 = 시간
            for (i = 0; i < 4; i = i + 1) begin
                for (j = 0; j < 4; j = j + 1) begin
                    x[(i*4+j)*16 +: 16] = vx[w*16 + i*4 + j];
                end
            end

            // window_ready를 올린 시각부터 classify_done까지 측정
            @(posedge clk);
            #1;
            window_ready = 1'b1;
            win_start_ns = $realtime;

            @(posedge clk);
            #1;
            window_ready = 1'b0;

            timeout = 0;

            while (classify_done !== 1'b1 && timeout < 3000) begin
                @(posedge clk);
                #1;  // Nonblocking assignment 반영 후 확인
                timeout = timeout + 1;
            end

            if (classify_done !== 1'b1) begin
                $display("[ERROR] window %0d: classify_done timeout! FSM=%0d",
                         w, fsm_state);
                $finish;
            end

            classify_end_ns = $realtime;

            latency_cycles = $rtoi(
                (classify_end_ns - win_start_ns) / 10.0 + 0.5
            );

            if (latency_cycles < lat_min)
                lat_min = latency_cycles;

            if (latency_cycles > lat_max)
                lat_max = latency_cycles;

            lat_sum = lat_sum + latency_cycles;

            if (w == 0)
                first_done_ns = classify_end_ns;

            last_done_ns = classify_end_ns;

            // classify_done 시점의 단계별 출력 비교
            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    got[i*4+j] = q[(i*4+j)*16 +: 16];
            compare16(0, w);

            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    got[i*4+j] = k[(i*4+j)*16 +: 16];
            compare16(1, w);

            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    got[i*4+j] = v[(i*4+j)*16 +: 16];
            compare16(2, w);

            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    got[i*4+j] = score[(i*4+j)*16 +: 16];
            compare16(3, w);

            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    got[i*4+j] = attn_weight[(i*4+j)*16 +: 16];
            compare16(4, w);

            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    got[i*4+j] = attn_out[(i*4+j)*16 +: 16];
            compare16(5, w);

            if (score_abnormal !== e_z[w]) begin
                bad[6] = bad[6] + 1;

                if (shown[6] < 5) begin
                    $display("  [MISMATCH] z window %0d: RTL=%h exp=%h",
                             w, score_abnormal, e_z[w]);
                    shown[6] = shown[6] + 1;
                end
            end

            if ({15'd0, label} !== e_label[w])
                bad[7] = bad[7] + 1;

            if ({14'd0, cause_index} !== e_cause[w])
                bad[8] = bad[8] + 1;

            $fdisplay(fd, "%0d z=%h label=%b cause=%0d",
                      w, score_abnormal, label, cause_index);

            // UART 송신 완료를 모의해 main_sequencer를 IDLE로 복귀
            timeout = 0;
            while (!tx_start && timeout < 20) begin
                @(posedge clk);
                timeout = timeout + 1;
            end

            @(posedge clk);
            #1 tx_done = 1;

            @(posedge clk);
            #1 tx_done = 0;

            repeat (3) @(posedge clk);
        end

        $fclose(fd);

        // 7. 단계별 비교 결과
        $display("====================================================");
        $display(" Core datapath check: %0d windows", n);

        for (s = 0; s < 9; s = s + 1) begin
            $display("  %0s : mismatched windows %0d / %0d  %0s",
                     sname[s], bad[s], n, (bad[s] == 0) ? "PASS" : "FAIL");
        end

        // 8. Latency & Throughput
        avg_latency_cycles = lat_sum * 1.0 / n;

        $display("");
        $display("============== CORE PERFORMANCE ==============");

        $display("[CORE LATENCY]");
        $display("  Min : %0d clocks (%.3f us)",
                 lat_min, lat_min * 0.01);
        $display("  Avg : %.2f clocks (%.3f us)",
                 avg_latency_cycles, avg_latency_cycles * 0.01);
        $display("  Max : %0d clocks (%.3f us)",
                 lat_max, lat_max * 0.01);

        // 100MHz에서 연속 추론 사이에 유휴시간이 없다고 가정한 상한
        ideal_core_upper_bound = 100000000.0 / avg_latency_cycles;

        $display("");
        $display("[IDEAL CORE THROUGHPUT UPPER BOUND]");
        $display("  Estimated upper bound : %.2f windows/sec",
                 ideal_core_upper_bound);

        // 실제 TB의 첫 분류 완료와 마지막 분류 완료 사이 간격으로 계산
        if (n > 1 && last_done_ns > first_done_ns) begin
            tb_throughput =
                (n - 1) * 1.0e9 / (last_done_ns - first_done_ns);

            $display("");
            $display("[TB REPEATED THROUGHPUT]");
            $display("  Completed windows : %0d", n);
            $display("  Measurement span : %.3f us",
                     (last_done_ns - first_done_ns) / 1000.0);
            $display("  Average completion interval : %.3f us",
                     (last_done_ns - first_done_ns) / ((n - 1) * 1000.0));
            $display("  Throughput : %.2f windows/sec", tb_throughput);

            if (tb_throughput >= 2000.0)
                $display("  [PASS] 2000 windows/sec target (TB scenario)");
            else
                $display("  [FAIL] 2000 windows/sec target (TB scenario)");
        end else begin
            $display("[INFO] Throughput requires at least 2 completed windows.");
        end

        $display("==============================================");

        t = 0;
        for (s = 0; s < 9; s = s + 1)
            t = t + bad[s];

        if (t == 0)
            $display(" [RESULT] ALL PASS");
        else
            $display(" [RESULT] FAIL");

        $display("====================================================");

`ifdef __ICARUS__
        $finish;
`else
        $stop;
`endif
    end

endmodule