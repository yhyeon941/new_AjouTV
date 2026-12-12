`timescale 1ns / 1ps

module tb_core_taylor;

    localparam MAXW = 1024;
    localparam NQK  = 16;

    reg clk = 0;
    reg rst_n = 0;
    always #5 clk = ~clk;

    reg [15:0] nmem    [0:0];
    reg [15:0] vx      [0:MAXW*16-1];
    reg [15:0] e_q     [0:MAXW*NQK-1];
    reg [15:0] e_k     [0:MAXW*NQK-1];
    reg [15:0] e_v     [0:MAXW*16-1];
    reg [15:0] e_aw    [0:MAXW*16-1];
    reg [15:0] e_ao    [0:MAXW*16-1];
    reg [15:0] e_z     [0:MAXW-1];
    reg [15:0] e_label [0:MAXW-1];
    reg [15:0] e_cl    [0:MAXW*4-1];
    reg [15:0] e_cause [0:MAXW-1];

    integer n;

    reg         [255:0] x;
    wire        [NQK*16-1:0] q;
    wire        [NQK*16-1:0] k;
    wire        [255:0] v;
    wire signed [255:0] attn_weight;
    wire        [255:0] attn_out;

    wire [15:0] score_abnormal;
    wire [63:0] cause_logit;
    wire [1:0]  cause_index;
    wire        label;

    wire qkv_done, score_done, attn_done, classify_done;
    wire attn_start, classify_start, tx_start;
    wire [2:0] fsm_state;

    reg window_ready = 0;
    reg tx_done = 0;

    main_sequencer u_seq (
        .clk(clk), .rst_n(rst_n), .window_ready(window_ready),
        .attn_done(attn_done), .classify_done(classify_done), .tx_done(tx_done),
        .attn_start(attn_start), .classify_start(classify_start), .tx_start(tx_start),
        .state(fsm_state)
    );

    qkv_transform u_qkv (
        .clk(clk), .rst_n(rst_n), .start(attn_start), .x(x),
        .q(q), .k(k), .v(v), .done(qkv_done)
    );

    score_compute u_sc (
        .clk(clk), .rst_n(rst_n), .start(qkv_done), .q(q), .k(k),
        .attn_weight(attn_weight), .done(score_done)
    );

    attn_output u_ao (
        .clk(clk), .rst_n(rst_n), .start(score_done),
        .attn_weight(attn_weight), .v(v), .attn_out(attn_out), .done(attn_done)
    );

    fc_layer u_fc (
        .clk(clk), .rst_n(rst_n), .start(classify_start),
        .attn_out(attn_out), .x(x),
        .score_abnormal(score_abnormal), .cause_index(cause_index),
        .cause_logit(cause_logit), .done(classify_done)
    );

    argmax u_am (
        .score_abnormal(score_abnormal),
        .label(label)
    );

    integer bad [0:8];
    integer shown [0:8];
    reg [15:0] got [0:15];

    integer w, i, j, s, t, timeout;
    integer lat_min, lat_max, lat_sum;
    reg [8*10-1:0] sname [0:8];

    integer latency_cycles;
    realtime win_start_ns;
    realtime classify_end_ns;
    real avg_latency_cycles;

    task automatic compare_n(input integer stage, input integer win, input integer cnt);
        integer e, mism;
        reg [15:0] exp_v;
        begin
            mism = 0;
            for (e = 0; e < cnt; e = e + 1) begin
                case (stage)
                    0:       exp_v = e_q[win*NQK+e];
                    1:       exp_v = e_k[win*NQK+e];
                    2:       exp_v = e_v[win*16+e];
                    3:       exp_v = e_aw[win*16+e];
                    4:       exp_v = e_ao[win*16+e];
                    default: exp_v = e_cl[win*4+e];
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

    initial begin
        sname[0] = "q";      sname[1] = "k";      sname[2] = "v";
        sname[3] = "attn_w"; sname[4] = "attn_out"; sname[5] = "cl";
        sname[6] = "z";      sname[7] = "label";  sname[8] = "cause";

        for (s = 0; s < 9; s = s + 1) begin
            bad[s] = 0;
            shown[s] = 0;
        end

        $readmemh("../mem/vec_n.mem", nmem);
        n = nmem[0];

        if (n > MAXW) begin
            $display("[ERROR] window count %0d exceeds MAXW(%0d).", n, MAXW);
            $finish;
        end

        $readmemh("../mem/vec_x.mem",     vx,      0, n*16-1);
        $readmemh("../mem/exp_q.mem",     e_q,     0, n*NQK-1);
        $readmemh("../mem/exp_k.mem",     e_k,     0, n*NQK-1);
        $readmemh("../mem/exp_v.mem",     e_v,     0, n*16-1);
        $readmemh("../mem/exp_aw.mem",    e_aw,    0, n*16-1);
        $readmemh("../mem/exp_ao.mem",    e_ao,    0, n*16-1);
        $readmemh("../mem/exp_z.mem",     e_z,     0, n-1);
        $readmemh("../mem/exp_label.mem", e_label, 0, n-1);
        $readmemh("../mem/exp_cl.mem",    e_cl,    0, n*4-1);
        $readmemh("../mem/exp_cause.mem", e_cause, 0, n-1);

        x = 256'd0;
        lat_min = 1000000;
        lat_max = 0;
        lat_sum = 0;

        #50 rst_n = 1;
        #50;

        for (w = 0; w < n; w = w + 1) begin
            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1)
                    x[(i*4+j)*16 +: 16] = vx[w*16 + i*4 + j];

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
                #1;
                timeout = timeout + 1;
            end

            if (classify_done !== 1'b1) begin
                $display("[ERROR] window %0d: classify_done timeout! FSM=%0d", w, fsm_state);
                $finish;
            end

            classify_end_ns = $realtime;
            latency_cycles = $rtoi((classify_end_ns - win_start_ns) / 10.0 + 0.5);
            if (latency_cycles < lat_min) lat_min = latency_cycles;
            if (latency_cycles > lat_max) lat_max = latency_cycles;
            lat_sum = lat_sum + latency_cycles;

            for (i = 0; i < NQK; i = i + 1) got[i] = q[i*16 +: 16];
            compare_n(0, w, NQK);
            for (i = 0; i < NQK; i = i + 1) got[i] = k[i*16 +: 16];
            compare_n(1, w, NQK);
            for (i = 0; i < 16; i = i + 1) got[i] = v[i*16 +: 16];
            compare_n(2, w, 16);
            for (i = 0; i < 16; i = i + 1) got[i] = attn_weight[i*16 +: 16];
            compare_n(3, w, 16);
            for (i = 0; i < 16; i = i + 1) got[i] = attn_out[i*16 +: 16];
            compare_n(4, w, 16);
            for (i = 0; i < 4; i = i + 1) got[i] = cause_logit[i*16 +: 16];
            compare_n(5, w, 4);

            if (score_abnormal !== e_z[w]) begin
                bad[6] = bad[6] + 1;
                if (shown[6] < 5) begin
                    $display("  [MISMATCH] z window %0d: RTL=%h exp=%h", w, score_abnormal, e_z[w]);
                    shown[6] = shown[6] + 1;
                end
            end

            if ({15'd0, label} !== e_label[w])
                bad[7] = bad[7] + 1;

            if ({14'd0, cause_index} !== e_cause[w])
                bad[8] = bad[8] + 1;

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

        $display("====================================================");
        $display(" Taylor Attention core check: %0d windows", n);
        for (s = 0; s < 9; s = s + 1)
            $display("  %0s : mismatched windows %0d / %0d  %0s",
                     sname[s], bad[s], n, (bad[s] == 0) ? "PASS" : "FAIL");

        avg_latency_cycles = lat_sum * 1.0 / n;
        $display("");
        $display("[CORE LATENCY] Min %0d / Avg %.2f / Max %0d clocks (window_ready -> classify_done)",
                 lat_min, avg_latency_cycles, lat_max);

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