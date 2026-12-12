module top (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       rx,
    output wire       tx,
    output wire [3:0] led,

    output wire [6:0] seg,
    output wire [3:0] an,
    output wire       dp
);

    wire [7:0]  uart_data_out;
    wire        uart_data_valid;
    wire [15:0] scaled_out;
    wire        scaled_valid;

    wire [255:0] window;
    wire         window_ready;

    wire [255:0] q;
    wire [255:0] k;
    wire [255:0] v;
    wire         qkv_done;

    wire signed [255:0] attn_weight;
    wire                score_done;

    wire [255:0] attn_out;
    wire         attn_done;

    wire [15:0] score_abnormal;
    wire [63:0] cause_logit;
    wire        classify_done;

    wire label;

    wire [71:0] col_sum = {2'b00, cause_logit[63:48], 2'b00, cause_logit[47:32],
                           2'b00, cause_logit[31:16], 2'b00, cause_logit[15:0]};
    wire [1:0]  cause_index;

    wire tx_done;

    wire       attn_start;
    wire       classify_start;
    wire       tx_start;
    wire [2:0] fsm_state;

    seven_seg_controller u_seven_seg (
        .clk(clk),
        .seg(seg),
        .an(an),
        .dp(dp)
    );

    uart_rx u_uart_rx (
        .clk(clk),
        .rst_n(rst_n),
        .rx(rx),
        .data_out(uart_data_out),
        .data_valid(uart_data_valid)
    );

    input_scaler u_input_scaler (
        .clk(clk),
        .rst_n(rst_n),
        .data_in(uart_data_out),
        .data_valid(uart_data_valid),
        .scaled_out(scaled_out),
        .scaled_valid(scaled_valid)
    );

    sliding_window u_sliding_window (
        .clk(clk),
        .rst_n(rst_n),
        .sensor_data(scaled_out),
        .data_valid(scaled_valid),
        .window(window),
        .window_ready(window_ready)
    );

    qkv_transform u_qkv_transform (
        .clk(clk),
        .rst_n(rst_n),
        .start(attn_start),
        .x(window),
        .q(q),
        .k(k),
        .v(v),
        .done(qkv_done)
    );

    score_compute u_score_compute (
        .clk(clk),
        .rst_n(rst_n),
        .start(qkv_done),
        .q(q),
        .k(k),
        .attn_weight(attn_weight),
        .done(score_done)
    );

    attn_output u_attn_output (
        .clk(clk),
        .rst_n(rst_n),
        .start(score_done),
        .attn_weight(attn_weight),
        .v(v),
        .attn_out(attn_out),
        .done(attn_done)
    );

    fc_layer u_fc_layer (
        .clk(clk),
        .rst_n(rst_n),
        .start(classify_start),
        .attn_out(attn_out),
        .x(window),
        .score_abnormal(score_abnormal),
        .cause_index(cause_index),
        .cause_logit(cause_logit),
        .done(classify_done)
    );

    argmax u_argmax (
        .score_abnormal(score_abnormal),
        .label(label)
    );

    led_controller u_led_controller (
        .label(label),
        .cause_index(cause_index),
        .led(led)
    );

    uart_tx u_uart_tx (
        .cause_index(cause_index),
        .clk(clk),
        .rst_n(rst_n),
        .start(tx_start),
        .label(label),
        .col_sum(col_sum),
        .tx(tx),
        .done(tx_done)
    );

    main_sequencer u_main_sequencer (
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

endmodule