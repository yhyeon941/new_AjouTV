module uart_rx (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        rx,
    output reg  [7:0]  data_out,
    output reg         data_valid
);

    localparam CLKS_PER_BIT = 868;
    localparam HALF_BIT     = 434;

    localparam IDLE          = 3'd0;
    localparam RX_START_BIT  = 3'd1;
    localparam RX_DATA_BITS  = 3'd2;
    localparam RX_STOP_BIT   = 3'd3;
    localparam DONE          = 3'd4;

    reg [2:0]  state;
    reg [9:0]  clk_count;
    reg [2:0]  bit_index;
    reg [7:0]  rx_shift;

    reg rx_sync1, rx_sync2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_sync1 <= 1'b1;
            rx_sync2 <= 1'b1;
        end else begin
            rx_sync1 <= rx;
            rx_sync2 <= rx_sync1;
        end
    end

    // FSM
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= IDLE;
            clk_count  <= 10'd0;
            bit_index  <= 3'd0;
            rx_shift   <= 8'd0;
            data_out   <= 8'd0;
            data_valid <= 1'b0;
        end else begin
            data_valid <= 1'b0;

            case (state)
                IDLE: begin
                    clk_count <= 10'd0;
                    bit_index <= 3'd0;
                    if (rx_sync2 == 1'b0)
                        state <= RX_START_BIT;
                end

                RX_START_BIT: begin
                    if (clk_count == HALF_BIT) begin
                        clk_count <= 10'd0;
                        if (rx_sync2 == 1'b0)
                            state <= RX_DATA_BITS;
                        else
                            state <= IDLE;
                    end else begin
                        clk_count <= clk_count + 10'd1;
                    end
                end

                RX_DATA_BITS: begin
                    if (clk_count == CLKS_PER_BIT - 1) begin
                        clk_count <= 10'd0;
                        rx_shift[bit_index] <= rx_sync2;
                        if (bit_index == 3'd7)
                            state <= RX_STOP_BIT;
                        else
                            bit_index <= bit_index + 3'd1;
                    end else begin
                        clk_count <= clk_count + 10'd1;
                    end
                end

                RX_STOP_BIT: begin
                    if (clk_count == CLKS_PER_BIT - 1) begin
                        clk_count <= 10'd0;
                        state     <= DONE;
                    end else begin
                        clk_count <= clk_count + 10'd1;
                    end
                end

                DONE: begin
                    data_out   <= rx_shift;
                    data_valid <= 1'b1;
                    state      <= IDLE;
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
