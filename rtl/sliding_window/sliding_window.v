module sliding_window (
    input  wire        clk,
    input  wire        rst_n,

    input  wire [15:0] sensor_data,
    input  wire        data_valid,

    output reg [16*16-1:0] window,
    output reg         window_ready
);

    reg [1:0] sensor_cnt;
    reg [2:0] time_filled;
    reg [15:0] sensor_buf [0:3];

    integer i, j;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sensor_cnt   <= 2'd0;
            time_filled  <= 3'd0;
            window_ready <= 1'b0;
            window <= {16*16{1'b0}};

            for (i = 0; i < 4; i = i + 1) begin
                sensor_buf[i] <= 16'd0;
            end

        end else begin
            window_ready <= 1'b0;

            if (data_valid) begin
                sensor_buf[sensor_cnt] <= sensor_data;

                if (sensor_cnt == 2'd3) begin
                    for (i = 0; i < 4; i = i + 1) begin
                        for (j = 0; j < 3; j = j + 1) begin
                            window[(i*4+j)*16 +: 16] <= window[(i*4+j+1)*16 +: 16];
                        end
                    end

                    window[(0*4+3)*16 +: 16] <= sensor_buf[0];
                    window[(1*4+3)*16 +: 16] <= sensor_buf[1];
                    window[(2*4+3)*16 +: 16] <= sensor_buf[2];
                    window[(3*4+3)*16 +: 16] <= sensor_data;

                    sensor_cnt <= 2'd0;

                    if (time_filled < 3'd4)
                        time_filled <= time_filled + 3'd1;

                    if (time_filled >= 3'd3)
                        window_ready <= 1'b1;

                end else begin

                    sensor_cnt <= sensor_cnt + 2'd1;

                end
            end
        end
    end

endmodule