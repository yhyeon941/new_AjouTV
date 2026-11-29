module input_scaler (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [7:0]  data_in,       
    input  wire        data_valid,
    output reg  [15:0] scaled_out,    // Q8.8
    output reg         scaled_valid
);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            scaled_out   <= 16'd0;
            scaled_valid <= 1'b0;
        end else begin
            scaled_valid <= 1'b0;
            if (data_valid) begin
                scaled_out   <= {{4{data_in[7]}}, data_in, 4'b0000};
                scaled_valid <= 1'b1;
            end
        end
    end

endmodule