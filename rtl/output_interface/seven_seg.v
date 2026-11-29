`timescale 1ns / 1ps

module seven_seg_controller (
    input  wire       clk,
    output reg  [6:0] seg,
    output reg  [3:0] an,
    output wire       dp
);

    reg [15:0] refresh_count = 16'd0;

    always @(posedge clk) begin
        refresh_count <= refresh_count + 16'd1;
    end

    wire [1:0] digit_sel = refresh_count[15:14];

    assign dp = 1'b1;

    always @(*) begin
        an  = 4'b1111;
        seg = 7'b1111111;

        case (digit_sel)
            2'd0: begin
                an  = 4'b1110;
                seg = 7'b1000001; // U
            end

            2'd1: begin
                an  = 4'b1101;
                seg = 7'b1000000; // O
            end

            2'd2: begin
                an  = 4'b1011;
                seg = 7'b1100001; // J
            end

            2'd3: begin
                an  = 4'b0111;
                seg = 7'b0001000; // A
            end
        endcase
    end

endmodule
