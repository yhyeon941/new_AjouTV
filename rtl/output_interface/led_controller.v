module led_controller (
    input  wire        label,
    input  wire [1:0]  cause_index,
    output reg  [3:0]  led
);

    always @(*) begin
        if (label)
            led = 4'b0001 << cause_index;
        else
            led = 4'b0000;
    end

endmodule
