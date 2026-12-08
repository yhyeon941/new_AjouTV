`timescale 1ns / 1ps

module fc_layer (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [255:0] attn_out,
    input  wire [255:0] x,
    output reg  [15:0]  score_abnormal,
    output reg  [1:0]   cause_index,
    output reg  [63:0]  cause_logit,
    output reg          done
);

    localparam [1:0] IDLE = 2'b00,
                     CALC = 2'b01,
                     DONE = 2'b10,
                     ARG  = 2'b11;

    reg [1:0] state, next_state;

    reg signed [15:0] w_fc     [0:15];
    reg signed [15:0] fc_extra [0:0];
    reg signed [15:0] u_w      [0:15];
    reg signed [15:0] u_b      [0:3];

    initial begin
        // ModelSim 경로
        $readmemh("../mem/fc_weights.mem", w_fc);
        $readmemh("../mem/fc_extra.mem",   fc_extra);
        $readmemh("../mem/cause_u.mem",    u_w);
        $readmemh("../mem/cause_b.mem",    u_b);

        // Vivado 경로
        // $readmemh("fc_weights.mem", w_fc);
        // $readmemh("fc_extra.mem",   fc_extra);
        // $readmemh("cause_u.mem",    u_w);
        // $readmemh("cause_b.mem",    u_b);
    end

    reg        [4:0]  idx;
    reg signed [35:0] mac_val;
    reg signed [33:0] cacc [0:3];      // 센서별 누산기
    reg signed [15:0] sq_reg;

    wire [15:0] f_sum =
        attn_out[idx[3:0]*16 +: 16] + x[idx[3:0]*16 +: 16];

    wire signed [31:0] sq_full = $signed(f_sum) * $signed(f_sum);
    wire signed [31:0] sq_rnd  = sq_full + 32'sd128;

    wire [3:0] prev = idx[3:0] - 4'd1;

    wire signed [35:0] mac_r = mac_val + 36'sd128;

    wire signed [33:0] cacc_r0 = cacc[0] + 34'sd128;
    wire signed [33:0] cacc_r1 = cacc[1] + 34'sd128;
    wire signed [33:0] cacc_r2 = cacc[2] + 34'sd128;
    wire signed [33:0] cacc_r3 = cacc[3] + 34'sd128;

    reg signed [15:0] cl_reg [0:3];

    reg [1:0] best01_idx, best23_idx, best_idx;
    reg signed [15:0] best01_val, best23_val;

    always @* begin
        if (cl_reg[0] >= cl_reg[1]) begin
            best01_val = cl_reg[0];
            best01_idx = 2'd0;
        end else begin
            best01_val = cl_reg[1];
            best01_idx = 2'd1;
        end

        if (cl_reg[2] >= cl_reg[3]) begin
            best23_val = cl_reg[2];
            best23_idx = 2'd2;
        end else begin
            best23_val = cl_reg[3];
            best23_idx = 2'd3;
        end

        if (best01_val >= best23_val)
            best_idx = best01_idx;
        else
            best_idx = best23_idx;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin : reset_regs
            integer s;

            state          <= IDLE;
            idx            <= 5'd0;
            mac_val        <= 36'sd0;
            sq_reg         <= 16'sd0;
            score_abnormal <= 16'd0;
            cause_index    <= 2'd0;
            cause_logit    <= 64'd0;
            done           <= 1'b0;

            for (s = 0; s < 4; s = s + 1) begin
                cacc[s]   <= 34'sd0;
                cl_reg[s] <= 16'sd0;
            end
        end else begin
            state <= next_state;

            case (state)
                IDLE: begin : idle_clear
                    integer s;

                    done    <= 1'b0;
                    idx     <= 5'd0;
                    mac_val <= 36'sd0;

                    for (s = 0; s < 4; s = s + 1)
                        cacc[s] <= 34'sd0;
                end

                CALC: begin
                    if (idx != 5'd0) begin
                        mac_val        <= mac_val + ($signed(sq_reg) * w_fc[prev]);
                        cacc[prev[3:2]] <= cacc[prev[3:2]] + ($signed(sq_reg) * u_w[prev]);
                    end

                    sq_reg <= sq_rnd[23:8];
                    idx    <= idx + 5'd1;
                end

                DONE: begin
                    score_abnormal <= $signed(mac_r[23:8]) + fc_extra[0];

                    cl_reg[0] <= $signed(cacc_r0[23:8]) + u_b[0];
                    cl_reg[1] <= $signed(cacc_r1[23:8]) + u_b[1];
                    cl_reg[2] <= $signed(cacc_r2[23:8]) + u_b[2];
                    cl_reg[3] <= $signed(cacc_r3[23:8]) + u_b[3];
                end

                ARG: begin
                    cause_index <= best_idx;
                    cause_logit <= {cl_reg[3], cl_reg[2], cl_reg[1], cl_reg[0]};
                    done        <= 1'b1;
                end

                default: ;
            endcase
        end
    end

    always @* begin
        next_state = state;

        case (state)
            IDLE: begin
                if (start)
                    next_state = CALC;
            end

            CALC: begin
                if (idx == 5'd16)
                    next_state = DONE;
            end

            DONE:    next_state = ARG;
            ARG:     next_state = IDLE;
            default: next_state = IDLE;
        endcase
    end

endmodule