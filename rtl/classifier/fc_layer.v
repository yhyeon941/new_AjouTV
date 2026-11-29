`timescale 1ns / 1ps

/* res_square 적용:
   f[i]  = attn_out[i] + x[i]                (Q8.8, 16비트 wrap)
   sq[i] = (f[i] * f[i])[23:8]               (Q8.8)
   z     = (sum_i sq[i] * w_fc[i])[23:8] + b (Q8.8, 16비트 wrap)*/

module fc_layer (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [255:0] attn_out,
    input  wire [255:0] x,              // qkv_transform에 들어간 것과 같은 window
    output reg  [15:0]  score_abnormal,
    output reg          done
);

    localparam [1:0] IDLE = 2'b00,
                     CALC = 2'b01,
                     DONE = 2'b10;

    reg [1:0] state, next_state;

    reg signed [15:0] w_fc     [0:15];
    reg signed [15:0] fc_extra [0:0];   // fc_extra[0] = 바이어스 b

    initial begin
        // ModelSim 경로
        $readmemh("../mem/fc_weights.mem", w_fc);
        $readmemh("../mem/fc_extra.mem",   fc_extra);

        // Vivado 경로
        // $readmemh("fc_weights.mem", w_fc);
        // $readmemh("fc_extra.mem",   fc_extra);
    end

    reg        [4:0]  idx;
    reg signed [35:0] mac_val;
    reg signed [15:0] sq_reg;

    // 1단: 같은 위치의 attn_out과 x를 16비트로 더한 후 signed 제곱
    wire [15:0] f_sum =
        attn_out[idx[3:0]*16 +: 16] + x[idx[3:0]*16 +: 16];

    wire signed [31:0] sq_full = $signed(f_sum) * $signed(f_sum);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= IDLE;
            idx            <= 5'd0;
            mac_val        <= 36'sd0;
            sq_reg         <= 16'sd0;
            score_abnormal <= 16'd0;
            done           <= 1'b0;
        end else begin
            state <= next_state;

            case (state)
                IDLE: begin
                    done    <= 1'b0;
                    idx     <= 5'd0;
                    mac_val <= 36'sd0;
                end

                CALC: begin
                    // 2단: 직전 클럭의 제곱값과 해당 가중치를 곱해 누적
                    if (idx != 5'd0)
                        mac_val <= mac_val + ($signed(sq_reg) * w_fc[idx - 5'd1]);

                    // 1단: 이번 원소의 제곱값 저장
                    sq_reg <= sq_full[23:8];
                    idx    <= idx + 5'd1;
                end

                DONE: begin
                    // Q8.8 복원 후 바이어스 가산 (16비트 wrap)
                    score_abnormal <= $signed(mac_val[23:8]) + fc_extra[0];
                    done           <= 1'b1;
                end

                default: ;
            endcase
        end
    end

    // 다음 상태 결정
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

            DONE:    next_state = IDLE;
            default: next_state = IDLE;
        endcase
    end

endmodule