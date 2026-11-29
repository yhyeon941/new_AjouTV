`timescale 1ns / 1ps
// 직접 지정한 입력의 결과를 파형으로 확인
module tb_softmax_lut;

    // 입출력 신호 선언
    reg                clk;
    reg                rst_n;
    reg                start;
    reg  signed [255:0] score;
    wire signed [255:0] attn_weight;
    wire               done;

    // DUT 연결
    softmax_lut dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .score(score),
        .attn_weight(attn_weight),
        .done(done)
    );

    // 클럭 생성 (100MHz)
    always #5 clk = ~clk;

    // 테스트 시나리오
    integer i, j;

    initial begin
        clk   = 0;
        rst_n = 0;
        start = 0;

        // 입력 버스의 16개 원소 전체 초기화
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                score[(i*4+j)*16 +: 16] = 16'h0000;
            end
        end

        #20 rst_n = 1;

        // DUT는 각 원소에서 해당 행의 최댓값을 뺀 후 EXP 인덱스를 계산한다.
        // 아래 수치는 16비트 입력의 signed 정수 표현 기준이다.

        // score[0][0] = 16: 행 최댓값이므로 차이 0 -> 인덱스 255
        score[15:0] = 16'h0010;

        // score[0][1] = -1: 차이 -17 -> 255 - (17 >> 3) = 253
        score[31:16] = 16'hFFFF;

        // score[1][0] = 32767: 행 최댓값이므로 인덱스 255
        // 같은 행의 나머지 세 원소는 0이므로 차이 -32767 -> 인덱스 0
        score[79:64] = 16'h7FFF;

        #10 start = 1;
        #10 start = 0;

        // done 또는 200클럭 타임아웃 중 먼저 발생한 조건에서 대기 종료
        begin : wait_for_done
            fork
                begin
                    wait (done === 1'b1);
                    disable wait_for_done;
                end

                begin
                    repeat (200) @(negedge clk);
                    disable wait_for_done;
                end
            join
        end

        if (done === 1'b1) begin
            #20 $display("Softmax LUT 계산 완료! 파형 창에서 결과를 확인하세요.");
        end else begin
            $display("에러: 타임아웃 발생! 200클럭 동안 done이 올라오지 않았습니다.");
        end

        $stop;
    end

endmodule