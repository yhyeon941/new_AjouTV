# ModelSim: tb_top 전체 통합 시뮬레이션
# UART -> sliding_window -> attention -> classifier -> 출력

set _s [info script]
if {$_s eq ""} {
    set SIM_DIR [pwd]
} else {
    set SIM_DIR [file dirname [file normalize $_s]]
}

set REPO [file normalize [file join $SIM_DIR ..]]
set KIT  [file join $REPO python kit_fixed]

# RTL과 테스트벤치 소스
set SRC [list \
    $REPO/rtl/sensor_interface/uart_rx.v \
    $REPO/rtl/sensor_interface/input_scaler.v \
    $REPO/rtl/sliding_window/sliding_window.v \
    $REPO/rtl/attention_engine/qkv_transform.v \
    $REPO/rtl/attention_engine/score_compute.v \
    $REPO/rtl/attention_engine/softmax_lut.v \
    $REPO/rtl/attention_engine/attn_output.v \
    $REPO/rtl/classifier/fc_layer.v \
    $REPO/rtl/classifier/argmax.v \
    $REPO/rtl/classifier/cause_identifier.v \
    $REPO/rtl/output_interface/led_controller.v \
    $REPO/rtl/output_interface/seven_seg.v \
    $REPO/rtl/output_interface/uart_tx.v \
    $REPO/rtl/control_fsm/main_sequencer.v \
    $REPO/rtl/top.v \
    $REPO/tb/tb_top.v \
]

# 기존 시뮬레이션을 닫기 전에 소스 경로 확인
foreach src $SRC {
    if {![file isfile $src]} {
        error "Verilog source file not found: $src"
    }
}

catch {quit -sim}

# RTL의 $readmemh("파일명", ...)가 kit_fixed의 .mem을 읽도록 설정
cd $KIT

# 이번 시뮬레이션의 work를 kit_fixed/work로 명시
set WORK_DIR [file join $KIT work]
if {[file isdirectory $WORK_DIR]} {
    vmap work $WORK_DIR
    vdel -lib work -all
}
vlib $WORK_DIR
vmap work $WORK_DIR

# Verilog 소스 전체 컴파일 및 실행
vlog -work work {*}$SRC
vsim work.tb_top
run -all