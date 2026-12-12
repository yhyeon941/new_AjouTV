set _s [info script]
if {$_s eq ""} { set SIM_DIR [pwd] } else { set SIM_DIR [file dirname [file normalize $_s]] }
set REPO [file normalize "$SIM_DIR/.."]
set KIT  "$REPO/python/kit_taylor_dk4"
set MEMD "$SIM_DIR/mem"
set RUN  "$SIM_DIR/taylor_run"

if {![file exists "$KIT/vec_n.mem"]} { echo "(ERROR) kit not found: $KIT"; return }

catch {quit -sim}
file mkdir $MEMD
file mkdir $RUN
foreach f [glob -nocomplain -directory $KIT *.mem] { file copy -force $f $MEMD }

cd $RUN
if {[file exists work]} { vdel -lib work -all }
vlib work
vmap work work

set SRC [list \
  $REPO/rtl/control_fsm/main_sequencer.v \
  $REPO/rtl/attention_engine/qkv_transform.v \
  $REPO/rtl/attention_engine/score_compute.v \
  $REPO/rtl/attention_engine/attn_output.v \
  $REPO/rtl/classifier/fc_layer.v \
  $REPO/rtl/classifier/argmax.v ]

foreach src $SRC {
    if {![file isfile $src]} { error "Verilog source file not found: $src" }
}

vlog {*}$SRC $REPO/tb/tb_core_taylor.v
vsim work.tb_core_taylor
run -all
quit -sim

cd $SIM_DIR
