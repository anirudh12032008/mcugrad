# Macros needed by paper/sections/*.tex

Format: `\MacroName = <source file>:<row selector>:<column>, format`.
`kb` = bytes/1024 rounded to 0 dp with thousands separator (make_tables `num(..., "kb")`);
`int` = thousands-separated integer; `pct` = 100*fraction, 2 dp; `pct1` = 1 dp percentage.
Rows marked `(no CSV)` are today only in a milestone .md or a captured log; a bench script
should emit a CSV for them before make_tables.py picks them up.

## device_results.tex — from results/device.csv
\FlashRpMnistCnn = results/device.csv:board=rp2040,runtime=mcugrad,model=mnist_cnn:flash_bytes, kb
\StaticRamRpMnistCnn = results/device.csv:board=rp2040,runtime=mcugrad,model=mnist_cnn:static_ram_bytes, kb
\FlashRpCifarMobilenetRandinit = results/device.csv:board=rp2040,runtime=mcugrad,model=cifar_mobilenet_randinit:flash_bytes, kb
\StaticRamRpCifarMobilenetRandinit = results/device.csv:board=rp2040,runtime=mcugrad,model=cifar_mobilenet_randinit:static_ram_bytes, kb

## device_results.tex — from results/device_tflm_pending.csv
\FlashRpTflmMnistCnn = results/device_tflm_pending.csv:board=rp2040,runtime=tflm,model=mnist_cnn:flash_bytes, kb
\StaticRamRpTflmMnistCnn = results/device_tflm_pending.csv:board=rp2040,runtime=tflm,model=mnist_cnn:static_ram_bytes, kb

## device_results.tex — from results/sizes/*.size (size -A, section rows; no CSV)
\TextRpMnistCnn = results/sizes/rp2040_mnist_cnn.size:section=.text:size, kb
\TextRpTflmMnistCnn = results/sizes/tflm/rp2040_mnist_cnn.size:section=.text:size, kb
\StaticRamRpTflmMnistCnnTightArena = results/sizes/tflm/rp2040_mnist_cnn.tight-arena-10368.size:collect_static.parse_size():static_ram_bytes, kb

## device_results.tex — from host TFLM logs (results/logs/host/*.log, parse_uart.py; no CSV)
\HostTflmArenaMnistCnn = results/logs/host/tflm_host_mnist_cnn.log:MCUGRAD_RESULT:arena_bytes, int
\HostTflmArenaCifarMobilenet = results/logs/host/tflm_host_cifar_mobilenet.log:MCUGRAD_RESULT:arena_bytes, int
\HostTflmAccCifarMobilenet = results/logs/host/tflm_host_cifar_mobilenet.log:MCUGRAD_RESULT:accuracy, pct

## device_results.tex — TFLM vs mcugrad per-logit agreement (results/MILESTONE_8.md table; no CSV)
\TflmLogitElemsN = (no CSV) MILESTONE_8.md "Accuracy and per-image agreement":model=mnist_cnn:n*10 logit elements, int
\TflmLogitDiffMnistCnn = (no CSV) MILESTONE_8.md agreement table:model=mnist_cnn:differing logit elements, int
\TflmLogitDiffCifarMobilenet = (no CSV) MILESTONE_8.md agreement table:model=cifar_mobilenet:differing logit elements, int
\TflmLogitDiffImagesCifarMobilenet = (no CSV) MILESTONE_8.md agreement table:model=cifar_mobilenet:n_images - images with identical int8 logits, int
\TflmMaxAbsDiffCifarMobilenet = (no CSV) MILESTONE_8.md agreement table:model=cifar_mobilenet:max abs diff, int

## device_results.tex + ablations — from results/planner.csv (already in numbers.tex)
\ArenaMnistCnn = results/planner.csv:model=mnist_cnn,strategy=hill_climb:peak_bytes, int
\ArenaCifarMobilenet = results/planner.csv:model=cifar_mobilenet,strategy=hill_climb:peak_bytes, int
\ArenaNoPlannerMnistCnn = results/planner.csv:model=mnist_cnn,strategy=no_planner:peak_bytes, int
\ArenaNoPlannerCifarMobilenet = results/planner.csv:model=cifar_mobilenet,strategy=no_planner:peak_bytes, int
\PlannerSavingPctMnistCnn = results/planner.csv:model=mnist_cnn:100*(no_planner.peak_bytes - hill_climb.peak_bytes)/no_planner.peak_bytes, pct1
\PlannerSavingPctCifarMobilenet = results/planner.csv:model=cifar_mobilenet:100*(no_planner.peak_bytes - hill_climb.peak_bytes)/no_planner.peak_bytes, pct1

## ablations — fusion off (results/ABLATIONS.md, bench/bench_ablations.py; no CSV)
\ArenaNoFusionMnistCnn = (no CSV) ABLATIONS.md fusion table:model=mnist_cnn,knob=fusion off:arena, int
\ArenaNoFusionCifarMobilenet = (no CSV) ABLATIONS.md fusion table:model=cifar_mobilenet,knob=fusion off:arena, int
\FusionOffArenaPctMnistCnn = (no CSV) ABLATIONS.md:model=mnist_cnn:100*(arena_off/arena_on - 1), pct1
\FusionOffArenaPctCifarMobilenet = (no CSV) ABLATIONS.md:model=cifar_mobilenet:100*(arena_off/arena_on - 1), pct1

## IR and training macros
## ir_results.tex — from results/ir.csv (row selector model,stage)
\IrMnistCnnN = results/ir.csv:model=mnist_cnn,stage=traced:n_images, int
\IrCifarMobilenetN = results/ir.csv:model=cifar_mobilenet,stage=traced:n_images, int
\IrCifarMobilenetRandinitN = results/ir.csv:model=cifar_mobilenet_randinit,stage=traced:n_images, int
\IrMnistCnnNodesTraced = results/ir.csv:model=mnist_cnn,stage=traced:n_nodes, int
\IrMnistCnnNodesDce = results/ir.csv:model=mnist_cnn,stage=dce:n_nodes, int
\IrMnistCnnConstsTraced = results/ir.csv:model=mnist_cnn,stage=traced:n_consts, int
\IrMnistCnnConstsDce = results/ir.csv:model=mnist_cnn,stage=dce:n_consts, int
\IrCifarMobilenetNodesTraced = results/ir.csv:model=cifar_mobilenet,stage=traced:n_nodes, int
\IrCifarMobilenetNodesDce = results/ir.csv:model=cifar_mobilenet,stage=dce:n_nodes, int
\IrCifarMobilenetConstsTraced = results/ir.csv:model=cifar_mobilenet,stage=traced:n_consts, int
\IrCifarMobilenetConstsDce = results/ir.csv:model=cifar_mobilenet,stage=dce:n_consts, int
\IrMnistCnnFoldBnMismatch = results/ir.csv:model=mnist_cnn,stage=fold_bn:bitexact_mismatches, int
\IrMnistCnnDceMismatch = results/ir.csv:model=mnist_cnn,stage=dce:bitexact_mismatches, int
\IrCifarMobilenetFoldBnMismatch = results/ir.csv:model=cifar_mobilenet,stage=fold_bn:bitexact_mismatches, int
\IrCifarMobilenetFuseMismatch = results/ir.csv:model=cifar_mobilenet,stage=fuse:bitexact_mismatches, int
\IrCifarMobilenetRandinitFoldBnMismatch = results/ir.csv:model=cifar_mobilenet_randinit,stage=fold_bn:bitexact_mismatches, int
\IrCifarMobilenetRandinitFuseMismatch = results/ir.csv:model=cifar_mobilenet_randinit,stage=fuse:bitexact_mismatches, int
\IrMnistCnnDceMaxRelErr = results/ir.csv:model=mnist_cnn,stage=dce:max_rel_err, sci (1 dp, as $a.b\times10^{-k}$)
\IrCifarMobilenetDceMaxRelErr = results/ir.csv:model=cifar_mobilenet,stage=dce:max_rel_err, sci (1 dp)
\IrCifarMobilenetRandinitDceMaxRelErr = results/ir.csv:model=cifar_mobilenet_randinit,stage=dce:max_rel_err, sci (1 dp; defined for symmetry, not cited yet)

## training.tex — from results/train_curves.csv (digits spelled out as in make_tables.py numbers())
\TrainCifarOneZeroSgdSZeroBestEpoch = results/train_curves.csv:run=cifar10-sgd-s0,argmax(val_acc):epoch, int
\TrainCifarOneZeroSgdSZeroFinalTrainAcc = results/train_curves.csv:run=cifar10-sgd-s0,max(epoch):train_acc, pct
\TrainCifarOneZeroSgdSZeroWallHours = results/train_curves.csv:run=cifar10-sgd-s0,max(epoch):wall_s, /3600, 1 dp
\TrainMnistSgdSZeroWallHours = results/train_curves.csv:run=mnist-sgd-s0,max(epoch):wall_s, /3600, 1 dp

## table body
paper/sections/ir_passes_table.tex: new make_tables writer `ir_passes(read("ir.csv"))`, columns
model, stage, n_nodes, n_consts, bitexact_mismatches, max_rel_err (sci 1 dp), argmax_agree/n_images;
PENDING row if ir.csv is missing.
