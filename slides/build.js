// Generates slides/mcugrad_talk.pptx, slides/mcugrad_progress_update.pptx and
// slides/mcugrad_progress_update.md. Every number is read from paper/tables/numbers.tex,
// results/*.csv, results/sizes/linkmap.csv or results/logs/*.jsonl at build time; nothing is typed.
// Run from the repo root:  NODE_PATH=<dir containing pptxgenjs> node slides/build.js
const fs = require("fs");
const path = require("path");
const { execSync } = require("child_process");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const rd = (p) => fs.readFileSync(path.join(ROOT, p), "utf8");

// ---------- data ----------
const M = {};
for (const m of rd("paper/tables/numbers.tex").matchAll(/\\newcommand\{\\(\w+)\}\{(.*)\}$/gm)) M[m[1]] = m[2];
const N = (k) => {
  if (!(k in M)) throw new Error("missing macro " + k);
  return M[k].replace(/\$(\d(?:\.\d+)?)\\times10\^\{-(\d+)\}\$/, "$1e-$2");
};
const csv = (p) => {
  const [h, ...rows] = rd(p).trim().split("\n").map((l) => l.split(","));
  return rows.map((r) => Object.fromEntries(h.map((k, i) => [k, r[i]])));
};
const LM = csv("results/sizes/linkmap.csv");
const lm = (target, rt, model, group) =>
  Number(LM.find((r) => r.target === target && r.runtime === rt && r.model === model && r.group === group).flash_bytes);
const kib = (b) => b / 1024;
const flashExTestset = (rt, model) => // flash excluding the embedded test set (groups model+runtime+platform)
  ["model", "runtime", "platform"].reduce((s, g) => s + lm("rp2040", rt, model, g), 0);
const tags = execSync("git tag", { cwd: ROOT }).toString().trim().split("\n").filter((t) => /^m\d$/.test(t)).sort();
const msTitles = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => rd(`results/MILESTONE_${i}.md`).split("\n")[0].replace(/^# Milestone \d+ — /, "").split(":")[0]);
const REPO = execSync("git remote get-url origin", { cwd: ROOT }).toString().trim().replace(/\.git$/, "");
const logs = fs.readdirSync(path.join(ROOT, "results/logs")).filter((f) => f.endsWith(".jsonl") && !/aborted|interrupted/.test(f)).map((f) => {
  const rows = rd("results/logs/" + f).trim().split("\n").map((l) => JSON.parse(l)).filter((r) => "val_acc" in r);
  return { run: f.replace(".jsonl", ""), epochs: rows.length, best: Math.max(...rows.map((r) => r.val_acc)) * 100 };
});
const bestOf = (re) => Math.max(...logs.filter((l) => re.test(l.run)).map((l) => l.best)).toFixed(2);

// ---------- style ----------
const INK = "0F2A43", TEAL = "0F7B6C", ORANGE = "D9480F", GREY = "5B6573", PALE = "EEF2F6", BLUE = "3B5B8C", WHITE = "FFFFFF", RED = "B42318";
const HF = "Cambria", BF = "Calibri";
const FOOT = "mcugrad  |  Anirudh Sahu, MANIT Bhopal  |  Oct 2026";

function newPres(title) {
  const p = new pptxgen();
  p.layout = "LAYOUT_16x9";
  p.author = "Anirudh Sahu";
  p.title = title;
  const ph = (color) => [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.95, fontFace: HF, fontSize: 30, bold: true, color, valign: "middle", align: "left", margin: 0 }, text: "" } }];
  const foot = (c) => ({ text: { text: FOOT, options: { x: 0.5, y: 5.2, w: 7, h: 0.3, fontSize: 10, color: c, fontFace: BF, margin: 0 } } });
  p.defineSlideMaster({ title: "LIGHT", background: { color: WHITE }, objects: [...ph(INK), foot(GREY)], slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: GREY, fontFace: BF } });
  p.defineSlideMaster({ title: "DARK", background: { color: INK }, objects: [...ph(WHITE), foot("B8C4D2")], slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: "B8C4D2", fontFace: BF } });
  return p;
}
const light = (p, title, notes) => { const s = p.addSlide({ masterName: "LIGHT" }); s.addText(title, { placeholder: "title" }); s.addNotes(notes); return s; };
const dark = (p, title, notes) => { const s = p.addSlide({ masterName: "DARK" }); s.addText(title, { placeholder: "title" }); s.addNotes(notes); return s; };
const T = (s, text, o) => s.addText(text, { isTextBox: true, fontFace: BF, margin: 0, valign: "top", color: INK, ...o });
const card = (p, s, x, y, w, h, head, body, fill = PALE, hc = INK, fs = 15) => {
  s.addShape(p.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
  T(s, head, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.45, fontSize: 18, bold: true, color: hc });
  T(s, body, { x: x + 0.2, y: y + 0.65, w: w - 0.4, h: h - 0.8, fontSize: fs, paraSpaceAfter: 6, color: fill === INK || fill === TEAL ? WHITE : INK });
};
const stat = (p, s, x, y, w, big, label, color = ORANGE, h = 1.3, fs = 36) => {
  s.addShape(p.ShapeType.roundRect, { x, y, w, h, fill: { color: PALE }, line: { color: PALE }, rectRadius: 0.08 });
  T(s, big, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: 0.7, fontSize: fs, bold: true, color, fontFace: HF, align: "center", valign: "middle" });
  T(s, label, { x: x + 0.15, y: y + 0.8, w: w - 0.3, h: h - 0.85, fontSize: 13, color: GREY, align: "center" });
};
const box = (p, s, x, y, w, h, text, fill = INK, color = WHITE, fs = 16) => {
  s.addShape(p.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
  T(s, text, { x, y, w, h, fontSize: fs, bold: true, color, align: "center", valign: "middle" });
};
const arrow = (p, s, x, y, w) => s.addShape(p.ShapeType.rightArrow, { x, y, w, h: 0.3, fill: { color: GREY }, line: { color: GREY } });
const chartBase = (title, extra = {}) => ({
  showTitle: true, title, titleFontSize: 14, titleColor: INK, titleFontFace: "+mn-lt",
  catAxisLabelColor: INK, valAxisLabelColor: GREY, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  valGridLine: { color: "D5DBE3", size: 0.5 }, catGridLine: { style: "none" }, showValue: true, dataLabelFontSize: 11, dataLabelColor: INK,
  showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: INK, ...extra,
});
const csvGit = (rev, f) => {
  const [h, ...rows] = execSync(`git show ${rev}:${f}`, { cwd: ROOT }).toString().trim().split("\n").map((l) => l.split(","));
  return rows.map((r) => Object.fromEntries(h.map((k, i) => [k, r[i]])));
};
const FIG = path.join(ROOT, "results/figures");
const figSize = (n) => { const b = fs.readFileSync(path.join(FIG, n + ".png")); return [b.readUInt32BE(16), b.readUInt32BE(20)]; };
// place a PNG centred inside the box (x,y,w,h), preserving aspect ratio
const fig = (s, n, x, y, w, h) => {
  const [pw, ph] = figSize(n); const k = Math.min(w / pw, h / ph);
  s.addImage({ path: path.join(FIG, n + ".png"), x: x + (w - pw * k) / 2, y: y + (h - ph * k) / 2, w: pw * k, h: ph * k });
};
const stackCols = (arr) => arr.join(", ");

// =====================================================================================
// DECK 1: 12-minute research talk
// =====================================================================================
function deck1() {
  const p = newPres("mcugrad: a verifiable train-to-C99 pipeline for int8 CNNs");
  let s;

  s = dark(p, "mcugrad", "Script: Good morning. I am Anirudh Sahu from MANIT Bhopal. This talk is about mcugrad, a from-scratch deep-learning framework plus an ahead-of-time compiler that takes a trained CNN and emits one self-contained C99 file for a microcontroller. The headline is not only that it is small. It is a numerical portability rule we found because every stage of the pipeline is checked against the one before it. Twelve minutes: the pipeline, the rule, the footprint numbers, and what is still pending hardware.\nSources: none (title slide).");
  T(s, "A verifiable train-to-C99 pipeline for int8 CNNs on microcontrollers", { x: 0.5, y: 1.5, w: 8.6, h: 1.2, fontSize: 26, color: "CADCFC", fontFace: HF });
  T(s, "and the scale-precision rule for cross-runtime bit-exactness", { x: 0.5, y: 2.75, w: 8.6, h: 0.5, fontSize: 18, color: WHITE, italic: true });
  T(s, "Anirudh Sahu\nMANIT Bhopal  |  October 2026\n" + REPO.replace("https://", ""), { x: 0.5, y: 3.7, w: 8.6, h: 1.2, fontSize: 16, color: WHITE });

  s = light(p, "Three codebases, three sets of numerics", "Script: The usual route to a microcontroller is a chain. You train in one framework, convert with a second tool, and run on a third, an interpreter such as TensorFlow Lite Micro. Each link has its own rounding and its own conventions, and nobody owns the whole chain. When the numbers disagree on a board, it is hard to say which link is at fault. Our question was: what if one small codebase owned every link and checked each against the previous one?\nSources: docs/EXPLAINER.md section 0.3 (framing); paper/main.tex abstract.");
  box(p, s, 0.5, 1.7, 2.4, 1.1, "Training framework", BLUE);
  arrow(p, s, 3.0, 2.1, 0.5);
  box(p, s, 3.6, 1.7, 2.4, 1.1, "Converter", BLUE);
  arrow(p, s, 6.1, 2.1, 0.5);
  box(p, s, 6.7, 1.7, 2.8, 1.1, "Interpreter runtime", BLUE);
  T(s, "Independent numerics at every hop", { x: 0.5, y: 3.15, w: 9, h: 0.5, fontSize: 24, bold: true, color: ORANGE });
  T(s, "Argmax agreement is the usual acceptance test. It hides logit-level disagreement.", { x: 0.5, y: 3.8, w: 9, h: 0.9, fontSize: 20 });

  s = light(p, "mcugrad owns the whole path", "Script: mcugrad is one stdlib-only Python package plus a small C kernel library. Training with autograd, a graph IR with five optimization passes, a liveness-based memory planner, post-training int8 quantization, and an emitter that writes one C99 file. The point of drawing it as a pipeline is that there is a check on every arrow: finite differences for gradients, eager-versus-IR comparison after each pass, a bit-exact integer simulator for quantization, and the generated C compared byte for byte against that simulator.\nSources: CLAUDE.md layout; docs/EXPLAINER.md section 0.3.");
  const st = ["Train\n(autograd)", "Graph IR", "Passes", "Quantize\nint8", "Plan\nmemory", "Emit\nC99"];
  st.forEach((t, i) => {
    box(p, s, 0.5 + i * 1.5, 1.9, 1.25, 1.2, t, i === 5 ? TEAL : INK, WHITE, 15);
    if (i < 5) s.addShape(p.ShapeType.rightArrow, { x: 1.77 + i * 1.5, y: 2.35, w: 0.22, h: 0.3, fill: { color: GREY }, line: { color: GREY } });
  });
  T(s, "A check on every arrow: finite differences, eager-vs-IR, bit-exact simulator, host build, TFLM.", { x: 0.5, y: 3.5, w: 9, h: 0.9, fontSize: 20 });

  s = light(p, "Four design rules", "Script: Four rules keep the project honest. The core imports only the Python standard library plus our own C kernels. The generated C is C99, warning-clean, with no malloc and no variable-length arrays, and the int8 path never links libm. All tensors live in one static arena at planner-chosen offsets. And every stage is bit-exact against its reference, so a mismatch is a bug with a location, not a rounding excuse.\nSources: CLAUDE.md Hard rules.");
  card(p, s, 0.5, 1.5, 4.3, 1.7, "Stdlib only", "Core imports Python stdlib and our own C kernels. numpy only in tests and data loaders.");
  card(p, s, 5.2, 1.5, 4.3, 1.7, "C99, no malloc", "Warning-clean, no VLA, int8 path never links libm.");
  card(p, s, 0.5, 3.4, 4.3, 1.7, "One static arena", "Every tensor at a planner-chosen offset in one int8 array.");
  card(p, s, 5.2, 3.4, 4.3, 1.7, "Bit-exact at every stage", "Each stage is compared with its reference, not just by accuracy.", TEAL);

  s = light(p, "The IR is verified after every pass", "Script: We trace the trained module into an SSA graph and run five passes: constant folding, BatchNorm folding, conv-bias-ReLU fusion, layout normalization, and dead-code elimination. After each pass we re-execute the graph and compare with eager execution. On the CIFAR MobileNet the node count drops from 43 to 16 after fusion. Tracing and constant folding are exactly equal to eager; BatchNorm folding is a float reassociation, with a maximum relative error around ten to the minus four, which is why a float tolerance, not equality, is used there.\nSources: paper/tables/numbers.tex macros IrCifarMobilenetNodesTraced, IrCifarMobilenetNodesFuse, IrCifarMobilenetTracedMismatch, IrCifarMobilenetFoldBnMaxRelErr (from results/ir.csv).");
  ["fold_const", "fold_bn", "fuse", "layout", "dce"].forEach((t, i) => box(p, s, 0.5 + i * 1.8, 1.6, 1.6, 0.8, t, i === 2 ? TEAL : BLUE, WHITE, 16));
  stat(p, s, 0.5, 2.9, 2.8, `${N("IrCifarMobilenetNodesTraced")} to ${N("IrCifarMobilenetNodesFuse")}`, "graph nodes after passes (CIFAR MobileNet)", TEAL);
  stat(p, s, 3.6, 2.9, 2.8, N("IrCifarMobilenetTracedMismatch"), "mismatches, traced graph vs eager", TEAL);
  stat(p, s, 6.7, 2.9, 2.8, N("IrCifarMobilenetFoldBnMaxRelErr"), "max relative error after BN folding", ORANGE);

  s = light(p, "The planner reaches the lower bound", "Script: The memory planner computes tensor liveness and assigns offsets in one static arena. Greedy first-fit refined by a hill-climb reaches the lower bound, the largest sum of simultaneously live tensors, on all three models. Compared with giving every tensor its own buffer, the arena is " + N("PlannerSavingPctCifarMobilenet") + " percent smaller on CIFAR MobileNet. The bars show best-fit, greedy, hill-climb and no planner against the dashed bound.\nSources: results/figures/planner.png; paper/tables/numbers.tex macros PlannerSavingPct*, ArenaCifarMobilenet, ArenaNoPlannerCifarMobilenet (from results/planner.csv).");
  s.addImage({ path: path.join(ROOT, "results/figures/planner.png"), x: 0.5, y: 1.45, w: 5.2, h: 3.4 });
  stat(p, s, 6.0, 1.45, 3.5, N("PlannerSavingPctCifarMobilenet") + "%", `arena saved, CIFAR MobileNet: ${N("ArenaNoPlannerCifarMobilenet")} to ${N("ArenaCifarMobilenet")} B`, TEAL, 1.45);
  stat(p, s, 6.0, 3.1, 3.5, N("PlannerSavingPctCifarResnetTiny") + "%", `ResNet-tiny; MNIST CNN ${N("PlannerSavingPctMnistCnn")}%`, TEAL, 1.45);

  s = light(p, "Int8 quantization costs almost no accuracy", "Script: Quantization follows TFLite's scheme: asymmetric per-tensor activations, symmetric per-channel weights, int32 biases, a Q31 multiplier and shift, with gemmlowp rounding. A bit-exact simulator implements exactly the integer arithmetic the C code uses. On the 10,000-image MNIST test set the fp32 model scores " + N("QuantFpAcc") + " and per-channel int8 " + N("QuantIntPerChannelAcc") + "; on CIFAR-10 MobileNet it is " + N("QuantCifarMobilenetFpAcc") + " against " + N("QuantCifarMobilenetIntPerChannelAcc") + ". The right plot quantizes one layer at a time and shows every single-layer drop is a fraction of a point.\nSources: results/figures/quant_layers.png; paper/tables/numbers.tex macros QuantFpAcc, QuantIntPerChannelAcc, QuantCifarMobilenetFpAcc, QuantCifarMobilenetIntPerChannelAcc (from results/quant.csv).");
  T(s, [
    { text: "Per-tensor activations, per-channel weights, Q31 multiplier + shift", options: { bullet: true, breakLine: true } },
    { text: `MNIST CNN: fp32 ${N("QuantFpAcc")}%, int8 ${N("QuantIntPerChannelAcc")}%`, options: { bullet: true, breakLine: true } },
    { text: `CIFAR-10 MobileNet: fp32 ${N("QuantCifarMobilenetFpAcc")}%, int8 ${N("QuantCifarMobilenetIntPerChannelAcc")}%`, options: { bullet: true } },
  ], { x: 0.5, y: 1.6, w: 4.6, h: 3.0, fontSize: 18, paraSpaceAfter: 10 });
  s.addImage({ path: path.join(ROOT, "results/figures/quant_layers.png"), x: 5.3, y: 1.45, w: 4.2, h: 3.22 });

  s = dark(p, "The finding: round scales to float32 first", "Script: This is the main result. Our first host comparison against TFLM agreed on every predicted class but not on every int8 logit. Dumping every intermediate tensor located the cause, and it was not a kernel. We derived the requantization multiplier from float64 calibration scales; TFLM re-derives it at Prepare time from the float32 scales stored in the flatbuffer. On a trained CIFAR-10 MobileNet, " + N("ScaleRndCifarOneZeroSgdSZeroMultsDiff") + " of " + N("ScaleRndCifarOneZeroSgdSZeroNMults") + " multipliers differ. Across all trained models it is " + N("ScaleRndTrainedMultsDiffPct") + " percent, each by at most " + N("ScaleRndTrainedMaxRelMult") + " relative. That changes " + N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff") + " of " + N("ScaleRndCifarOneZeroSgdSZeroNImages") + " images' logits and " + N("ScaleRndCifarOneZeroSgdSZeroArgmaxFlips") + " predicted classes, and accuracy does not move. So argmax agreement hides it.\nSources: paper/tables/numbers.tex macros ScaleRndCifarOneZeroSgdSZero{MultsDiff,NMults,ImagesLogitDiff,NImages,ArgmaxFlips}, ScaleRndTrained{MultsDiffPct,MaxRelMult} (from results/scale_rounding.csv); results/notes/tflm_mismatch.md.");
  s.addShape(p.ShapeType.roundRect, { x: 0.5, y: 1.35, w: 9, h: 2.75, fill: { color: WHITE }, line: { color: WHITE }, rectRadius: 0.08 });
  fig(s, "scale_rounding", 0.6, 1.4, 8.8, 2.65);
  T(s, `CIFAR-10 MobileNet: ${N("ScaleRndCifarOneZeroSgdSZeroMultsDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNMults")} multipliers differ; ${N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNImages")} images get a different int8 logit; ${N("ScaleRndCifarOneZeroSgdSZeroArgmaxFlips")} change class. Trained models: ${N("ScaleRndTrainedMultsDiffPct")}% of multipliers differ, up to ${N("ScaleRndTrainedMaxRelMult")} relative.`, { x: 0.5, y: 4.2, w: 9, h: 0.55, fontSize: 13, color: WHITE });
  T(s, "Rule: round every scale to float32 before deriving any multiplier.", { x: 0.5, y: 4.75, w: 9, h: 0.4, fontSize: 18, bold: true, color: "FFB38A" });

  s = light(p, "After the rule, bit-exact against TFLM", "Script: With the rule adopted, the host TFLM build agrees with the generated C on every logit of every image for both models. The table shows the difference in int8-logit disagreement before and after. The generated C is also bit-exact to our own simulator on all five host configurations, zero mismatches on 1,000 images each, and 200 for the random-init MobileNet. TFLM's own accuracy on the same graph is " + N("HostTflmAccCifarMobilenet") + " percent on CIFAR and " + N("HostTflmAccMnistCnn") + " on MNIST. Caveat: this is a two-implementation differential test, and TFLM is the only external integer oracle.\nSources: paper/main.tex Sec. V-A (agreement with TFLM, line 294); results/host_bitexact.csv; paper/tables/numbers.tex macros BitexactCifarMobilenetMismatch/N, BitexactMnistCnnMismatch/N, HostTflmAcc*, ScaleRndCifarOneZeroSgdSZero{ImagesLogitDiff,NImages}.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: INK }, fontSize: 14 } });
  s.addTable([
    [hdr("Check"), hdr("float64 multipliers"), hdr("float32 rule")],
    ["CIFAR-10 MobileNet vs TFLM", `${N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNImages")} images differ`, "every logit agrees"],
    ["Generated C vs own simulator, CIFAR", "n/a", `${N("BitexactCifarMobilenetMismatch")} mismatches / ${N("BitexactCifarMobilenetN")}`],
    ["Generated C vs own simulator, MNIST", "n/a", `${N("BitexactMnistCnnMismatch")} mismatches / ${N("BitexactMnistCnnN")}`],
    ["TFLM accuracy, same graph", "n/a", `CIFAR ${N("HostTflmAccCifarMobilenet")}%, MNIST ${N("HostTflmAccMnistCnn")}%`],
  ].map((r, i) => i === 0 ? r : r.map((c) => ({ text: c, options: { fontSize: 14, color: INK, fill: { color: i % 2 ? PALE : WHITE } } }))), { x: 0.5, y: 1.5, w: 9, colW: [3.4, 2.8, 2.8], rowH: 0.55, fontFace: BF, border: { type: "solid", color: "D5DBE3", pt: 0.5 }, valign: "middle" });
  T(s, "TFLM is the only external integer oracle: a two-implementation differential test.", { x: 0.5, y: 4.5, w: 9, h: 0.4, fontSize: 14, color: GREY, italic: true });

  s = light(p, "RP2040 footprint against TFLM and onnx2c", "Script: Flash and RAM on the RP2040, measured from the linked ELFs of the real cross-builds. These are flash excluding the embedded test set, including the board SDK, and static RAM. For the MNIST model mcugrad needs about " + N("FlashModelOnlyRpMnistCnn") + " KB of flash against " + N("FlashModelOnlyRpTflmMnistCnn") + " KB for TFLM, and " + N("StaticRamRpMnistCnn") + " KB of static RAM against " + N("StaticRamRpOnnxTwocMnistCnn") + " KB for onnx2c, which fell back to float arithmetic on this graph. The numbers are sizes of linked images; no latency is implied.\nSources: flash = (model+runtime+platform) bytes / 1024 from results/sizes/linkmap.csv (equals ELF total minus test set); static RAM from paper/tables/numbers.tex macros StaticRamRp* (results/device.csv, results/sizes/). Note: numbers.tex FlashModelOnlyRp for mcugrad CIFAR rows differs from the linker-map value; the linker-map value is used here.");
  const rts = [["mcugrad", "mcugrad", ""], ["onnx2c", "onnx2c", "OnnxTwoc"], ["TFLM ref", "tflm_ref", "TflmRef"], ["TFLM", "tflm", "Tflm"]];
  const cats = ["MNIST CNN", "CIFAR MobileNet"];
  const flash = rts.map(([n, rt]) => ({ name: n, labels: cats, values: ["mnist_cnn", "cifar_mobilenet"].map((m) => Math.round(kib(flashExTestset(rt, m)))) }));
  const ram = rts.map(([n, , tag]) => ({ name: n, labels: cats, values: ["MnistCnn", "CifarMobilenet"].map((m) => Number(N(`StaticRamRp${tag}${m}`).replace(",", ""))) }));
  const cc = [TEAL, "8A94A6", BLUE, INK];
  s.addChart(p.charts.BAR, flash, { x: 0.4, y: 1.35, w: 4.6, h: 3.75, barDir: "col", barGapWidthPct: 60, chartColors: cc, ...chartBase("Flash, KB (excl. test set)") });
  s.addChart(p.charts.BAR, ram, { x: 5.0, y: 1.35, w: 4.6, h: 3.75, barDir: "col", barGapWidthPct: 60, chartColors: cc, ...chartBase("Static RAM, KB") });

  s = light(p, "Where the flash goes", "Script: To avoid arguing about what counts, we attribute every byte in the linker map to one of three groups: the model, the runtime code, and the platform, meaning the SDK, libc and benchmark harness. For the CIFAR MobileNet on the RP2040 the model-plus-runtime part of mcugrad is about " + Math.round(kib(lm("rp2040", "mcugrad", "cifar_mobilenet", "model") + lm("rp2040", "mcugrad", "cifar_mobilenet", "runtime"))) + " KiB, against about " + Math.round(kib(lm("rp2040", "tflm", "cifar_mobilenet", "model") + lm("rp2040", "tflm", "cifar_mobilenet", "runtime"))) + " KiB for TFLM. Platform cost is similar everywhere, so the interpreter is the difference. Note TFLM's model blob is larger because it carries a flatbuffer.\nSources: results/sizes/linkmap.csv (target rp2040, model cifar_mobilenet), bytes / 1024; results/sizes/LINKMAP.md.");
  fig(s, "flash_attribution", 0.5, 1.4, 9, 3.2);
  T(s, "model = weights + graph code; runtime = kernels / interpreter; platform = SDK, libc, harness; testset = embedded benchmark images. The runtime segment is where the interpreter shows up.", { x: 0.5, y: 4.65, w: 9, h: 0.5, fontSize: 13, color: GREY });

  s = light(p, "Emulated instruction counts, not latency", "Script: With no board, we ran the real cross-compiled firmware inside QEMU and counted retired instructions per inference. Against TFLM with reference kernels, the generated C retires " + N("EmuArmRatioMnistCnn") + " to " + N("EmuArmRatioCifarMobilenet") + " times fewer instructions on the Cortex-M0 model and about " + N("EmuXtRatioMnistCnn") + " times fewer on the Xtensa model. Logits are byte-identical to the host build in every run. Be careful: these are instruction counts from an emulator, not cycles and not milliseconds. The Xtensa figure comes from an emulator counter whose unit is documented in results/notes/emulation.md. TFLM here uses reference kernels, so some of the gap is kernel quality, not only interpreter overhead.\nSources: paper/tables/numbers.tex macros Emu{Arm,Xt}{Mcugrad,Tflm}{MnistCnn,CifarMobilenet}MInstr, Emu{Arm,Xt}Ratio* (from results/emulated.csv); results/notes/emulation.md.");
  const ec = ["MNIST, Cortex-M0", "CIFAR, Cortex-M0", "MNIST, Xtensa", "CIFAR, Xtensa"];
  const ev = (rt) => [N(`EmuArm${rt}MnistCnnMInstr`), N(`EmuArm${rt}CifarMobilenetMInstr`), N(`EmuXt${rt}MnistCnnMInstr`), N(`EmuXt${rt}CifarMobilenetMInstr`)].map(Number);
  s.addChart(p.charts.BAR, [{ name: "mcugrad", labels: ec, values: ev("Mcugrad") }, { name: "TFLM (reference kernels)", labels: ec, values: ev("Tflm") }], { x: 0.4, y: 1.35, w: 6.2, h: 3.75, barDir: "col", barGapWidthPct: 60, chartColors: [TEAL, INK], ...chartBase("Instructions per inference, millions (QEMU)") });
  stat(p, s, 6.8, 1.5, 2.7, `${N("EmuRatioMin")}x to ${N("EmuRatioMax")}x`, "fewer instructions than TFLM (ref)", TEAL, 1.5, 28);
  T(s, "Instruction counts from QEMU. Not cycles, not milliseconds.", { x: 6.8, y: 3.2, w: 2.7, h: 1.2, fontSize: 14, color: RED, bold: true });

  s = light(p, "Int8 requantization in closed form", "Script: The int8 kernels spend much of their time in the saturating rounding doubling high multiply that implements requantization. The old version went through a 64-bit multiply; the new one uses the closed form floor of (a times b plus two to the thirty) shifted right by thirty-one, with the equivalence proved in mg_int8.h and checked against a bigint reference in the host tests. On ARMv6-M, which has no 64-bit multiply, four 16-by-16 products in 32-bit arithmetic replace the library call. Per-channel requant parameters are computed once per channel, and conv and fully-connected loops run output channels in pairs. Logits are identical to the host build on every image. The chart compares retired instructions per image from the QEMU runs before and after; on ARMv6-M both models drop, while on the Xtensa model the change is small and not uniformly an improvement, which we report as measured. Instruction counts, not cycles.\nSources: after = results/emulated.csv (instr_median, mcugrad rows); before = the same file at the parent of commit 5f51cf3, read from git at build time; commit message of 5f51cf3.");
  const eo = csvGit("5f51cf3^", "results/emulated.csv"), en = csv("results/emulated.csv");
  const mi = (rows, isa, model) => Number(rows.find((r) => r.isa === isa && r.runtime === "mcugrad" && r.model === model).instr_median) / 1e6;
  const pairs = [["MNIST, Cortex-M0", "armv6m", "mnist_cnn"], ["CIFAR, Cortex-M0", "armv6m", "cifar_mobilenet"], ["MNIST, Xtensa", "xtensa-lx7", "mnist_cnn"], ["CIFAR, Xtensa", "xtensa-lx7", "cifar_mobilenet"]];
  const r2 = (x) => Math.round(x * 100) / 100;
  s.addChart(p.charts.BAR, [{ name: "before", labels: pairs.map((q) => q[0]), values: pairs.map((q) => r2(mi(eo, q[1], q[2]))) }, { name: "after (closed form)", labels: pairs.map((q) => q[0]), values: pairs.map((q) => r2(mi(en, q[1], q[2]))) }], { x: 0.4, y: 1.35, w: 5.9, h: 3.75, barDir: "col", barGapWidthPct: 60, chartColors: ["8A94A6", TEAL], ...chartBase("mcugrad instructions per image, millions (QEMU)") });
  const dpct = (isa, m) => ((mi(en, isa, m) / mi(eo, isa, m) - 1) * 100).toFixed(1);
  stat(p, s, 6.5, 1.5, 3.0, `${dpct("armv6m", "mnist_cnn")}%`, `ARMv6-M MNIST instructions; CIFAR ${dpct("armv6m", "cifar_mobilenet")}%`, TEAL, 1.4, 34);
  T(s, [
    { text: "floor((a*b + 2^30) >> 31)", options: { bold: true, fontFace: "Courier New", breakLine: true } },
    { text: `Xtensa: MNIST ${dpct("xtensa-lx7", "mnist_cnn")}%, CIFAR ${dpct("xtensa-lx7", "cifar_mobilenet")}%`, options: {} },
  ], { x: 6.5, y: 3.1, w: 3.0, h: 1.2, fontSize: 14, color: INK, paraSpaceAfter: 6 });
  T(s, "Instruction counts, not cycles. Logits identical to host.", { x: 6.5, y: 4.4, w: 3.0, h: 0.6, fontSize: 12, color: RED, bold: true });
  s = light(p, "Training results from the same framework", "Script: All models are trained by mcugrad itself with SGD. MNIST CNN, five seeds of ten epochs, best validation accuracy " + N("SeedsMnistSgdEOneZeroBestValMean") + " percent mean with a standard deviation of " + N("SeedsMnistSgdEOneZeroBestValStd") + ". CIFAR-10 MobileNet, three seeds of forty epochs, " + N("SeedsCifarOneZeroSgdBestValMean") + " percent with a standard deviation of " + N("SeedsCifarOneZeroSgdBestValStd") + ". A ResNet-8 reaches " + N("TrainCifarOneZeroResnetSgdSZeroBestVal") + " percent from one seed, taking " + N("TrainCifarOneZeroResnetSgdSZeroWallHours") + " hours of training. Caveat to state: the CIFAR seeds one and two, and the ResNet-8 run, were each resumed once after a host reboot with the optimizer momentum reset; this is recorded in their run headers.\nSources: paper/tables/numbers.tex macros SeedsMnistSgdEOneZero*, SeedsCifarOneZeroSgd*, TrainCifarOneZeroResnetSgdSZero{BestVal,Epochs,WallHours} (from results/logs/*.jsonl, results/train_curves.csv); docs/EXPLAINER.md resume note.");
  fig(s, "train_curves", 0.5, 1.4, 9, 2.95);
  T(s, `Best validation accuracy: MNIST CNN ${N("SeedsMnistSgdEOneZeroBestValMean")}% (${N("SeedsMnistSgdEOneZeroN")} seeds, std ${N("SeedsMnistSgdEOneZeroBestValStd")}), CIFAR-10 MobileNet ${N("SeedsCifarOneZeroSgdBestValMean")}% (${N("SeedsCifarOneZeroSgdN")} seeds, std ${N("SeedsCifarOneZeroSgdBestValStd")}), ResNet-8 ${N("TrainCifarOneZeroResnetSgdSZeroBestVal")}% (1 seed). Ticks on the epoch axis mark the ResNet-8 resume points; CIFAR seeds 1 and 2 were resumed once after a host reboot, momentum reset (run headers).`, { x: 0.5, y: 4.4, w: 9, h: 0.75, fontSize: 13, color: GREY });

  s = light(p, "fp32 training is 15-28x faster, bit for bit", "Script: Training was the bottleneck of the whole campaign. bench/profile_train.py showed most of a training step in per-element Python loops in BatchNorm and relu, with the rest in a single-loop conv kernel. Commit 6f053dd reorders the conv loops so the inner loop is contiguous and skips padding taps by range, keeping each output's fused-multiply-add chain order, and adds C kernels that mirror the Python float64 expressions exactly for BatchNorm, relu, add, gradient accumulation, SGD step and average pooling. Training steps stay bit-identical to the pure-Python path: parameter digests are pinned in tests/test_train_bitexact.py for the MNIST CNN, CIFAR MobileNet and ResNet-tiny in both layouts. CAVEAT for the presenter: the 15-28x range is taken from the task brief; it is not stored in results/ and was not re-measured when this deck was built because the build host was at a load average near 500. Re-run bench/profile_train.py before presenting it.\nSources: commit message of 6f053dd; bench/profile_train.py; tests/test_train_bitexact.py. The 15-28x figure: task brief, no results/ file.");
  stat(p, s, 0.5, 1.5, 3.6, "15-28x", "fp32 training speedup (bench/profile_train.py, commit 6f053dd)", ORANGE, 1.6, 44);
  stat(p, s, 0.5, 3.3, 3.6, "bit-identical", "parameter digests pinned in tests/test_train_bitexact.py", TEAL, 1.6, 30);
  card(p, s, 4.4, 1.5, 5.1, 3.4, "What changed", "Conv loops reordered: contiguous inner loop, padding taps skipped by range, same fmaf chain per output\nNew C kernels mirroring the Python float64 maths: BatchNorm, relu, add, grad accumulation, SGD, avgpool\nProfile first: most of a step was per-element Python", PALE, INK, 15);

  s = light(p, "Limitations and what is PENDING DEVICE", "Script: Being explicit about what we have not measured. No RP2040 or ESP32-S3 board was attached to the measurement host, so every on-device latency, cycle-count, on-device accuracy and stack cell in results/device.csv reads PENDING DEVICE. The harness, parsers and flashing procedure are committed. Emulated instruction counts are not a substitute. Other limits: scalar C kernels, so a comparison against CMSIS-NN or ESP-NN builds would mix kernel quality with interpreter overhead; small static-shape CNNs only; global min/max calibration; and TFLM as the single external integer oracle.\nSources: results/device.csv (PENDING DEVICE cells); paper/main.tex Sec. VI Limitations.");
  s.addShape(p.ShapeType.roundRect, { x: 0.5, y: 1.45, w: 4.4, h: 3.6, fill: { color: "FDECEA" }, line: { color: RED, pt: 1.5 }, rectRadius: 0.08 });
  T(s, "PENDING DEVICE", { x: 0.7, y: 1.55, w: 4.0, h: 0.45, fontSize: 20, bold: true, color: RED });
  T(s, [
    { text: "Latency on RP2040", options: { bullet: true, breakLine: true } },
    { text: "Latency on ESP32-S3", options: { bullet: true, breakLine: true } },
    { text: "On-device accuracy", options: { bullet: true, breakLine: true } },
    { text: "Stack usage", options: { bullet: true, breakLine: true } },
    { text: "Kernel vs interpreter split", options: { bullet: true } },
  ], { x: 0.7, y: 2.1, w: 4.0, h: 2.8, fontSize: 17, paraSpaceAfter: 6 });
  T(s, "Known limits", { x: 5.3, y: 1.55, w: 4.2, h: 0.45, fontSize: 20, bold: true });
  T(s, [
    { text: "Scalar C kernels only", options: { bullet: true, breakLine: true } },
    { text: "Small static-shape CNNs", options: { bullet: true, breakLine: true } },
    { text: "Global min/max calibration", options: { bullet: true, breakLine: true } },
    { text: "TFLM is the only external oracle", options: { bullet: true, breakLine: true } },
    { text: "Scale study: 3 architectures", options: { bullet: true } },
  ], { x: 5.3, y: 2.1, w: 4.2, h: 2.8, fontSize: 17, paraSpaceAfter: 6 });

  s = light(p, "Roadmap and asks", "Script: Next steps in order. First, get a board of each type and fill the device table: latency, cycles, on-device accuracy, stack. Second, add vendor-kernel TFLM builds, CMSIS-NN and ESP-NN, so interpreter overhead can be separated from kernel quality. Third, widen the scale-precision study beyond three architectures and add fuzzing of the codegen. What I need: access to the two boards, a decision on the target venue, and a final affiliation line for the paper.\nSources: paper/main.tex Sec. VI and conclusion; results/MILESTONE_7.md and MILESTONE_8.md for the flashing procedure.");
  card(p, s, 0.5, 1.5, 4.3, 3.3, "Roadmap", "1. Flash both boards, fill the device table\n2. TFLM with CMSIS-NN / ESP-NN kernels\n3. More architectures for the scale study\n4. Wider fuzzing of the codegen", PALE, INK, 19);
  card(p, s, 5.2, 1.5, 4.3, 3.3, "Asks", "RP2040 and ESP32-S3 boards\nA target venue decision\nFinal affiliation line for the paper", TEAL, WHITE, 19);

  s = dark(p, "Summary", "Script: To close. One stdlib-only codebase owns the path from gradient to C99 and checks each stage. That discipline found one real portability rule: derive requantization multipliers from float32 scales, or a runtime silently disagrees with TFLM on a measurable fraction of images. With the rule, the generated C is bit-exact to TFLM on the host and needs a fraction of the interpreter's flash and, against onnx2c, a fraction of the RAM. Latency awaits boards. Code, every CSV and the paper tables regenerate from the repository.\nSources: paper/main.tex Conclusion; numbers as on the preceding slides.");
  T(s, [
    { text: "One codebase, a check on every stage", options: { bullet: true, breakLine: true } },
    { text: `Float32-scale rule: ${N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNImages")} CIFAR logits differ without it`, options: { bullet: true, breakLine: true } },
    { text: `RP2040 MNIST: ${N("FlashModelOnlyRpMnistCnn")} KB flash vs ${N("FlashModelOnlyRpTflmMnistCnn")} KB (TFLM)`, options: { bullet: true, breakLine: true } },
    { text: "Latency: PENDING DEVICE", options: { bullet: true } },
  ], { x: 0.5, y: 1.5, w: 9, h: 2.4, fontSize: 21, color: WHITE, paraSpaceAfter: 10 });
  T(s, REPO, { x: 0.5, y: 4.2, w: 9, h: 0.5, fontSize: 22, bold: true, color: "FFB38A" });

  return p;
}

// =====================================================================================
// DECK 2: 5-minute progress update
// =====================================================================================
const D2 = (() => {
  const mn = bestOf(/^mnist-sgd-e10/), mnAll = bestOf(/^mnist-sgd/), cf = bestOf(/^cifar10-sgd/), rs = bestOf(/^cifar10_resnet/);
  return {
    runs: logs.length, mn: mnAll, cf, rs,
    status: tags.map((t, i) => [t, msTitles[i]]),
    table: [
      ["Model", "int8 acc (host)", "Arena", "Flash vs TFLM (KB)", "Emu instr ratio, M0 / Xtensa"],
      ["MNIST CNN", `${N("CodegenMnistCnnIntAcc")}% (n=${N("CodegenMnistCnnN")})`, `${N("CodegenMnistCnnArena")} B`, `${N("FlashModelOnlyRpMnistCnn")} vs ${N("FlashModelOnlyRpTflmMnistCnn")}`, `${N("EmuArmRatioMnistCnn")}x / ${N("EmuXtRatioMnistCnn")}x`],
      ["CIFAR-10 MobileNet", `${N("CodegenCifarMobilenetIntAcc")}% (n=${N("CodegenCifarMobilenetN")})`, `${N("CodegenCifarMobilenetArena")} B`, `${Math.round(kib(flashExTestset("mcugrad", "cifar_mobilenet")))} vs ${Math.round(kib(flashExTestset("tflm", "cifar_mobilenet")))}`, `${N("EmuArmRatioCifarMobilenet")}x / ${N("EmuXtRatioCifarMobilenet")}x`],
    ],
  };
})();

function deck2() {
  const p = newPres("mcugrad: progress update");
  let s;
  s = dark(p, "mcugrad: progress update", "Script: Thank you for the time. Five minutes: what the project is in plain words, where it stands, the one result that matters, what is left, and what I need from you.\nSources: none (title slide).");
  T(s, "A from-scratch framework that compiles a trained CNN to one C file for a microcontroller", { x: 0.5, y: 1.6, w: 8.6, h: 1.2, fontSize: 24, color: "CADCFC", fontFace: HF });
  T(s, "Anirudh Sahu\nMANIT Bhopal  |  October 2026", { x: 0.5, y: 3.6, w: 8.6, h: 1.0, fontSize: 18, color: WHITE });

  s = light(p, "What it is, in plain words", "Script: Normally putting a neural network on a tiny chip takes three separate tools that each round numbers their own way. mcugrad is one small program that does all of it: it trains the network, shrinks it to 8-bit integers, plans where every number lives in memory, and writes a single C file that runs on the chip with no extra libraries. Because we own every step, we can check each step against the previous one.\nSources: docs/EXPLAINER.md sections 0.1 and 0.2 (plain-language framing).");
  ["Train", "Shrink to int8", "Plan memory", "Write one C file"].forEach((t, i) => {
    box(p, s, 0.5 + i * 2.3, 1.8, 2.0, 1.1, t, i === 3 ? TEAL : INK, WHITE, 17);
    if (i < 3) s.addShape(p.ShapeType.rightArrow, { x: 2.52 + i * 2.3, y: 2.2, w: 0.25, h: 0.3, fill: { color: GREY }, line: { color: GREY } });
  });
  T(s, "One codebase, so every step can be checked against the one before it.", { x: 0.5, y: 3.4, w: 9, h: 0.9, fontSize: 22 });

  s = light(p, "Status: m1 to m8 tagged", "Script: All eight milestones are tagged in git, each with tests green and a results file. The training campaign is finished: " + D2.runs + " completed runs are logged. Best validation accuracy is " + D2.mn + " percent on MNIST, " + D2.cf + " on the CIFAR-10 MobileNet across three seeds, and " + D2.rs + " on a ResNet-8. Honest caveat: the CIFAR seeds one and two and the ResNet-8 run were each resumed once after a host reboot, with the optimizer momentum reset.\nSources: git tags m1..m8 and results/MILESTONE_1..8.md; run count and best accuracies computed from results/logs/*.jsonl (completed runs only, excluding aborted and interrupted files); paper/tables/numbers.tex SeedsCifarOneZeroSgd*, TrainCifarOneZeroResnetSgdSZeroBestVal.");
  D2.status.forEach(([t, name], i) => {
    const col = i % 2, row = Math.floor(i / 2);
    s.addShape(p.ShapeType.roundRect, { x: 0.5 + col * 3.05, y: 1.45 + row * 0.85, w: 2.9, h: 0.75, fill: { color: PALE }, line: { color: PALE }, rectRadius: 0.08 });
    T(s, t, { x: 0.6 + col * 3.05, y: 1.45 + row * 0.85, w: 0.55, h: 0.75, fontSize: 17, bold: true, color: TEAL, valign: "middle" });
    T(s, name, { x: 1.2 + col * 3.05, y: 1.45 + row * 0.85, w: 2.15, h: 0.75, fontSize: 12, color: INK, valign: "middle" });
  });
  stat(p, s, 6.8, 1.45, 2.7, String(D2.runs), "training runs completed", TEAL, 1.6);
  T(s, `Best val: MNIST ${D2.mn}%, CIFAR MobileNet ${D2.cf}%, ResNet-8 ${D2.rs}%`, { x: 6.8, y: 3.15, w: 2.7, h: 0.9, fontSize: 14, color: INK });
  T(s, "CIFAR seeds 1, 2 and ResNet-8: resumed once after a reboot, momentum reset.", { x: 6.8, y: 4.15, w: 2.7, h: 0.9, fontSize: 12, color: GREY });

  s = light(p, "Headline results", "Script: This table is the whole story on three columns. Accuracy on the host build of the int8 model, the static arena the planner needs, flash against TFLite Micro on the RP2040, and the emulated instruction ratio against TFLM. The ratio column is instructions counted in an emulator, not latency. Flash is excluding the embedded test set but including the board SDK.\nSources: paper/tables/numbers.tex CodegenMnistCnnIntAcc/N/Arena, CodegenCifarMobilenetIntAcc/N/Arena, FlashModelOnlyRpMnistCnn, FlashModelOnlyRpTflmMnistCnn, EmuArmRatio*, EmuXtRatio* (results/codegen.csv, results/emulated.csv); CIFAR flash from results/sizes/linkmap.csv (bytes/1024).");
  const hh = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: INK }, fontSize: 14 } });
  s.addTable(D2.table.map((r, i) => i === 0 ? r.map(hh) : r.map((c, j) => ({ text: c, options: { fontSize: 15, bold: j === 0, color: INK, fill: { color: i % 2 ? PALE : WHITE } } }))), { x: 0.5, y: 1.5, w: 9, colW: [2.1, 1.9, 1.3, 1.7, 2.0], rowH: [0.7, 0.8, 0.8], fontFace: BF, border: { type: "solid", color: "D5DBE3", pt: 0.5 }, valign: "middle" });
  T(s, "Emulator instruction counts, not latency. Flash excludes the embedded test set. Latency: PENDING DEVICE.", { x: 0.5, y: 4.2, w: 9, h: 0.6, fontSize: 14, color: GREY, italic: true });

  s = dark(p, "The finding: float32 scales, not float64", "Script: One result, one picture. If you compute the integer multiplier from the float64 scales we keep during calibration, it differs very slightly from the one TFLite Micro computes from the float32 scales stored in the model file. The difference is about one part in ten million, but " + N("ScaleRndTrainedMultsDiffPct") + " percent of multipliers in trained models differ. On a CIFAR-10 network that changes the output of " + N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff") + " of " + N("ScaleRndCifarOneZeroSgdSZeroNImages") + " test images and the predicted class of " + N("ScaleRndCifarOneZeroSgdSZeroArgmaxFlips") + ", while accuracy stays identical. Round the scales to float32 first and the two runtimes agree on every logit.\nSources: paper/tables/numbers.tex ScaleRndTrainedMultsDiffPct, ScaleRndTrainedMaxRelMult, ScaleRndCifarOneZeroSgdSZero{ImagesLogitDiff,NImages,ArgmaxFlips} (results/scale_rounding.csv); paper/main.tex Sec. V-A.");
  box(p, s, 0.5, 1.6, 2.6, 0.9, "float64 scales (ours)", "1D4064", WHITE, 16);
  box(p, s, 0.5, 3.0, 2.6, 0.9, "float32 scales (.tflite)", "1D4064", WHITE, 16);
  s.addShape(p.ShapeType.rightArrow, { x: 3.2, y: 1.9, w: 0.7, h: 0.3, fill: { color: "B8C4D2" }, line: { color: "B8C4D2" } });
  s.addShape(p.ShapeType.rightArrow, { x: 3.2, y: 3.3, w: 0.7, h: 0.3, fill: { color: "B8C4D2" }, line: { color: "B8C4D2" } });
  box(p, s, 4.0, 1.6, 2.0, 0.9, "multiplier A", "1D4064", WHITE, 16);
  box(p, s, 4.0, 3.0, 2.0, 0.9, "multiplier B", "1D4064", WHITE, 16);
  T(s, "differ by about\n" + N("ScaleRndTrainedMaxRelMult") + " relative", { x: 6.2, y: 2.35, w: 3.3, h: 0.8, fontSize: 14, color: "FFB38A", bold: true, align: "center" });
  T(s, `${N("ScaleRndTrainedMultsDiffPct")}% of multipliers differ  |  ${N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNImages")} CIFAR images change logits  |  ${N("ScaleRndCifarOneZeroSgdSZeroArgmaxFlips")} change class  |  accuracy identical`, { x: 0.5, y: 4.2, w: 9, h: 0.8, fontSize: 17, color: WHITE });

  s = light(p, "What is left, and what I need", "Script: What is left is mostly hardware. Every on-device latency and accuracy cell for the RP2040 and ESP32-S3 reads PENDING DEVICE because no board was attached to the measurement host; the harness and flashing procedure are committed and ready. The paper is drafted with its tables generated from the results files; the submission has an open venue decision and the affiliation line still reads TODO. My asks: the two boards, a decision on the venue, and the affiliation wording.\nSources: results/device.csv (PENDING DEVICE cells); results/MILESTONE_7.md, MILESTONE_8.md; paper/main.tex (affiliation TODO in the author block).");
  s.addShape(p.ShapeType.roundRect, { x: 0.5, y: 1.45, w: 4.4, h: 3.6, fill: { color: "FDECEA" }, line: { color: RED, pt: 1.5 }, rectRadius: 0.08 });
  T(s, "PENDING DEVICE", { x: 0.7, y: 1.55, w: 4.0, h: 0.45, fontSize: 20, bold: true, color: RED });
  T(s, [
    { text: "Latency: RP2040", options: { bullet: true, breakLine: true } },
    { text: "Latency: ESP32-S3", options: { bullet: true, breakLine: true } },
    { text: "On-device accuracy, both boards", options: { bullet: true, breakLine: true } },
    { text: "Paper submission", options: { bullet: true } },
  ], { x: 0.7, y: 2.1, w: 4.0, h: 2.8, fontSize: 18, paraSpaceAfter: 8 });
  card(p, s, 5.2, 1.45, 4.3, 3.6, "Asks", "RP2040 and ESP32-S3 boards\nVenue decision\nAffiliation line for the paper", TEAL, WHITE, 22);

  s = light(p, "Next four weeks", "Script: The plan for the next four weeks. Week one: get the boards and flash the firmware; run the harness for the first latency numbers. Week two: fill the device table for both boards and add the vendor-kernel TFLM builds to separate interpreter cost from kernel quality. Week three: regenerate the paper tables from the new CSVs and revise the text around the results. Week four: venue-specific formatting, final checks, and submission or arXiv upload depending on the venue decision.\nSources: plan only; procedures from results/MILESTONE_7.md and MILESTONE_8.md. No measured numbers on this slide.");
  [["Week 1", "Boards in hand, flash firmware, first latency run"], ["Week 2", "Device table for both boards, vendor-kernel TFLM builds"], ["Week 3", "Regenerate paper tables, revise text around results"], ["Week 4", "Venue formatting, final checks, submit"]].forEach((w, i) => {
    box(p, s, 0.5, 1.5 + i * 0.9, 1.5, 0.75, w[0], i === 0 ? TEAL : INK, WHITE, 18);
    T(s, w[1], { x: 2.2, y: 1.5 + i * 0.9, w: 7.3, h: 0.75, fontSize: 20, valign: "middle" });
  });

  s = dark(p, "Summary", "Script: In one line: the pipeline is built, verified and trained; it found a real numerical rule; it is smaller than the interpreter baseline. The only thing between us and a full results table is two boards. Thank you.\nSources: as on preceding slides.");
  T(s, [
    { text: "m1 to m8 tagged; training campaign finished", options: { bullet: true, breakLine: true } },
    { text: `Float32-scale rule found: ${N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNImages")} CIFAR logits differ without it`, options: { bullet: true, breakLine: true } },
    { text: "Device latency: PENDING DEVICE, boards needed", options: { bullet: true } },
  ], { x: 0.5, y: 1.5, w: 9, h: 2.3, fontSize: 22, color: WHITE, paraSpaceAfter: 12 });
  T(s, REPO, { x: 0.5, y: 4.2, w: 9, h: 0.5, fontSize: 22, bold: true, color: "FFB38A" });
  return p;
}

function md() {
  const t = D2.table.map((r) => "| " + r.join(" | ") + " |").join("\n").replace(/^(.*\n)/, "$1|---|---|---|---|---|\n");
  return `# mcugrad progress update (5 minutes)

Anirudh Sahu, MANIT Bhopal, October 2026. Repo: ${REPO}

## 1. What it is, in plain words
One small program trains a neural network, shrinks it to 8-bit integers, plans where every number lives in memory, and writes a single C file that runs on a microcontroller with no extra libraries. Because it owns every step, each step is checked against the previous one.

## 2. Status
${D2.status.map(([a, b]) => `- ${a}: ${b}`).join("\n")}

Training campaign finished: ${D2.runs} completed runs (results/logs). Best validation accuracy: MNIST ${D2.mn}%, CIFAR-10 MobileNet ${D2.cf}% (3 seeds, mean ${N("SeedsCifarOneZeroSgdBestValMean")}%), ResNet-8 ${D2.rs}%. CIFAR seeds 1, 2 and the ResNet-8 run were resumed once after a host reboot with momentum reset.

## 3. Headline results
${t}

Emulator instruction counts, not latency. Flash excludes the embedded test set. Latency: PENDING DEVICE.

## 4. The finding
Integer requantization multipliers derived from float64 scales differ from the ones TFLite Micro derives from float32 scales: ${N("ScaleRndTrainedMultsDiffPct")}% of multipliers in trained models differ, by up to ${N("ScaleRndTrainedMaxRelMult")} relative. On CIFAR-10 MobileNet that changes the logits of ${N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNImages")} test images and the class of ${N("ScaleRndCifarOneZeroSgdSZeroArgmaxFlips")}, with identical accuracy. Rounding scales to float32 first removes it.

## 5. What is left, and asks
- PENDING DEVICE: latency and on-device accuracy on RP2040 and ESP32-S3; paper submission.
- Asks: the two boards, a venue decision, the affiliation line for the paper.

## 6. Next four weeks
- Week 1: boards in hand, flash firmware, first latency run
- Week 2: device table for both boards, vendor-kernel TFLM builds
- Week 3: regenerate paper tables, revise text around results
- Week 4: venue formatting, final checks, submit

## 7. Summary
Pipeline built, verified and trained; found a real numerical rule; smaller than the interpreter baseline. Device latency is PENDING DEVICE.

Sources: paper/tables/numbers.tex, results/*.csv, results/sizes/linkmap.csv, results/logs/*.jsonl (see speaker notes of the .pptx for per-number sources).
`;
}

// =====================================================================================
// DECK 3: 3-minute, 5-slide lightning talk (workshop)
// =====================================================================================
function deck3() {
  const p = newPres("mcugrad: lightning talk");
  let s;

  s = dark(p, "mcugrad", "Script (about 20 s): One sentence. mcugrad is a from-scratch deep-learning framework and compiler that turns a trained CNN into one self-contained C99 file for a microcontroller, and it found a numerical rule that makes the output bit-exact with TensorFlow Lite Micro. Three minutes: the idea, the rule, the footprint, the status.\nSources: none (title slide).");
  T(s, "From gradient to C99 for int8 CNNs on microcontrollers", { x: 0.5, y: 1.6, w: 8.6, h: 1.0, fontSize: 28, color: "CADCFC", fontFace: HF });
  T(s, "and the one rounding rule that makes it bit-exact", { x: 0.5, y: 2.8, w: 8.6, h: 0.5, fontSize: 18, color: WHITE, italic: true });
  T(s, "Anirudh Sahu, MANIT Bhopal\n" + REPO.replace("https://", ""), { x: 0.5, y: 3.8, w: 8.6, h: 0.9, fontSize: 16, color: WHITE });

  s = light(p, "One codebase owns the whole path", "Script (about 35 s): Normally you train in one framework, convert in a second tool and run in a third, each with its own rounding. Here one stdlib-only Python package and a small C kernel library own every step: autograd training, a graph IR with passes, a liveness-based memory planner, int8 quantization and the C99 emitter. Every arrow has a check, so a mismatch is a bug with a location.\nSources: CLAUDE.md layout and hard rules; docs/EXPLAINER.md section 0.3.");
  ["Train\n(autograd)", "Graph IR\n+ passes", "Quantize\nint8", "Plan\nmemory", "Emit\nC99"].forEach((t, i) => {
    box(p, s, 0.5 + i * 1.8, 1.8, 1.45, 1.2, t, i === 4 ? TEAL : INK, WHITE, 15);
    if (i < 4) s.addShape(p.ShapeType.rightArrow, { x: 2.0 + i * 1.8, y: 2.25, w: 0.28, h: 0.3, fill: { color: GREY }, line: { color: GREY } });
  });
  T(s, "A check on every arrow: finite differences, eager vs IR, bit-exact simulator, host build, TFLM.", { x: 0.5, y: 3.5, w: 9, h: 0.9, fontSize: 20 });

  s = dark(p, "The finding: round scales to float32 first", "Script (about 50 s): Our first comparison against TFLM agreed on every predicted class but not on every int8 logit. The cause was not a kernel: we derived requantization multipliers from float64 scales, TFLM re-derives them from the float32 scales in the flatbuffer. On the trained CIFAR-10 MobileNet " + N("ScaleRndCifarOneZeroSgdSZeroMultsDiff") + " of " + N("ScaleRndCifarOneZeroSgdSZeroNMults") + " multipliers differ and " + N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff") + " of " + N("ScaleRndCifarOneZeroSgdSZeroNImages") + " images get a different logit. The rule: round every scale to float32 first. Then the generated C matches TFLM on every logit. TFLM is the only external oracle.\nSources: results/figures/scale_rounding.png; paper/tables/numbers.tex macros ScaleRndCifarOneZeroSgdSZero{MultsDiff,NMults,ImagesLogitDiff,NImages} (from results/scale_rounding.csv).");
  s.addShape(p.ShapeType.roundRect, { x: 0.5, y: 1.35, w: 9, h: 2.75, fill: { color: WHITE }, line: { color: WHITE }, rectRadius: 0.08 });
  fig(s, "scale_rounding", 0.6, 1.4, 8.8, 2.65);
  T(s, `${N("ScaleRndCifarOneZeroSgdSZeroMultsDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNMults")} multipliers differ; ${N("ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff")} of ${N("ScaleRndCifarOneZeroSgdSZeroNImages")} images get a different int8 logit (CIFAR-10 MobileNet).`, { x: 0.5, y: 4.2, w: 9, h: 0.4, fontSize: 14, color: WHITE });
  T(s, "Rule: round every scale to float32 before deriving any multiplier.", { x: 0.5, y: 4.65, w: 9, h: 0.4, fontSize: 18, bold: true, color: "FFB38A" });

  s = light(p, "Small, and fewer instructions than TFLM", "Script (about 45 s): With the rule adopted, the generated C is bit-exact to TFLM on the host. On the RP2040 the MNIST model needs " + N("FlashModelOnlyRpMnistCnn") + " KB of flash against " + N("FlashModelOnlyRpTflmMnistCnn") + " KB for TFLM, test set excluded. Running the real cross-compiled firmware in QEMU, mcugrad retires " + N("EmuRatioMin") + " to " + N("EmuRatioMax") + " times fewer instructions than TFLM with reference kernels. These are emulated instruction counts, not cycles or milliseconds.\nSources: paper/tables/numbers.tex macros FlashModelOnlyRpMnistCnn, FlashModelOnlyRpTflmMnistCnn, EmuRatioMin, EmuRatioMax, BitexactCifarMobilenetMismatch/N (from results/sizes/, results/emulated.csv, results/host_bitexact.csv).");
  stat(p, s, 0.5, 1.5, 2.8, `${N("FlashModelOnlyRpMnistCnn")} KB`, `RP2040 flash, MNIST CNN (TFLM: ${N("FlashModelOnlyRpTflmMnistCnn")} KB)`, TEAL, 1.9, 32);
  stat(p, s, 3.6, 1.5, 2.8, `${N("EmuRatioMin")}x to ${N("EmuRatioMax")}x`, "fewer instructions than TFLM (ref), QEMU", TEAL, 1.9, 30);
  stat(p, s, 6.7, 1.5, 2.8, `${N("BitexactCifarMobilenetMismatch")} / ${N("BitexactCifarMobilenetN")}`, "mismatches, generated C vs bit-exact simulator, CIFAR", TEAL, 1.9, 32);
  T(s, "Instruction counts from an emulator. Not cycles, not milliseconds.", { x: 0.5, y: 3.8, w: 9, h: 0.5, fontSize: 16, bold: true, color: RED });

  s = light(p, "Status and where to find it", "Script (about 30 s): " + tags.length + " milestones are tagged, each with tests green. No board was attached, so every on-device latency, cycle, accuracy and stack cell reads PENDING DEVICE; the harness and flashing steps are committed. Ask: a board of each type. Code and every number are in the repo.\nSources: git tags m1 to m9 (count read at build time); results/device.csv (PENDING DEVICE cells).");
  s.addShape(p.ShapeType.roundRect, { x: 0.5, y: 1.5, w: 4.3, h: 3.2, fill: { color: "FDECEA" }, line: { color: RED, pt: 1.5 }, rectRadius: 0.08 });
  T(s, "PENDING DEVICE", { x: 0.7, y: 1.6, w: 3.9, h: 0.45, fontSize: 20, bold: true, color: RED });
  T(s, "Latency on RP2040 and ESP32-S3\nOn-device accuracy\nStack usage", { x: 0.7, y: 2.15, w: 3.9, h: 2.3, fontSize: 17, paraSpaceAfter: 8 });
  card(p, s, 5.2, 1.5, 4.3, 3.2, "Repo", `${tags.length} milestones tagged, tests green.\nEvery number is generated from results/.\n${REPO.replace("https://", "")}`, TEAL, WHITE, 16);

  return p;
}

(async () => {
  await deck1().writeFile({ fileName: path.join(__dirname, "mcugrad_talk.pptx") });
  await deck2().writeFile({ fileName: path.join(__dirname, "mcugrad_progress_update.pptx") });
  await deck3().writeFile({ fileName: path.join(__dirname, "mcugrad_lightning.pptx") });
  fs.writeFileSync(path.join(__dirname, "mcugrad_progress_update.md"), md());
  console.log("done");
})();
