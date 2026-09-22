# Literature notes: MCU inference runtimes, compilers, code generation

Scope: what to cite in `paper/main.tex` for the runtime/compiler landscape, and which
claims need softening. Every entry below was checked against arXiv/DOI/publisher pages on
2026-09-22; fields I could not confirm are marked UNVERIFIED. Nothing here edits
`main.tex` or `refs.bib`.

## 1. Synthesis

**Where mcugrad sits.** The MCU inference space splits into (a) interpreter runtimes that
load a serialized graph on-device (TFLM [david2021tflm], with vendor kernel libraries
CMSIS-NN, ESP-NN, and layered projects such as NNoM, TinyMaix, pico-tflmicro,
esp-tflite-micro); (b) ahead-of-time code generators that emit C/C++ per model with a
static memory plan (uTensor, TinyEngine/MCUNet [lin2020mcunet], DORY [burrello2021dory]
over PULP-NN/CMix-NN, Edge Impulse EON [hymel2022edgeimpulse], onnx2c, deepC, MicroFlow
[carnelos2024microflow], Deeploy [scherer2024deeploy], microTVM's AOT executor
[liu2023microtvmaot]); and (c) general ML compilers whose embedded backends are a scaled-
down deployment mode (TVM/microTVM [chen2018tvm], Glow [rotem2018glow], IREE/TinyIREE
[liu2022tinyiree]). Every system in (b) and (c) consumes a model produced by an external
training framework (TF/Keras, PyTorch, ONNX) and, with the exception of TinyEngine's
training extension [lin2022ondevice] and MicroFlow (Rust, TFLite input), none owns training.
Minimal from-scratch frameworks (micrograd, tinygrad) own training but have no MCU backend.
mcugrad's distinguishing combination is therefore: training + IR + planner + PTQ + C
emission in one stdlib-only package, with a bit-exact int8 simulator as the oracle. The
*techniques* are all standard: single static arena and offline liveness planning appear in
Glow, TinyEngine, DORY, EON, Deeploy and onnx2c; size-descending greedy placement is
TFLM's planner [pisarchyk2020efficient]; the int8 scheme is TFLite's
[jacob2018quantization]. The paper should claim the *integration and verifiability*,
not any individual technique, and must not claim "first interpreter-free" or "first
static-arena" MCU codegen: uTensor (2017), TinyEngine (2020), DORY (2021), EON (2022) and
onnx2c predate it.

**Claims in main.tex, checked against the literature.**
- Supported: "Microcontroller inference is dominated by interpreter-style runtimes such as
  TFLM" (Intro, para 1): TFLM's own paper describes the interpreter design; MLPerf Tiny's
  reference submissions use TFLM [banbury2021mlperftiny]. Fine as is, but the cost-of-
  interpreter claim ("costs flash for the interpreter, RAM for the graph metadata, and
  cycles for dispatch") should cite EON's measured 25-55% SRAM / ~35% flash reduction
  versus TFLM [hymel2022edgeimpulse] and MicroFlow's footprint comparison
  [carnelos2024microflow] rather than stand unsupported.
- Needs softening: "Compiler approaches~\cite{chen2018tvm,microtvm,lin2020mcunet} ... sit
  on top of large training frameworks" (Intro, para 1). True, but the cited set is
  incomplete; add DORY, EON, TinyIREE, Deeploy, MicroFlow, onnx2c so a reviewer does not
  read the sentence as claiming novelty for AOT codegen itself.
- Needs softening: "how small can the whole pipeline be while matching the deployed
  footprint of production runtimes" (Intro, para 2). Footprint parity is only measured
  against TFLM on the host and by RP2040 ELF sizes; EON and MicroFlow already report
  beating TFLM's footprint, so "matching" TFLM is not a novel bar. Reframe as "with a
  verifiable, dependency-free pipeline" and cite EON/MicroFlow as the existing codegen
  baselines the paper does not compare against (Limitations).
- Unsupported as written: Related Work covers only TFLM, CMSIS-NN, microTVM, MCUNet,
  MicroNets. Missing families a reviewer will expect: RISC-V/PULP toolchains (PULP-NN,
  CMix-NN, DORY, Deeploy), commercial/OSS AOT generators (EON, uTensor, onnx2c, deepC,
  MicroFlow), MLIR-based (TinyIREE), Glow (static memory allocation in IR), benchmarking
  (MLPerf Tiny, MLonMCU, EdgeMark), and memory-planning theory (Pisarchyk is cited; add
  Ahn et al. for ordering-aware scheduling since mcugrad's hill-climb is an ordering search).
- Supported but under-cited: the bit-exact / differential verification story (Sec. IV,
  "Host bit-exactness"; contribution 4). Differential testing of DL compilers is an
  established line (NNSmith [liu2023nnsmith], Tzer [liu2022tzer], DeepDiffer
  [lin2023deepdiffer]); those works fuzz TVM/ONNXRuntime/TensorRT on random graphs and treat
  numerical mismatch as a bug, exactly the reading mcugrad applies to the last-bit
  multiplier disagreement with TFLM. Cite them to position the TFLM cross-check as a
  (small, two-model) differential test, and note that no prior work in this list reports
  bit-identity between an independent int8 implementation and TFLM; that is a defensible
  contribution but only at the scale actually measured.
- Planner claim "size-descending first-fit heuristic used by TFLM's greedy planner"
  (contribution 3, Sec. III-C): supported by TFLM source and Pisarchyk & Lee; keep. The
  "hill-climb" variant should acknowledge that arena equal to the liveness lower bound is
  the expected outcome for small chain-like CNNs (Pisarchyk & Lee report greedy-by-size
  within a few percent of optimal on their models); do not present it as a planner result.
- On-device training: mcugrad trains on the host only; [lin2022ondevice] already appears,
  keep the contrast explicit in Limitations.

## 2. Citation table

| Ref key | What it does | How mcugrad differs | Where to cite in main.tex |
|---|---|---|---|
| david2021tflm (existing) | Interpreter runtime; flatbuffer parsed on device; greedy arena planner; kernel registry | AOT straight-line C, no interpreter, no on-device planning | Already cited (Intro para 1; Related Work). |
| lai2018cmsisnn (existing) | Hand-optimised Cortex-M int8/q15 kernels, TFLite-int8 compatible | Portable scalar C; no CMSIS dependency; builds for Xtensa | Already cited (Related Work). Also cite in Limitations sentence "the RP2040 TFLM baseline uses CMSIS-NN kernels". |
| chen2018tvm / microtvm (existing) | General tensor compiler; microTVM targets bare metal | Owns training; no LLVM/TVM stack | Already cited. |
| liu2023microtvmaot | Uses microTVM's AOT executor (no graph JSON/interpreter) to deploy to Cortex-M; measures footprint vs. graph executor | Same AOT idea; mcugrad has no TVM dependency and emits one file | Intro para 1: append to "Compiler approaches~\cite{...}". |
| lin2020mcunet / lin2021mcunetv2 / lin2022ondevice (existing) | TinyEngine: compile-time codegen, in-place depthwise, patch-based inference; on-device training | No NAS, no patch inference, host-side training only | Already cited. Add lin2023tinymlprogress as the survey form of TinyEngine when describing "code-generating runtime" in Related Work. |
| lin2023tinymlprogress | Survey of MCUNet/TinyEngine line; explicitly frames "code generation moves runtime work to compile time" | Same framing; cite as source for it | Related Work, TinyEngine sentence. |
| burrello2021dory | Automatic deployment of DNNs to PULP RISC-V MCUs: tiling for L1/L2, DMA, static C generation, PULP-NN kernels | Single address space, no tiling/DMA; RP2040/ESP32-S3 targets | Related Work: new sentence on RISC-V/PULP toolchains. |
| garofalo2020pulpnn | Byte/sub-byte QNN kernels for RISC-V PULP | Scalar C only | Same sentence as DORY. |
| capotondi2020cmixnn | Mixed 8/4/2-bit CNN library for Cortex-M (STM32H7) | int8 only | Same sentence as DORY. |
| scherer2024deeploy | DNN compiler emitting C with "fully static offline memory layout", tiling, double-buffering for heterogeneous RISC-V MCUs | Same static-layout goal at much smaller scope; no accelerator/NPU support | Related Work (RISC-V/PULP sentence) and Sec. III-C Memory Planner ("its output is a static arena and per-tensor offsets baked into the generated C"). |
| hymel2022edgeimpulse | Edge Impulse MLOps platform; EON compiler removes the TFLM interpreter, calls kernels directly; 25-55% less SRAM, ~35% less flash than TFLM | EON keeps TFLM kernels and TF training; mcugrad replaces both | Intro para 1 (interpreter cost claim) and Related Work (AOT generators sentence). Limitations: not compared against. |
| rotem2018glow | Graph-lowering compiler; low-level IR enables static memory allocation and copy elimination | Same idea at toy scale; mcugrad's IR is a single level | Sec. III-B Graph IR (first sentence) or Related Work "General deep learning compilers~\cite{chen2018tvm}": add rotem2018glow. |
| liu2022tinyiree | MLIR-based IREE scaled down to bare metal; static-library and EmitC deployment | No MLIR; single C file | Related Work, general-compilers sentence. |
| carnelos2024microflow | Rust compiler-based TinyML engine; reads TFLite, generates code at build time; runs on 8-bit MCUs with 2 kB RAM; smaller flash/RAM than TFLM | C99 output, own training; MicroFlow's static memory allocation via Rust macros is a close analogue | Related Work AOT sentence; Limitations (uncompared baseline). |
| kraiskil_onnx2c | ONNX-to-C generator; compile-time buffers, no malloc, only libm dependency | mcugrad's int8 path has no libm; owns the model rather than importing ONNX | Related Work AOT sentence; Sec. III-D Codegen where "never links libm" is claimed (contrast). |
| utensor | Early (2017-) TF-to-C++11 generator for Mbed; ~2 kB runtime | Same shape of artifact; mcugrad is C99 not C++, no TF | Related Work AOT sentence (establishes that model-to-source generation for MCUs predates TFLM). |
| deepc | LLVM/ONNX-based AOT compiler emitting C++ for MCUs | Not LLVM-based; C99 | Related Work AOT sentence (optional). |
| tinynn | Alibaba PyTorch-to-TFLite converter with pruning/QAT; codegen of PyTorch model source | Converter only; mcugrad has no external framework | Optional, Related Work "used as upstream producers" sentence. |
| nnom / tinymaix | Small C inference libraries with Keras/TFLite converters; static memory; TinyMaix explicitly "5 files, no CMSIS-NN" | Both are runtimes reading a model blob (NNoM builds graph at runtime; TinyMaix loads .tmdl); mcugrad emits straight-line code | Related Work: one sentence "lightweight interpreter libraries" between TFLM and AOT paragraphs. |
| espnn | Espressif optimised kernels (Xtensa assembly for S3), used by esp-tflite-micro | Not used; scalar C | Limitations: "neither comparison covers ESP-NN" already says this; add the citation there. |
| banbury2021mlperftiny | Standard tiny benchmark (KWS, VWW, IC, AD) with TFLM reference | mcugrad reports MNIST/CIFAR-10, not MLPerf Tiny | Experimental Setup "Models" para or Limitations: state that MLPerf Tiny workloads were not run. |
| vankempen2023mlonmcu | Automated benchmarking of TFLM vs. TVM across many configs/targets | mcugrad's bench/ is a two-runtime harness | Sec. V Results intro or Limitations (the harness is bespoke). |
| hasanpour2025edgemark | Benchmark automation of TFLM, Edge Impulse, Ekkono, Renesas eAI translator | Same | Optional, alongside MLonMCU. |
| pisarchyk2020efficient (existing) | Greedy-by-size and other offline arena strategies; TFLM planner basis | Same greedy heuristic re-implemented | Already cited. |
| ahn2020orderingchaos | Memory-aware node ordering for irregular graphs; ordering changes peak footprint | mcugrad's hill-climb permutes placement order, not execution order | Sec. III-C Memory Planner, hill-climb sentence. |
| lamprakos2025futureproof | Formal treatment of static memory planning (DSA) for DNNs; evaluates greedy heuristics vs. optimal | mcugrad reports greedy/best-fit/hill-climb vs. a lower bound only | Sec. III-C lower-bound sentence. |
| liberis2023pex | Partial execution compiler: split ops along channels to cut peak SRAM without extra compute | mcugrad materialises full buffers | Optional, Limitations. |
| liu2023nnsmith | Generates valid random DNNs; differential testing of TVM/ORT/TensorRT; numerical mismatch as oracle | mcugrad differential-tests two hand-built models against TFLM | Sec. V "Host bit-exactness" and/or contribution 4. |
| liu2022tzer | Coverage-guided fuzzing of TVM low-level IR + passes | Same positioning | Same place as NNSmith. |
| lin2023deepdiffer | Priority-guided differential fuzzing across DL compilers | Same | Same place as NNSmith (optional). |
| karpathy_micrograd | ~150-line scalar autograd + NN library, educational | mcugrad: tensor autograd on flat arrays plus MCU backend | Intro para 2 ("how small can the whole pipeline be") or Sec. III-A. |
| tinygrad | Sub-1000-line-core framework with training and inference, multiple accelerators | tinygrad has no MCU C99 backend and depends on numpy; mcugrad is stdlib-only | Same place as micrograd. |

## 3. BibTeX (verified; add to refs.bib as needed)

```bibtex
@article{burrello2021dory,
  title   = {{DORY}: Automatic End-to-End Deployment of Real-World {DNNs} on Low-Cost {IoT} {MCUs}},
  author  = {Burrello, Alessio and Garofalo, Angelo and Bruschi, Nazareno and Tagliavini, Giuseppe and Rossi, Davide and Conti, Francesco},
  journal = {IEEE Transactions on Computers},
  volume  = {70},
  number  = {8},
  pages   = {1253--1268},
  year    = {2021},
  doi     = {10.1109/TC.2021.3066883}
}
@article{garofalo2020pulpnn,
  title   = {{PULP-NN}: Accelerating Quantized Neural Networks on Parallel Ultra-Low-Power {RISC-V} Processors},
  author  = {Garofalo, Angelo and Rusci, Manuele and Conti, Francesco and Rossi, Davide and Benini, Luca},
  journal = {Philosophical Transactions of the Royal Society A},
  volume  = {378},
  number  = {2164},
  pages   = {20190155},
  year    = {2020},
  doi     = {10.1098/rsta.2019.0155}
}
@article{capotondi2020cmixnn,
  title   = {{CMix-NN}: Mixed Low-Precision {CNN} Library for Memory-Constrained Edge Devices},
  author  = {Capotondi, Alessandro and Rusci, Manuele and Fariselli, Marco and Benini, Luca},
  journal = {IEEE Transactions on Circuits and Systems II: Express Briefs},
  volume  = {67},
  number  = {5},
  pages   = {871--875},
  year    = {2020},
  doi     = {10.1109/TCSII.2020.2983648}
}
@article{scherer2024deeploy,
  title   = {Deeploy: Enabling Energy-Efficient Deployment of Small Language Models on Heterogeneous Microcontrollers},
  author  = {Scherer, Moritz and Macan, Luka and Jung, Victor and Wiese, Philip and Bompani, Luca and Burrello, Alessio and Conti, Francesco and Benini, Luca},
  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},
  year    = {2024},
  doi     = {10.1109/TCAD.2024.3443718},
  note    = {arXiv:2408.04413; volume/pages UNVERIFIED}
}
@inproceedings{banbury2021mlperftiny,
  title     = {{MLPerf} Tiny Benchmark},
  author    = {Banbury, Colby and Janapa Reddi, Vijay and Torelli, Peter and Holleman, Jeremy and Jeffries, Nat and Kiraly, Csaba and Montino, Pietro and Kanter, David and Ahmed, Sebastian and Pau, Danilo and others},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2021},
  note      = {arXiv:2106.07597}
}
@article{rotem2018glow,
  title   = {Glow: Graph Lowering Compiler Techniques for Neural Networks},
  author  = {Rotem, Nadav and Fix, Jordan and Abdulrasool, Saleem and Catron, Garret and Deng, Summer and Dzhabarov, Roman and Gibson, Nick and Hegeman, James and Lele, Meghan and Levenstein, Roman and others},
  journal = {arXiv preprint arXiv:1805.00907},
  year    = {2018}
}
@article{liu2022tinyiree,
  title   = {{TinyIREE}: An {ML} Execution Environment for Embedded Systems from Compilation to Deployment},
  author  = {Liu, Hsin-I Cindy and Brehler, Marius and Ravishankar, Mahesh and Vasilache, Nicolas and Vanik, Ben and Laurenzo, Stella},
  journal = {IEEE Micro},
  volume  = {42},
  pages   = {9--16},
  year    = {2022},
  doi     = {10.1109/MM.2022.3178068},
  note    = {issue number UNVERIFIED}
}
@article{hymel2022edgeimpulse,
  title   = {Edge Impulse: An {MLOps} Platform for Tiny Machine Learning},
  author  = {Hymel, Shawn and Banbury, Colby and Situnayake, Daniel and Elium, Alex and Ward, Carl and Kelcey, Mat and Baaijens, Mathijs and Majchrzycki, Mateusz and Plunkett, Jenny and Tischler, David and Grande, Alessandro and Moreau, Louis and Maslov, Dmitry and Beavis, Artie and Jongboom, Jan and Janapa Reddi, Vijay},
  journal = {arXiv preprint arXiv:2212.03332},
  year    = {2022},
  note    = {Also in Proceedings of Machine Learning and Systems 5 (2023); MLSys page numbers UNVERIFIED}
}
@inproceedings{liu2023microtvmaot,
  title     = {Deploying Machine Learning Models to Ahead-of-Time Runtime on Edge Using {MicroTVM}},
  author    = {Liu, Chen and Jobst, Matthias and Guo, Liyuan and Shi, Xinyue and Partzsch, Johannes and Mayr, Christian},
  booktitle = {Workshop on Compilers, Deployment, and Tooling for Edge AI (CODAI), Embedded Systems Week},
  year      = {2022},
  note      = {arXiv:2304.04842}
}
@article{lin2023tinymlprogress,
  title   = {Tiny Machine Learning: Progress and Futures},
  author  = {Lin, Ji and Zhu, Ligeng and Chen, Wei-Ming and Wang, Wei-Chen and Han, Song},
  journal = {IEEE Circuits and Systems Magazine},
  volume  = {23},
  number  = {3},
  pages   = {8--34},
  year    = {2023},
  doi     = {10.1109/MCAS.2023.3302182}
}
@article{carnelos2024microflow,
  title   = {{MicroFlow}: An Efficient {Rust}-Based Inference Engine for {TinyML}},
  author  = {Carnelos, Matteo and Pasti, Francesco and Bellotto, Nicola},
  journal = {Internet of Things},
  volume  = {30},
  pages   = {101498},
  year    = {2025},
  note    = {arXiv:2409.19432; journal DOI UNVERIFIED}
}
@inproceedings{vankempen2023mlonmcu,
  title     = {{MLonMCU}: {TinyML} Benchmarking with Fast Retargeting},
  author    = {van Kempen, Philipp and Stahl, Rafael and Mueller-Gritschneder, Daniel and Schlichtmann, Ulf},
  booktitle = {Proceedings of the 2023 Workshop on Compilers, Deployment, and Tooling for Edge AI (CODAI)},
  pages     = {32--36},
  year      = {2023},
  doi       = {10.1145/3615338.3618128}
}
@article{hasanpour2025edgemark,
  title   = {{EdgeMark}: An Automation and Benchmarking System for Embedded Artificial Intelligence Tools},
  author  = {Hasanpour, Mohammad Amin and Kirkegaard, Mikkel and Fafoutis, Xenofon},
  journal = {Journal of Systems Architecture},
  volume  = {167},
  pages   = {103488},
  year    = {2025},
  doi     = {10.1016/j.sysarc.2025.103488}
}
@inproceedings{ahn2020orderingchaos,
  title     = {Ordering Chaos: Memory-Aware Scheduling of Irregularly Wired Neural Networks for Edge Devices},
  author    = {Ahn, Byung Hoon and Lee, Jinwon and Lin, Jamie Menjay and Cheng, Hsin-Pai and Hou, Jilei and Esmaeilzadeh, Hadi},
  booktitle = {Proceedings of Machine Learning and Systems},
  volume    = {2},
  pages     = {44--57},
  year      = {2020}
}
@article{lamprakos2025futureproof,
  title   = {Futureproof Static Memory Planning},
  author  = {Lamprakos, Christos and Xanthopoulos, Panagiotis and Katsaragakis, Manolis and Xydis, Sotirios and Soudris, Dimitrios and Catthoor, Francky},
  journal = {arXiv preprint arXiv:2504.04874},
  year    = {2025}
}
@article{liberis2023pex,
  title   = {Pex: Memory-Efficient Microcontroller Deep Learning through Partial Execution},
  author  = {Liberis, Edgar and Lane, Nicholas D.},
  journal = {arXiv preprint arXiv:2211.17246},
  year    = {2022}
}
@inproceedings{liu2023nnsmith,
  title     = {{NNSmith}: Generating Diverse and Valid Test Cases for Deep Learning Compilers},
  author    = {Liu, Jiawei and Lin, Jinkun and Ruffy, Fabian and Tan, Cheng and Li, Jinyang and Panda, Aurojit and Zhang, Lingming},
  booktitle = {Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), Volume 2},
  pages     = {530--543},
  year      = {2023},
  doi       = {10.1145/3575693.3575707}
}
@article{liu2022tzer,
  title   = {Coverage-Guided Tensor Compiler Fuzzing with Joint {IR}-Pass Mutation},
  author  = {Liu, Jiawei and Wei, Yuxiang and Yang, Sen and Deng, Yinlin and Zhang, Lingming},
  journal = {Proceedings of the ACM on Programming Languages},
  volume  = {6},
  number  = {OOPSLA1},
  year    = {2022},
  doi     = {10.1145/3527317}
}
@inproceedings{lin2023deepdiffer,
  title     = {{DeepDiffer}: Find Deep Learning Compiler Bugs via Priority-Guided Differential Fuzzing},
  author    = {Lin, Kuiliang and Song, Xiangpu and Zeng, Yingpei and Guo, Shanqing},
  booktitle = {IEEE 23rd International Conference on Software Quality, Reliability, and Security (QRS)},
  pages     = {616--627},
  year      = {2023},
  note      = {DOI UNVERIFIED}
}
@misc{karpathy_micrograd,
  author       = {Karpathy, Andrej},
  title        = {micrograd: A tiny scalar-valued autograd engine and a neural net library},
  howpublished = {\url{https://github.com/karpathy/micrograd}},
  year         = {2020},
  note         = {Accessed 2026-09}
}
@misc{tinygrad,
  author       = {{tinygrad contributors}},
  title        = {tinygrad},
  howpublished = {\url{https://github.com/tinygrad/tinygrad}},
  year         = {2020},
  note         = {Accessed 2026-09}
}
@misc{utensor,
  author       = {{uTensor contributors}},
  title        = {{uTensor}: {TinyML} AI inference library},
  howpublished = {\url{https://github.com/uTensor/uTensor}},
  year         = {2017},
  note         = {Accessed 2026-09}
}
@misc{kraiskil_onnx2c,
  author       = {Kraiskil, Kalle},
  title        = {onnx2c: {ONNX} to {C} compiler},
  howpublished = {\url{https://github.com/kraiskil/onnx2c}},
  year         = {2020},
  note         = {Accessed 2026-09; author given name UNVERIFIED}
}
@misc{deepc,
  author       = {{AITS}},
  title        = {{deepC}: vendor independent {TinyML} deep learning library, compiler and inference framework},
  howpublished = {\url{https://github.com/ai-techsystems/deepC}},
  year         = {2019},
  note         = {Accessed 2026-09}
}
@misc{tinynn,
  author       = {{Alibaba}},
  title        = {{TinyNeuralNetwork}: an efficient and easy-to-use deep learning model compression framework},
  howpublished = {\url{https://github.com/alibaba/TinyNeuralNetwork}},
  year         = {2021},
  note         = {Accessed 2026-09}
}
@misc{nnom,
  author       = {Ma, Jianjia},
  title        = {{NNoM}: A higher-level Neural Network library for microcontrollers},
  howpublished = {\url{https://github.com/majianjia/nnom}},
  year         = {2019},
  note         = {Accessed 2026-09}
}
@misc{tinymaix,
  author       = {{Sipeed}},
  title        = {{TinyMaix}: a tiny inference library for microcontrollers},
  howpublished = {\url{https://github.com/sipeed/TinyMaix}},
  year         = {2022},
  note         = {Accessed 2026-09}
}
@misc{espnn,
  author       = {{Espressif Systems}},
  title        = {{ESP-NN}: Optimised Neural Network functions for {Espressif} chipsets},
  howpublished = {\url{https://github.com/espressif/esp-nn}},
  year         = {2025},
  note         = {Accessed 2026-09}
}
```

Not included (could not verify or not applicable): Larq Compute Engine [Bannink et al., MLSys 2021,
pp. 680-695] is verified but targets 64-bit Arm/binarized nets, not MCUs; cite only if BNNs are
discussed. ONNX Runtime has no MCU deployment mode and needs no citation. I found no 2023-2026
paper claiming bit-exact int8 agreement between an independent codegen and TFLM; do not cite
one.
