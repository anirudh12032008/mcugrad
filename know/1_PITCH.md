# mcugrad: a train-to-C chain that matches TensorFlow Lite Micro bit for bit

**In one sentence:** mcugrad trains a small neural network in plain Python, shrinks it to 8-bit integers and emits one C file that gives exactly the same outputs as Google's TensorFlow Lite Micro (TFLM) on a Raspberry Pi Pico and an ESP32-S3.

## 30 seconds, aloud
"Chips that run neural networks usually use three separate tools: train, convert, interpret. Nobody checks the whole chain. I built the whole chain in one Python codebase, ending in a single C file with no library. Compared with Google's runtime, it differed in the last digit on a few images. The cause: scaling factors must be rounded to 32-bit floats first, because that is what the model file stores. With that rule, outputs match byte for byte on both boards."

## 2 minutes, aloud
"Code generators such as TinyEngine, microTVM AOT, tflmc and onnx2c remove TFLM's interpreter, but each takes a model trained and converted elsewhere, so the converter sits outside any test. I wrote the whole chain: training, graph passes, quantization, memory planning, C emission, each stage checked against the previous one. The last check, against TFLM, found tiny output differences that accuracy never shows. A CMSIS-NN test-generator issue had reported the mechanism, so I claim the measurement, not the discovery. On the Pico my C beats TFLM with CMSIS-NN on speed, flash and RAM. On the ESP32-S3 TFLM's SIMD kernels win, and I say so."

## Problem
Chips with kilobytes of memory cannot run a normal framework, and a port that is only "about the same" cannot be certified as the model you tested.

## Gap
TFLM and CMSIS-NN (interpreter, Arm kernels) are the baseline, here also the oracle. TinyEngine/MCUNet, microTVM AOT, tflmc and onnx2c generate code but start from a converted model. The helia-core-tester issue reported the float32 mechanism without measuring how often it matters.

## New
No component is new. One codebase buys a check between adjacent stages, and the float32-scale rule is measured: over <!-- macro:ScaleRndTrainedModels -->24 trained graphs, <!-- macro:ScaleRndTrainedMultsDiffPct -->99.0% of multipliers change and <!-- macro:ScaleRndTrainedGraphsWithDiff -->17 graphs give a different logit.

**Headline:** on the RP2040, bit-identical to TFLM and <!-- macro:DevLatRatioRpTflmMnistCnn -->1.43x (MNIST) and <!-- macro:DevLatRatioRpTflmCifarMobilenet -->1.20x (CIFAR-10) faster than TFLM with CMSIS-NN.

## Three first questions
1. **Why not just use TFLM?** It is the reference we match. The gain is a testable chain, plus less flash and RAM.
2. **Is the rule new?** No; the measurement is. On the CIFAR-10 MobileNet, <!-- macro:ScaleRndCifarOneZeroSgdSZeroImagesLogitDiff -->32 of <!-- macro:ScaleRndCifarOneZeroSgdSZeroNImages -->10,000 images differ and <!-- macro:ScaleRndCifarOneZeroSgdSZeroArgmaxFlips -->2 change class, at unchanged accuracy.
3. **Where do you lose?** ESP32-S3: TFLM with SIMD takes <!-- macro:DevLatRatioEspTflmMnistCnn -->0.47x and <!-- macro:DevLatRatioEspTflmCifarMobilenet -->0.26x our time. Two models, two boards.
