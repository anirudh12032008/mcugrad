# GPU backend: 40 questions to be ready for

Questions a GPU software engineer would ask about `mcugrad/codegen/cuda/`. No answers, on purpose.
The material to answer from is in [gpu-backend.md](gpu-backend.md), [DECISIONS.md](DECISIONS.md)
("GPU backend kernels") and `results/GPU_MILESTONE_*.md`.

## Execution model and kernels
1. Why one thread per output element? What occupancy does that give on a T4 for your smallest layer, and does it matter there?
2. Why 256 threads per block? What would you check before changing it, and what limits does compute capability 7.5 put on it?
3. Your direct convolution reads each input value from global memory many times. How many times per value for a 3x3 conv with 64 output channels, and where does the cache hierarchy save you or fail to?
4. Why no shared-memory tiling? Under what layer shapes would tiling start to win, and how would you know from a profile?
5. Walk through how a warp's 32 threads map to memory addresses in `k_conv_f32` for NHWC. Which loads are coalesced, which are broadcasts, and which are neither?
6. Why NHWC and not NCHW for a GPU? What would change in the conv, pool and transpose kernels if you switched?
7. Your depthwise kernel does 9 multiply-adds per output. Is it compute-bound or memory-bound, and what is its arithmetic intensity?
8. The fully connected kernel keeps weights as `[K, M]`. Why that layout? What happens to coalescing if M is 10?
9. Your softmax gives one thread a whole row. When does that break down, and what would a warp-per-row version look like?
10. `k_transpose` has coalesced writes and strided reads. Why that choice, and how would a shared-memory transpose change it?
11. Integer division and modulo turn the thread index into coordinates in every kernel. What do they cost on the GPU, and how would you remove them?
12. Why pass shapes as kernel arguments instead of compile-time constants, given that you re-emit the model per batch size anyway?

## Numerics
13. Why can the fp32 GPU result differ from your Python reference at all? Name every source of difference.
14. Defend the tolerance `1e-4|r| + 1e-4 max|r|`. Where does it come from, and what bug could hide under it?
15. What does `-fmad=true` do to a conv sum, and why did you keep it on? What did the `-fmad=false` fuzz show?
16. Your channel-blocked fp32 kernel is not bit-identical to the baseline even though the order of additions is the same. Explain exactly why.
17. Why is the int8 path byte-identical regardless of how threads are scheduled? What would break that guarantee?
18. Show that `Σ (x - zp) w = dp4a(x, w) - zp · dp4a(0x01010101, w)` is exact in int32. What happens on overflow?
19. How does `mg_requant` handle `INT32_MIN * INT32_MIN`, a shift of 31, and negative ties? How did you test it on the GPU rather than the host?
20. Average pooling divides by different counts in fp32 and int8. Why, and why is that not a bug?

## Memory and the runtime
21. What exactly does `cudaMalloc` promise about alignment, and why do you check the pointer yourself?
22. How does the arena planner decide two activations can share bytes? What would go wrong if a kernel read its output buffer as input?
23. Your arena is planned for one stream. What breaks if two inferences run at once on different streams?
24. Weights live in global memory, not `__constant__` memory. Why? When would constant memory be the better choice?
25. You copy inputs from pageable host memory. What does that cost compared with pinned memory, and how does it show up in your end-to-end numbers?
26. Is there any allocation, implicit synchronisation or host round trip on the inference path? How do you prove it?

## Measurement
27. How do you know your GPU timings measure the GPU and not the launch queue? What does `cudaEventElapsedTime` return if you forget to synchronise?
28. Why time windows of k back-to-back inferences instead of one inference per measurement? What does that hide?
29. What does your "device" number exclude that a user would pay for, and what does "e2e" still exclude?
30. How did you make sure PyTorch computed the same function as your kernels? Why pin TF32 off on a T4, which has no TF32?
31. `cudnn.benchmark = True` lets cuDNN choose algorithms. Is that fair to PyTorch, unfair to you, or neither?
32. Why compare against PyTorch eager and PyTorch with CUDA Graphs? Which is the honest baseline for batch 1?
33. Your CPU baseline is int8 and your GPU fp32 rows are fp32. Which comparisons in your tables are like for like, and which are not?
34. At batch 1, is your GPU latency limited by the kernels or by the launches? Show it from the profile, not from intuition.

## Optimisations and scope
35. You chose the three optimisations before you had a GPU profile. Which profile result would have told you that choice was wrong?
36. What does a CUDA Graph actually remove, and why should it help batch 1 more than batch 256?
37. Channel blocking cuts input loads by 4x. Why might it still not speed up a layer, and when could it slow one down?
38. `__dp4a` is only used when the channel counts are multiples of 4. What fraction of your models' MACs does that cover, and what about the first layer?
39. Name the single biggest reason cuDNN beats your kernels at batch 256, and what it would take to close half of that gap without a library.
40. Which of your claims would you withdraw if the GPU run disagreed with the host shim on even one fuzz seed?
