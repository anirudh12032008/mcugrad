# Citation audit (2026-10-03)

Part 1 verifies every refs.bib entry; part 2 lists missing related work with verified BibTeX and a novelty-threat assessment. Only entries verified online are included; UNVERIFIED items are marked.

## Part 1: refs.bib verification

# refs.bib verification (2026-10-03)

Sources: Crossref API, arXiv API/abs, proceedings.mlr.press, usenix.org, GitHub API/pages, publisher/search pages. DBLP was blocked (Anubis). Status: OK / FIX / UNVERIFIED.

## Table (non-OK first)

| key | status | what is wrong | source |
|---|---|---|---|
| tf104605 | FIX | note says "open as of Sept 2026"; issue is CLOSED (opened 17 Nov 2025 by kuriakosejom is correct; title correct) | https://github.com/tensorflow/tensorflow/issues/104605 |
| microtvm | FIX | URL 404s (tvm.apache.org/docs/topic/microtvm/index.html). Title "microTVM: TVM on bare-metal" matches the versioned page | https://tvm.apache.org/docs/v0.8.0/topic/microtvm/index.html |
| kraiskil_onnx2c | FIX (resolved) | No GitHub display name; LICENSE.txt lists "Kalle Raiskila" first among copyright holders (also multi-author). Repo created 2020-08-01 (year OK). Add author = {Raiskila, Kalle}. Key `kraiskil` fine | https://raw.githubusercontent.com/kraiskil/onnx2c/master/LICENSE.txt ; https://api.github.com/repos/kraiskil/onnx2c |
| burrello2021dory | FIX (resolved) | number = 8 (Crossref: TC 70(8):1253-1268, Aug 2021). Other fields OK | https://api.crossref.org/works/10.1109/TC.2021.3066883 |
| scherer2024deeploy | FIX (resolved) | add volume 43, number 11, pages 4009--4020, month Nov 2024. DOI/authors OK. arXiv comment says ESWEEK-CASES 2024 (TCAD special issue) | https://api.crossref.org/works?query.bibliographic=Deeploy... ; https://arxiv.org/abs/2408.04413 |
| hymel2022edgeimpulse | FIX (resolved) | Published at MLSys 2023 (Proc. MLSys vol 5), not arXiv-only. MLSys proceedings give NO page numbers -> omit pages (UNVERIFIED if any exist). Authors OK | https://proceedings.mlsys.org/paper_files/paper/2023/hash/49fe55f5e9574714dda575bfb2177662-Abstract-mlsys2023.html ; https://arxiv.org/abs/2212.03332 |
| carnelos2024microflow | FIX (resolved) | add doi 10.1016/j.iot.2025.101498 (Internet of Things 30, art. 101498, Mar 2025). Vol/article/year already right. Key says 2024 (arXiv year) - cosmetic | Crossref query (title match) |
| liu2022tinyiree | FIX (resolved) | number = 5 (IEEE Micro 42(5):9-16, Sept 2022) | https://api.crossref.org/works/10.1109/MM.2022.3178068 |
| kahn2022flashlight | FIX (resolved) | pages 10557--10574 (PMLR 162) | https://proceedings.mlr.press/v162/kahn22a.html |
| lin2023deepdiffer | FIX (resolved) | doi 10.1109/QRS60937.2023.00066; pp. 616-627 confirmed | Crossref + search |
| hasanpour2025edgemark | FIX (resolved) | volume 167, article no. 103488 (Crossref), Oct 2025. DOI OK; add volume, use `pages={103488}`/`articleno` | https://api.crossref.org/works/10.1016/j.sysarc.2025.103488 |
| gemmlowp | FIX | year 2017 but repo created 2015-07-06 | https://api.github.com/repos/google/gemmlowp |
| telamalloc (maas2023telamalloc) | FIX (minor) | add pages 123--137 (Crossref) | https://api.crossref.org/works/10.1145/3567955.3567961 |
| moffitt2023minimalloc | FIX (minor) | add pages 238--252 | https://api.crossref.org/works/10.1145/3623278.3624752 |
| kierstead1988firstfit | FIX (minor) | add doi 10.1137/0401048 | Crossref |
| kierstead2016firstfit | FIX (minor) | add doi 10.1016/j.ejc.2015.05.015 | Crossref |
| nagel2020adaround | FIX (minor) | add pages 7197--7206 | https://proceedings.mlr.press/v119/nagel20a.html |
| steiner2023model | FIX (minor) | add pages 32618--32632 | https://proceedings.mlr.press/v202/steiner23a.html |
| bouthillier2021variance | FIX (minor) | pages 747--769 (single search-snippet source; treat as likely, not fully verified) | search snippet of proceedings.mlsys.org |
| tflitequantspec | FIX (minor) | URL 301-redirects to https://developers.google.com/edge/litert/models/quantization_spec (content confirmed) | fetched |
| picotflmicro | FIX (minor) | Repo created 2020-11-23; commit dfea53b is dated 2024-12-27 (author Pete Warden), but bib year = 2026. Year should be 2024 if it is the commit year | api.github.com commits/dfea53b |
| mlperftinyrules | OK (note) | repo created 2020-06-01; year 2021 defensible (v0.5 release). Leave | https://api.github.com/repos/mlcommons/tiny |
| pisarchyk2020efficient | OK (note) | arXiv comment: MLSys 2020 Workshop on Resource-Constrained ML (add as note) | arXiv 2001.03288 |
| banbury2021micronets | OK | MLSys 2021, vol 3, pp 517-532 confirmed. Author listed "Matas" - source lists "Ramon Matas Navarro" (MLSys lists Matas); keep | https://proceedings.mlsys.org/paper_files/paper/2021/hash/c4d41d9619462c534b7b61d1f772385e-Abstract.html |
| lin2020mcunet | OK | NeurIPS 2020 = vol 33; authors match | https://proceedings.neurips.cc/paper/2020/file/86c51678350f656dcc7f490a43946ee5-Paper.pdf |
| ahn2020ordering | OK | MLSys 2020, vol 2, pp 44-57 confirmed. NOTE: search snippets name only Ahn and Lee on UCSD page; full author list (6 authors) NOT independently confirmed -> UNVERIFIED author list | arXiv 2003.02369 |
| shin2026int8portable | OK | arXiv 2609.16085, Yuyeong Shin, submitted 14 Sep 2026, title exact | https://arxiv.org/abs/2609.16085 |
| chen2026deterministic | OK | arXiv 2609.00363, Teng-Ruei Chen, submitted 25 Aug 2026, title exact (ID prefix 2609 for an August submission is odd but the page resolves with that ID) | https://arxiv.org/abs/2609.00363 |
| chhetri2026rp2040 | OK | arXiv 2603.19340, authors/title exact, v6 Aug 2026 | https://arxiv.org/abs/2603.19340 |
| david2021tflm | OK | MLSys 3, pp 800-811, authors match | proceedings.mlsys.org 6c44dc73... |
| chen2018tvm | OK | OSDI 18, pp 578-594 | https://www.usenix.org/conference/osdi18/presentation/chen |
| lai2018cmsisnn | OK | arXiv 1801.06601 | arXiv API |
| lin2021mcunetv2 | OK | NeurIPS 34, authors match | proceedings.neurips.cc 1371bccec... |
| lin2022ondevice | OK | NeurIPS 35, authors match | papers.neurips.cc |
| jacob2018quantization | OK | CVPR 2018 pp 2704-2713 | search |
| krishnamoorthi2018quantizing | OK | 1806.08342 | arXiv |
| lecun1998gradient | OK | Proc. IEEE 86(11):2278-2324 | Crossref |
| krizhevsky2009cifar | UNVERIFIED | tech report (Univ. Toronto 2009) not looked up; well-known, no change | - |
| ioffe2015batchnorm | OK | ICML 2015 pp 448-456 (PMLR 37) | proceedings.mlr.press |
| paszke2019pytorch | UNVERIFIED | not individually fetched (NeurIPS 32, 2019; known) | - |
| howard2017mobilenets | OK | 1704.04861 | arXiv |
| picosdk | OK | 2.1.1 released 2025-02-19; repo raspberrypi/pico-sdk | GitHub API |
| tflitemicro | OK | repo exists; commit 9f638f1 exists (2026-09-21) | GitHub API |
| espidf | OK | espressif/esp-idf exists (created 2016); "v5.x" not version-checked | GitHub API |
| esptflitemicro | OK | component resolves | https://components.espressif.com/components/espressif/esp-tflite-micro |
| utensor | OK | uTensor/uTensor created 2017-09-21 | GitHub API |
| nnom | OK | Jianjia Ma, created 2019-01-21 | GitHub API |
| tinymaix | OK | sipeed/TinyMaix created 2022-08-08 | GitHub API |
| espnn | OK | created 2022-01-10 | GitHub API |
| garofalo2020pulpnn | OK | Phil Trans R Soc A 378(2164):20190155, 2020 | Crossref |
| capotondi2020cmixnn | OK | TCAS-II 67(5):871-875, 2020 | Crossref |
| liu2022microtvmaot | OK | arXiv 2304.04842 (CODAI 2022 at ESWeek); authors OK | arXiv |
| rotem2018glow | OK | arXiv 1805.00907; authors prefix match | arXiv |
| lin2023tinymlprogress | OK | IEEE CAS Mag 23(3):8-34 | Crossref |
| karpathy2020micrograd | OK | created 2020-04-13 | GitHub API |
| karpathy2024llmc | OK | created 2024-04-08 | GitHub API |
| tinygrad | OK | created 2020-10-18 | GitHub API |
| buchsbaum2003opt | OK | STOC 2003 pp 556-564 | Crossref |
| liberis2019reordering | OK | 1910.05110 | arXiv |
| tvmusmp | OK | apache/tvm PR 9704 "[USMP] Hill Climb allocator", merged 2022-01-14 (author d-smirnov) | GitHub |
| nagel2021whitepaper, gholami2021survey, wu2020integer | OK | arXiv IDs/authors/titles match | arXiv |
| nagel2019dfq | OK | ICCV 2019 pp 1325-1334 | search |
| banner2019post | OK | NeurIPS 32 (2019), authors match | papers.neurips.cc |
| migacz2017tensorrt | OK | GTC 2017 slides s7310 exist | on-demand.gputechconf.com/gtc/2017/presentation/s7310-8-bit-inference-with-tensorrt.pdf |
| sheng2018quantfriendly | OK | arXiv 1803.08607; EMC2 2018 (IEEE doi 10.1109/EMC2.2018.00011) | arXiv |
| banbury2021mlperftiny | OK | arXiv 2106.07597; NeurIPS 2021 D&B | arXiv/NeurIPS |
| vankempen2023mlonmcu | OK | CODAI 2023 pp 32-36 | Crossref |
| hoefler2015scientific | OK | SC15; Crossref pages 1-12 (optional add) | Crossref |
| liu2023nnsmith | OK | ASPLOS 23 vol 2 pp 530-543 | Crossref |
| liu2022tzer | OK | PACMPL 6(OOPSLA1), doi OK | Crossref |
| rpi2024tflm | OK | Alasdair Allan, 31 Jan 2024 | raspberrypi.com |
| tflmc | OK | cpetig/tflite_micro_compiler created 2020-05-08 | GitHub API |
| acmbadging | OK | v1.1, 24 Aug 2020, URL resolves in search | acm.org |
| pineau2021reproducibility | OK | JMLR 22(164):1-20 | jmlr.org |
| picard2021seed | OK | 2109.08203 | arXiv |
| jordan2024variance | OK | ICLR 2024 | openreview pEGSdJu52I |

Not individually checked: kierstead author set verified; paszke/krizhevsky only by knowledge (marked above).

## Corrected BibTeX

```bibtex
@misc{tf104605,
  author       = {{TensorFlow issue \#104605}},
  title        = {Issue Replicating {TF-Lite} {Conv2D} Quantized Inference Output},
  howpublished = {\url{https://github.com/tensorflow/tensorflow/issues/104605}},
  year         = {2025},
  note         = {Opened 17 Nov 2025; closed as of Oct 2026}
}
@misc{microtvm,
  title        = {{microTVM}: {TVM} on bare-metal},
  author       = {{Apache TVM Community}},
  howpublished = {\url{https://tvm.apache.org/docs/v0.8.0/topic/microtvm/index.html}},
  year         = {2020},
  note         = {Accessed 2026-10}
}
@misc{kraiskil_onnx2c,
  author       = {Raiskila, Kalle},
  title        = {onnx2c: {ONNX} to {C} compiler},
  howpublished = {\url{https://github.com/kraiskil/onnx2c}},
  year         = {2020},
  note         = {Accessed 2026-10}
}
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
@article{scherer2024deeploy,
  title   = {Deeploy: Enabling Energy-Efficient Deployment of Small Language Models on Heterogeneous Microcontrollers},
  author  = {Scherer, Moritz and Macan, Luka and Jung, Victor and Wiese, Philip and Bompani, Luca and Burrello, Alessio and Conti, Francesco and Benini, Luca},
  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},
  volume  = {43},
  number  = {11},
  pages   = {4009--4020},
  year    = {2024},
  doi     = {10.1109/TCAD.2024.3443718},
  note    = {arXiv:2408.04413}
}
@inproceedings{hymel2023edgeimpulse,
  title     = {Edge Impulse: An {MLOps} Platform for Tiny Machine Learning},
  author    = {Hymel, Shawn and Banbury, Colby and Situnayake, Daniel and Elium, Alex and Ward, Carl and Kelcey, Mat and Baaijens, Mathijs and Majchrzycki, Mateusz and Plunkett, Jenny and Tischler, David and Grande, Alessandro and Moreau, Louis and Maslov, Dmitry and Beavis, Artie and Jongboom, Jan and Janapa Reddi, Vijay},
  booktitle = {Proceedings of Machine Learning and Systems},
  volume    = {5},
  year      = {2023},
  note      = {arXiv:2212.03332; MLSys proceedings list no page numbers}
}
% (key renamed hymel2022edgeimpulse -> hymel2023edgeimpulse; keep old key if \cite already uses it)
@article{carnelos2024microflow,
  title   = {{MicroFlow}: An Efficient {Rust}-Based Inference Engine for {TinyML}},
  author  = {Carnelos, Matteo and Pasti, Francesco and Bellotto, Nicola},
  journal = {Internet of Things},
  volume  = {30},
  pages   = {101498},
  year    = {2025},
  doi     = {10.1016/j.iot.2025.101498},
  note    = {arXiv:2409.19432}
}
@article{liu2022tinyiree,
  title   = {{TinyIREE}: An {ML} Execution Environment for Embedded Systems from Compilation to Deployment},
  author  = {Liu, Hsin-I Cindy and Brehler, Marius and Ravishankar, Mahesh and Vasilache, Nicolas and Vanik, Ben and Laurenzo, Stella},
  journal = {IEEE Micro},
  volume  = {42},
  number  = {5},
  pages   = {9--16},
  year    = {2022},
  doi     = {10.1109/MM.2022.3178068}
}
@inproceedings{kahn2022flashlight,
  title     = {Flashlight: Enabling Innovation in Tools for Machine Learning},
  author    = {Kahn, Jacob and Pratap, Vineel and Likhomanenko, Tatiana and Xu, Qiantong and Hannun, Awni and Cai, Jeff and Tomasello, Paden and Lee, Ann and Grave, Edouard and Avidov, Gilad and Steiner, Benoit and Liptchinsky, Vitaliy and Synnaeve, Gabriel and Collobert, Ronan},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {162},
  pages     = {10557--10574},
  year      = {2022},
  note      = {arXiv:2201.12465}
}
@inproceedings{lin2023deepdiffer,
  title     = {{DeepDiffer}: Find Deep Learning Compiler Bugs via Priority-Guided Differential Fuzzing},
  author    = {Lin, Kuiliang and Song, Xiangpu and Zeng, Yingpei and Guo, Shanqing},
  booktitle = {2023 IEEE 23rd International Conference on Software Quality, Reliability, and Security (QRS)},
  pages     = {616--627},
  year      = {2023},
  doi       = {10.1109/QRS60937.2023.00066}
}
@article{hasanpour2025edgemark,
  title   = {{EdgeMark}: An Automation and Benchmarking System for Embedded Artificial Intelligence Tools},
  author  = {Hasanpour, Mohammad Amin and Kirkegaard, Mikkel and Fafoutis, Xenofon},
  journal = {Journal of Systems Architecture},
  volume  = {167},
  pages   = {103488},
  year    = {2025},
  doi     = {10.1016/j.sysarc.2025.103488},
  note    = {arXiv:2502.01700}
}
@misc{gemmlowp,
  author       = {{Google LLC}},
  title        = {gemmlowp: a small self-contained low-precision {GEMM} library},
  howpublished = {\url{https://github.com/google/gemmlowp}},
  note         = {\texttt{doc/quantization.md}, \texttt{fixedpoint/fixedpoint.h}},
  year         = {2015}
}
@misc{tflitequantspec,
  author       = {{Google LLC}},
  title        = {{LiteRT} 8-bit Quantization Specification},
  howpublished = {\url{https://developers.google.com/edge/litert/models/quantization_spec}},
  note         = {Accessed 2026-10},
  year         = {2026}
}
@misc{picotflmicro,
  author       = {{Raspberry Pi Ltd}},
  title        = {pico-tflmicro: {TensorFlow} {Lite} for Microcontrollers for the {RP2040}},
  howpublished = {\url{https://github.com/raspberrypi/pico-tflmicro}},
  note         = {Commit dfea53b (27 Dec 2024)},
  year         = {2024}
}
@inproceedings{maas2023telamalloc,
  title     = {{TelaMalloc}: Efficient On-Chip Memory Allocation for Production Machine Learning Accelerators},
  author    = {Maas, Martin and Beaugnon, Ulysse and Chauhan, Arun and Ilbeyi, Berkin},
  booktitle = {Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), Volume 1},
  pages     = {123--137},
  year      = {2023},
  doi       = {10.1145/3567955.3567961}
}
@inproceedings{moffitt2023minimalloc,
  title     = {{MiniMalloc}: A Lightweight Memory Allocator for Hardware-Accelerated Machine Learning},
  author    = {Moffitt, Michael D.},
  booktitle = {Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), Volume 4},
  pages     = {238--252},
  year      = {2023},
  doi       = {10.1145/3623278.3624752}
}
@article{kierstead1988firstfit,
  title   = {The Linearity of First-Fit Coloring of Interval Graphs},
  author  = {Kierstead, Henry A.},
  journal = {SIAM Journal on Discrete Mathematics},
  volume  = {1},
  number  = {4},
  pages   = {526--530},
  year    = {1988},
  doi     = {10.1137/0401048}
}
@article{kierstead2016firstfit,
  title   = {First-Fit Coloring on Interval Graphs Has Performance Ratio at Least 5},
  author  = {Kierstead, Henry A. and Smith, David A. and Trotter, William T.},
  journal = {European Journal of Combinatorics},
  volume  = {51},
  pages   = {236--254},
  year    = {2016},
  doi     = {10.1016/j.ejc.2015.05.015}
}
@inproceedings{nagel2020adaround,
  title     = {Up or Down? {Adaptive} Rounding for Post-Training Quantization},
  author    = {Nagel, Markus and Amjad, Rana Ali and van Baalen, Mart and Louizos, Christos and Blankevoort, Tijmen},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {119},
  pages     = {7197--7206},
  year      = {2020}
}
@inproceedings{steiner2023model,
  title     = {{MODeL}: Memory Optimizations for Deep Learning},
  author    = {Steiner, Benoit and Elhoushi, Mostafa and Kahn, Jacob and Hegarty, James},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {202},
  pages     = {32618--32632},
  year      = {2023}
}
@inproceedings{bouthillier2021variance,
  author    = {Bouthillier, Xavier and Delaunay, Pierre and Bronzi, Mirko and Trofimov, Assya and Nichyporuk, Brennan and Szeto, Justin and Mohammadi Sepahvand, Nazanin and Raff, Edward and Madan, Kanika and Voleti, Vikram and Ebrahimi Kahou, Samira and Michalski, Vincent and Arbel, Tal and Pal, Chris and Varoquaux, Ga{\"e}l and Vincent, Pascal},
  title     = {Accounting for Variance in Machine Learning Benchmarks},
  booktitle = {Proceedings of Machine Learning and Systems},
  volume    = {3},
  pages     = {747--769},
  year      = {2021}
}
```

## Open items (could not verify)
- ahn2020ordering: full 6-author list not independently confirmed (only Ahn and Lee seen); title/venue/vol/pages confirmed.
- bouthillier2021variance pages: single source.
- krizhevsky2009cifar, paszke2019pytorch: not fetched.
- Repo @misc "Accessed 2026-09" notes: pages resolved in Oct 2026; leave or bump.
- Year convention for @misc repos is inconsistent (creation year for most, commit/access year for picotflmicro, tflitemicro, picosdk); decide one rule.

## Part 2: missing related work and novelty threats

# Missing references (verified online 2026-10-03)

Caveats: dblp.org, dl.acm.org, neurips.cc proceedings were blocked from my fetcher (domain check failed). Bibliographic facts below come from arXiv pages, publisher/venue pages, and search-result snippets quoting ACM DL / semantic scholar. Page numbers/DOIs are included only where a result stated them. refs.bib itself could NOT be re-read (worktree was removed mid-task); duplicates were checked against the key list I read at the start (see "Already in refs.bib" below).

## Already in refs.bib — update, don't add
- **TinyEngine**: it is the MCUNet paper (NeurIPS 2020, arXiv 2007.10319: TinyNAS + TinyEngine). Same entry as `lin2020mcunet`; cite it for TinyEngine. Also in MCUNetV2 (arXiv 2110.15352) and on-device training. Repo: github.com/mit-han-lab/tinyengine. No new entry needed; optionally add misc:
```bibtex
@misc{tinyengine,
  title  = {{TinyEngine}: memory-efficient inference library for microcontrollers},
  author = {{MIT HAN Lab}},
  howpublished = {\url{https://github.com/mit-han-lab/tinyengine}},
  note   = {Accessed 2026-10-03}
}
```
  Where: related work (MCU inference engines).
- **CMSIS-NN (`lai2018cmsisnn`)**: I found NO published venue; only arXiv:1801.06601 (2018). The "MLSys 2020 TinyML workshop" idea is not supported. Keep as arXiv. (Authors per arXiv: Liangzhen Lai, Naveen Suda, Vikas Chandra.)
- **Pisarchyk & Lee (`pisarchyk2020efficient`)**: arXiv 2001.03288 states venue "MLSys 2020 Workshop on Resource-Constrained Machine Learning (ReCoML 2020)". If the entry is a plain arXiv article, add `note = {Presented at the MLSys 2020 ReCoML Workshop}`.
- **Serenity / Ordering Chaos (`ahn2020ordering`)**: OK. arXiv 2003.02369: Byung Hoon Ahn, Jinwon Lee, Jamie Menjay Lin, Hsin-Pai Cheng, Jilei Hou, Hadi Esmaeilzadeh; "Published as a conference paper at MLSys 2020 (Oral)". Entry should be `@inproceedings`, booktitle Proceedings of Machine Learning and Systems 2 (MLSys 2020).
- **MLPerf Tiny (`banbury2021mlperftiny`)**: published version is NeurIPS 2021 Datasets and Benchmarks Track (confirmed by the datasets-benchmarks-proceedings.neurips.cc paper listing). Update entry to inproceedings, booktitle "Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS 2021)". arXiv 2106.07597 author list: Colby Banbury, Vijay Janapa Reddi, Peter Torelli, Jeremy Holleman, Nat Jeffries, Csaba Kiraly, Pietro Montino, David Kanter, Sebastian Ahmed, Danilo Pau, Urmish Thakker, Antonio Torrini, Peter Warden, Jay Cordaro, Giuseppe Di Guglielmo, Javier Duarte, Stephen Gibellini, Videet Parekh, Honson Tran, Nhan Tran, Niu Wenxu, Xu Xuesong. (The NeurIPS-listed author order differs slightly; check the camera-ready PDF before final.)
- `shin2026int8portable` is already in refs.bib (arXiv 2609.16085, "Is INT8 Portable?", Yuyeong Shin, 14 Sep 2026). I read it: it does NOT discuss float32 vs float64 multiplier precision.

## Verified new entries

### Differential testing of DL libraries
```bibtex
@inproceedings{pham2019cradle,
  author    = {Pham, Hung Viet and Lutellier, Thibaud and Qi, Weizhen and Tan, Lin},
  title     = {{CRADLE}: Cross-Backend Validation to Detect and Localize Bugs in Deep Learning Libraries},
  booktitle = {Proceedings of the 41st International Conference on Software Engineering (ICSE)},
  year      = {2019},
  pages     = {1027--1038},
  doi       = {10.1109/ICSE.2019.00107}
}
```
Cross-backend inconsistency checking across TensorFlow/CNTK/Theano; the origin of differential testing for DL libraries. Where: related work (differential testing); evaluation (methodology motivation).

```bibtex
@inproceedings{guo2020audee,
  author    = {Guo, Qianyu and Xie, Xiaofei and Li, Yi and Zhang, Xiaoyu and Liu, Yang and Li, Xiaohong and Shen, Chao},
  title     = {Audee: Automated Testing for Deep Learning Frameworks},
  booktitle = {Proceedings of the 35th IEEE/ACM International Conference on Automated Software Engineering (ASE)},
  year      = {2020},
  pages     = {486--498},
  doi       = {10.1145/3324884.3416571}
}
```
Search-based generation of models/weights/inputs for TF/PyTorch/CNTK/Theano; reports inconsistencies, crashes, NaNs. Related work (differential testing).

```bibtex
@inproceedings{wang2020lemon,
  author    = {Wang, Zan and Yan, Ming and Chen, Junjie and Liu, Shuang and Zhang, Dongdi},
  title     = {Deep Learning Library Testing via Effective Model Generation},
  booktitle = {Proceedings of the 28th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE)},
  year      = {2020},
  pages     = {788--799},
  doi       = {10.1145/3368089.3409761}
}
```
LEMON: mutation-based model generation guided to amplify inconsistencies; ACM SIGSOFT Distinguished Paper. Related work (differential testing); cite with CRADLE/Audee as "none target int8 MCU runtimes".

### Model conversion / deployment faults
```bibtex
@inproceedings{chen2021deploymentfaults,
  author    = {Chen, Zhenpeng and Yao, Huihan and Lou, Yiling and Cao, Yanbin and Liu, Yuanqiang and Wang, Haoyu and Liu, Xuanzhe},
  title     = {An Empirical Study on Deployment Faults of Deep Learning Based Mobile Applications},
  booktitle = {Proceedings of the 43rd International Conference on Software Engineering (ICSE)},
  year      = {2021},
  eprint    = {2101.04930}, archivePrefix = {arXiv}
}
```
304 deployment issues, conversion is a major fault stage; motivates cross-runtime checking. Intro / related work. (Pages/DOI not verified.)

```bibtex
@inproceedings{jajal2024converters,
  author    = {Jajal, Purvish and Jiang, Wenxin and Tewari, Arav and Kocinare, Erik and Woo, Joseph and Sarraf, Anusha and Lu, Yung-Hsiang and Thiruvathukal, George K. and Davis, James C.},
  title     = {Analysis of Failures and Risks in Deep Learning Model Converters: A Case Study in the {ONNX} Ecosystem},
  booktitle = {Proceedings of the 33rd ACM SIGSOFT International Symposium on Software Testing and Analysis (ISSTA)},
  year      = {2024},
  eprint    = {2303.17708}, archivePrefix = {arXiv}
}
```
~75% of converter defects are in node conversion; ~1/3 of failures yield silently wrong models. Related work/intro (silent numerical divergence). (Pages/DOI not verified.)

```bibtex
@inproceedings{louloudakis2023faultloc,
  author    = {Louloudakis, Nikolaos and Gibson, Perry and Cano, Jos{\'e} and Rajan, Ajitha},
  title     = {Fault Localization for Buggy Deep Learning Framework Conversions in Image Recognition},
  booktitle = {Proceedings of the 38th IEEE/ACM International Conference on Automated Software Engineering (ASE)},
  year      = {2023},
  eprint    = {2306.06157}, archivePrefix = {arXiv}
}
```
Conversions among PyTorch/Keras/TF/TFLite cause up to 100% label discrepancy; found a precision error in a converter. Related work. (Venue per arXiv comment "ASE56229.2023"; verify before final.)

```bibtex
@article{louloudakis2025fetafix,
  author  = {Louloudakis, Nikolaos and Gibson, Perry and Cano, Jos{\'e} and Rajan, Ajitha},
  title   = {{FetaFix}: Automatic Fault Localization and Repair of Deep Learning Model Conversions},
  journal = {arXiv preprint arXiv:2312.15101},
  year    = {2025}
}
```
(arXiv v2 revised 26 Apr 2025; earlier title Fix-Con. Venue not verified.) Related work.

```bibtex
@article{qiu2026xcheck,
  author  = {Qiu, Yuxin and Wang, Jiyuan and Badhe, Ronak and Limpanukorn, Ben and Kim, Miryung and Zhang, Qian},
  title   = {Finding Compiler-Platform Interaction Bugs in Deep Learning Pipelines via Cross-Layer Constraints},
  journal = {arXiv preprint arXiv:2606.18421},
  year    = {2026}
}
```
XCheck; 2,034 bug-revealing cases in TVM/ONNX-MLIR/etc. incl. integer overflows and silent miscompilations. Related work (DL-compiler testing, beside NNSmith/Tzer).

### Cross-runtime int8 divergence (2026)
```bibtex
@article{romero2026dispatch,
  author  = {Cruz Romero, Sebasti{\'a}n A. and Maldonado Guerra, Shenied E.},
  title   = {{INT8} Quantization Makes {ARM} Edge Inference Dispatch-Invariant},
  journal = {arXiv preprint arXiv:2607.23227},
  year    = {2026}
}
```
Byte-identical INT8 QDQ outputs across ARM microarchitectures (same ONNX Runtime; not cross-runtime). Related work; contrast: same runtime, different hardware vs. our different runtimes.

```bibtex
@article{chen2026integeralibi,
  author  = {Chen, Teng-Ruei},
  title   = {The Integer Alibi: Localizing Cross-Kernel Divergence in {INT8}-Quantized {LLM} Inference},
  journal = {arXiv preprint arXiv:2608.13756},
  year    = {2026}
}
```
Divergence between CUTLASS and Triton INT8 GEMM localized to scale application and output rounding after the exact accumulator; power-of-two scales give bit-identical outputs. Closest conceptual relative of the scale-precision rule (see Novelty threats). Quantization section.

### Quantization / TFLite arithmetic
```bibtex
@misc{tflm_fouble_issue,
  author = {{veblush}},
  title  = {Fix ``Fouble'' (Fake Double) Precision Errors Across {TFLM} Kernels},
  howpublished = {tflite-micro issue \#3271, \url{https://github.com/tensorflow/tflite-micro/issues/3271}},
  year   = {2025},
  note   = {Opened 2025-12-18, open. Accessed 2026-10-03}
}
```
TFLM kernels multiply in float32 then widen to double; fixes must stay bit-exact with TFLite reference. Quantization section (TFLM itself has float-precision pitfalls; our rule targets the multiplier derivation).

```bibtex
@misc{provost2026mixedrounding,
  author = {Provost, Brian},
  title  = {Mixed rounding behavior in quantized model using {TFL} Interpreter},
  howpublished = {TensorFlow/Google AI Developers Forum, \url{https://discuss.ai.google.dev/t/mixed-rounding-behavior-in-quantized-model-using-tfl-interpreter/138662}},
  year   = {2026},
  note   = {Posted 2026-04-08. Accessed 2026-10-03}
}
```
Reports TFLite reference kernels use double rounding for ADD/MUL/SUB/DEPTHWISE_CONV_2D but single rounding for CONV_2D/FC/MEAN; poster modified CMSIS-NN to match. Quantization section / threats to validity (per-op rounding variants).

```bibtex
@misc{ruy,
  author = {{Google}},
  title  = {The ruy matrix multiplication library},
  howpublished = {\url{https://github.com/google/ruy}},
  note   = {Accessed 2026-10-03}
}
```
TFLite's default ARM CPU GEMM; supports float and int8 quantized. Evaluation (what the TFLite desktop reference path uses); related to existing `gemmlowp` entry.

gemmlowp docs (already `gemmlowp` in bib): doc/quantization.md describes multiplying int32 by a positive real via a fixed-point multiplier in [1/2,1) plus right shift; it does not specify float32 vs float64 derivation of the real multiplier. SaturatingRoundingDoublingHighMul is defined in gemmlowp `fixedpoint/fixedpoint.h`; cite the repo (not re-fetched). No new entry beyond `gemmlowp`; suggest adding `note` with the file path.

```bibtex
@article{jain2020qnn,
  author  = {Jain, Animesh and Bhattacharya, Shoubhik and Masuda, Masahiro and Sharma, Vin and Wang, Yida},
  title   = {Efficient Execution of Quantized Deep Learning Models: A Compiler Approach},
  journal = {arXiv preprint arXiv:2006.10226},
  year    = {2020}
}
```
TVM QNN dialect for pre-quantized models. Related work (compiler handling of quantized graphs); quantization section.

### Memory-driven quantization, surveys, books
```bibtex
@inproceedings{rusci2020memorydriven,
  author    = {Rusci, Manuele and Capotondi, Alessandro and Benini, Luca},
  title     = {Memory-Driven Mixed Low Precision Quantization for Enabling Deep Network Inference on Microcontrollers},
  booktitle = {Proceedings of Machine Learning and Systems (MLSys)},
  volume    = {2},
  year      = {2020}
}
```
Mixed 8/4/2-bit, integer-only graph, memory-constrained on STM32H7. Related work; planner section (memory-driven design) and future work (sub-8-bit). (Pages not verified.)

```bibtex
@article{ray2022tinyml,
  author  = {Ray, Partha Pratim},
  title   = {A review on {TinyML}: State-of-the-art and prospects},
  journal = {Journal of King Saud University -- Computer and Information Sciences},
  volume  = {34},
  number  = {4},
  pages   = {1595--1623},
  year    = {2022},
  doi     = {10.1016/j.jksuci.2021.11.019}
}
```
Intro (TinyML survey). (Issue number 4 stated in search result.)

```bibtex
@book{warden2019tinyml,
  author    = {Warden, Pete and Situnayake, Daniel},
  title     = {{TinyML}: Machine Learning with {TensorFlow} {Lite} on {Arduino} and Ultra-Low-Power Microcontrollers},
  publisher = {O'Reilly Media},
  year      = {2019},
  isbn      = {9781492052043}
}
```
Intro. (ISBN per bookseller listings.)

### AOT / C-generating stacks
```bibtex
@misc{tvmrfc0046,
  title  = {{RFC} 0046: Module-based Model Runtime Interface for {AOT}},
  howpublished = {apache/tvm-rfcs, \url{https://github.com/apache/tvm-rfcs/blob/main/rfcs/0046-module-based-model-runtime-for-aot.md}},
  note   = {Accessed 2026-10-03}
}
```
Documents microTVM's AOT executor (AOT is described there as a must-have for embedded). Related work (AOT C emission), beside `liu2022microtvmaot`. Authors not verified.

```bibtex
@misc{edgeimpulse_eon,
  title  = {{EON} Compiler},
  author = {{Edge Impulse}},
  howpublished = {\url{https://docs.edgeimpulse.com/studio/projects/deployment/eon-compiler}},
  note   = {Accessed 2026-10-03}
}
```
Compiles LiteRT/TFLite flatbuffers to C++ on the vendor's servers incl. memory planning; claims 25-65% less RAM, 10-35% less flash, "same accuracy as TFLite" -- but does NOT claim bit-exactness. Related work / evaluation baselines (closest industrial AOT TFLite->C). Cite alongside `hymel2022edgeimpulse`.

```bibtex
@misc{xcubeai,
  title  = {{X-CUBE-AI}: {AI} expansion pack for {STM32CubeMX}},
  author = {{STMicroelectronics}},
  howpublished = {\url{https://www.st.com/en/embedded-software/x-cube-ai.html}},
  note   = {Data brief: \url{https://www.st.com/resource/en/data_brief/x-cube-ai.pdf}. Accessed 2026-10-03}
}
```
Converts Keras/TFLite/ONNX models to optimized C (STEdgeAI-Core technology; closed source). Related work. (The st.com product page URL is inferred; the data brief PDF and ST wiki URLs were returned by search; use the data brief URL as primary if unsure.)

```bibtex
@misc{deepc,
  title  = {{deepC}: vendor independent {TinyML} deep learning library, compiler and inference framework},
  author = {{AITS (AI Tech Systems)}},
  howpublished = {\url{https://github.com/ai-techsystems/deepC}},
  note   = {Apache-2.0; ONNX front end, LLVM toolchain, C++ output. Accessed 2026-10-03}
}
```
ONNX->LLVM AOT compiler for MCUs (cAInvas platform). Int8 support not verified. Related work (low priority).

```bibtex
@article{urbann2020nncg,
  author  = {Urbann, Oliver and Camphausen, Simon and Moos, Arne and Schwarz, Ingmar and Kerner, S{\"o}ren and Otten, Maximilian},
  title   = {A {C} Code Generator for Fast Inference and Simple Deployment of Convolutional Neural Networks on Resource Constrained Systems},
  journal = {arXiv preprint arXiv:2001.05572},
  year    = {2020}
}
```
NNCG: single-function plain ANSI C, weights as constants, depends only on math.h; compared against XLA and Glow. Closest prior "dependency-free C emitter"; int8 not mentioned in abstract (fp32 focus; needs libm unlike ours). Related work.

## Novelty threats (honest)

1. **AmbiqAI/helia-core-tester, issue #215 and PR #219 (26-27 Sep 2026; merged)**. A CMSIS-NN-style kernel test generator computed per-channel effective scales as float32 (NumPy), producing Q31 multipliers with >=7 trailing zero bits that differ from TFLite's double-precision `QuantizeMultiplier`; on Cortex-M55, 55/81 per-channel convolve and 16/16 transpose-conv cases emitted at least one differing multiplier; near rounding boundaries output differs by 1 LSB; fix = compute in float64 plus a regression test vs TFLite's multiplier. This is essentially the same rule and mechanism as the headline "scale-precision rule", published about one week before today. It is an issue/PR, not a paper, and covers a test generator rather than an AOT compiler, but a reviewer who finds it will call the observation not novel. Must cite (as `@misc`) and reposition the contribution: systematic characterization (how often multipliers/logits change, across models/layers), a rule stated for cross-runtime bit-exactness, and the end-to-end evidence. Also an earlier PR #214 for the depthwise generator in the same repo is referenced by issue #215 (not fetched; date unknown, before 26 Sep 2026).
2. **tflite-micro #3271 ("Fouble")** (18 Dec 2025, open): float-then-widen precision bugs inside TFLM kernels, with the explicit constraint to stay bit-exact with TFLite reference. Not about multiplier derivation from converter scales (it lists activation/elementwise/softmax/svdf kernels, not conv multipliers), but documents the same class of float32-vs-double hazard; do not claim the hazard class as new.
3. **Chen 2026 "Integer Alibi" (arXiv 2608.13756)**: diagnoses INT8 cross-kernel divergence as scale application and output rounding after the exact accumulator; power-of-two scales give bit-identical results. GPU LLM setting, not MCU/TFLM, and it does not derive a float32/float64 multiplier rule. Cite it and say ours is the first (as far as verified) fix for CNN/TFLM requantization multipliers.
4. **Provost forum post (8 Apr 2026)**: TFLite reference kernels mix single and double rounding by op; mismatch vs CMSIS-NN had to be handled by editing CMSIS-NN. Shows cross-implementation int8 mismatch is already known in practice; supports motivation but also pre-empts "no one had observed rounding mismatches."
5. **Shin 2026 "Is INT8 Portable?" (already cited)** and **Romero 2026**: measurement studies of INT8 portability/determinism; neither covers requantization multiplier precision. Low threat, but they pre-empt the claim that cross-platform INT8 non-portability is unstudied.
6. **Prior bit-exact-vs-TFLM generators**: I found no peer-reviewed paper claiming a bit-exact-vs-TFLM AOT generator. Edge Impulse EON claims "same accuracy as TFLite" (not bit-exact); TFLM-compatible CMSIS-NN is validated bit-exact by Arm/TFLM tests (documented in tflite-micro, not re-verified here). The helia-core-tester project (AmbiqAI) does check generated kernel outputs against TFLite goldens, i.e., it is a bit-exact-vs-TFLite generator for kernel tests; therefore avoid the unqualified claim "first bit-exact generator". Also an existing `tflmc`/TFLM-based entries are in refs.bib already.
7. **Prior train-to-C full stacks**: found MicroAI (Novac et al., Sensors 2021, 21(9):2984, "Quantization and Deployment of Deep Neural Networks on Microcontrollers"; MDPI page returned 403, so details UNVERIFIED beyond the title/search snippet "framework to perform end-to-end training, quantization and deployment on MCUs"), NNCG (C emitter), DORY, Edge Impulse (cloud train+EON), STM32Cube.AI. None is from-scratch with an in-house autograd; "dependency-free from-scratch" remains defensible, but "first end-to-end train-to-C" is not. Karpathy llm.c / micrograd entries already in refs.bib cover the minimalist-stack angle.
8. **Memory planner**: Pisarchyk & Lee (greedy by size/breadth), TFLM arena planner, TinyEngine, Serenity, MODeL, TelaMalloc, MiniMalloc already pre-empt any novelty claim for the greedy/heuristic planner itself; frame it as engineering/ablation, not a contribution.

## Could not verify
- CMSIS-NN published venue (none found; arXiv only).
- Ahn et al. "other relevant" papers: not searched beyond Serenity.
- Any verified-compilation (CompCert-style) work for NN-to-C: searches returned only CompCert itself and unrelated SMT verification of quantized NNs (arXiv 2106.05997, not fetched). 'Vehicle' and 'Halide-to-C' not verified; do not cite. If you want a CompCert cite for a future-work line: Leroy, "Formal verification of a realistic compiler", CACM 52(7), 2009 -- NOT verified here.
- Novac et al. MicroAI bibliographic details (MDPI 403).
- DBLP/ACM DL records for CRADLE/Audee/LEMON (blocked); facts come from search snippets that quoted ACM DL and publisher pages.
- STM32Cube.AI/X-CUBE-AI exact product-page URL; deepC int8 support; microTVM RFC authors.
- Hu et al. 2022 "Characterizing and Understanding the Behavior of Quantized Models" (arXiv 2204.04220, Hu, Guo, Cordy, Xie, Ma, Papadakis, Le Traon): verified as an arXiv preprint (8 Apr 2022), about fp32-vs-quantized disagreement, tangential; venue not found, omitted.
- TinyEngine as a separate paper: none exists; it is part of MCUNet.
- Rusci et al. page range; Jajal/Chen/Louloudakis page numbers and DOIs.
