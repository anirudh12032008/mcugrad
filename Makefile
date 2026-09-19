.PHONY: test kernels m2-mnist m6-codegen m5-quant

test:
	python -m pytest -q

kernels:
	$(MAKE) -C mcugrad/_kernels

m2-mnist:
	python3 bench/train.py --dataset mnist --epochs 5

m5-quant:
	python3 bench/bench_quant.py

m6-codegen:
	python3 bench/bench_codegen.py
