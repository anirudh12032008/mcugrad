.PHONY: test kernels m2-mnist m6-codegen

test:
	python -m pytest -q

kernels:
	$(MAKE) -C mcugrad/_kernels

m2-mnist:
	python3 bench/train.py --dataset mnist --epochs 5

m6-codegen:
	python3 bench/bench_codegen.py
