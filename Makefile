.PHONY: test kernels m2-mnist

test:
	python -m pytest -q

kernels:
	$(MAKE) -C mcugrad/_kernels

m2-mnist:
	python3 bench/train.py --dataset mnist --epochs 5
