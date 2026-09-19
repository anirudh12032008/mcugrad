.PHONY: test kernels

test:
	python -m pytest -q

kernels:
	$(MAKE) -C mcugrad/_kernels
