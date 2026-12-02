.PHONY: setup data run test clean

setup:
	pip install -e ".[dev]"

data:
	python -m sevcode.download --year 2024

run:
	python -m sevcode.pipeline --config config.yaml

test:
	pytest -q

clean:
	rm -rf outputs
