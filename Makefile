.PHONY: run-pipeline test clean

run-pipeline:
	python -m src.pipeline

test:
	pytest tests/

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__
	rm -rf .pytest_cache
