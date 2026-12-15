.PHONY: dev test lint cov demo clean
dev:
	pip install -e ".[dev]"
test:
	pytest -q
cov:
	pytest --cov=src/llmeval --cov-report=term-missing
lint:
	ruff check src tests examples
demo:
	python examples/significance_demo.py
clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
