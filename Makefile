PYTHON = uv run python
MAIN   = -m src

install:
	uv sync

run:
	$(PYTHON) $(MAIN)

debug:
	$(PYTHON) -m pdb $(MAIN)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -name "*.pyc" -delete

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any \
	              --warn-unused-ignores \
	              --ignore-missing-imports \
	              --disallow-untyped-defs \
	              --check-untyped-defs