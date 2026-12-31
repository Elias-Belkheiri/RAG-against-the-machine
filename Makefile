.PHONY: install run debug clean lint

install:
	uv sync

run:
	uv run python -m src index --max_chunk_size 2000

debug:
	uv run python -m pdb -m src index --max_chunk_size 2000

clean:
	rm -rf __pycache__ .mypy_cache .pytest_cache data/processed/ data/output/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
