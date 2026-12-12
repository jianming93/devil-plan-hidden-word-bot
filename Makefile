.DEFAULT_GOAL := test

.PHONY: test lint typecheck pre-commit install-hooks

test:
	uv run pytest

lint:
	uv run ruff check
	uv run ruff format --check

typecheck:
	uv run ty check

pre-commit:
	uv run prek run --all-files

install-hooks:
	uv run prek install --hook-command "uv run prek"
