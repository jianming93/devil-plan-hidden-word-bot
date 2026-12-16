.DEFAULT_GOAL := test

.PHONY: run test lint typecheck pre-commit install-hooks download-vectors integration-test trial-run

# Starts the Telegram bot. Needs BOT_TOKEN in .env and the downloaded word vectors.
run:
	uv run python main.py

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

# Downloads the GoogleNews word2vec vectors (about 1.7 GB) into ~/gensim-data
download-vectors:
	uv run python -m gensim.downloader --download word2vec-google-news-300

# Plays whole games on a small built-in vector file. Not part of `make test` or CI.
integration-test:
	uv run pytest -m "integration and not real_vectors" --no-cov

# Plays a full 4-player game against the downloaded vectors and prints what happened
trial-run:
	uv run pytest -m real_vectors -s -rs --no-cov
