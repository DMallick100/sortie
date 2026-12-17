.PHONY: setup test lint web sim-test web-test up

setup:
	cd web && npm ci
	cd sim && uv sync

test: web-test sim-test

web-test:
	cd web && npm test

sim-test:
	cd sim && uv run pytest

lint:
	cd web && npx oxlint src
	cd sim && uv run ruff check . && uv run ruff format --check .

web:
	cd web && npm run dev

up:
	docker compose up
