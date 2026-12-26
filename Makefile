.PHONY: setup test lint typecheck check web sim-server sim-test web-test up

# Ports for local dev. Override to run beside other servers, e.g. `make sim-server SIM_PORT=8019`
# and `make web SIM_PORT=8019 WEB_PORT=5199` (the web dev server proxies to the sim on SIM_PORT).
SIM_PORT ?= 8000
WEB_PORT ?= 5173

setup:
	cd web && npm ci
	cd sim && uv sync

test: web-test sim-test

web-test:
	cd web && npm test

sim-test:
	cd sim && uv run pytest

lint: typecheck
	cd web && npx oxlint src
	cd sim && uv run ruff check . && uv run ruff format --check .

typecheck:
	cd web && npx tsc -b

# Everything CI runs, plus the production web build.
check: lint test
	cd web && npm run build

web:
	cd web && SIM_SERVER_URL=http://localhost:$(SIM_PORT) npm run dev -- --port $(WEB_PORT) --strictPort

sim-server:
	cd sim && uv run uvicorn sortie.server:app --port $(SIM_PORT) --reload

up:
	docker compose up
