.PHONY: check demo

check:
	uv sync --locked --group dev
	uv run ruff check src tests scripts
	uv run pytest --cov=prelude_hub --cov-report=term-missing --cov-report=xml --cov-fail-under=100

demo:
	uv run hub demo --workspace "$$(mktemp -d /tmp/prelude-demo.XXXXXX)"
