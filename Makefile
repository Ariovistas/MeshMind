.PHONY: install lint test test-fast demo evaluate serve showcase docker clean

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

test-fast:
	pytest -q --deselect tests/test_cli_more.py::test_evaluate_command_writes_csv_and_charts

demo:
	meshmind --workspace demo-output/workspace demo --out demo-output --samples 800

evaluate:
	meshmind evaluate --out docs/charts --samples 1500

showcase:
	python examples/seed_showcase.py showcase-ws
	meshmind --workspace showcase-ws serve

serve:
	meshmind serve

docker:
	docker compose up --build

clean:
	rm -rf demo-output showcase-ws meshmind-workspace .pytest_cache .ruff_cache build dist src/*.egg-info
