.PHONY: setup lint test native labs release-gate render clean

PYTHON ?= uv run python

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	MPLBACKEND=Agg uv run pytest -v

native:
	cmake -B build-native -S native -DCMAKE_BUILD_TYPE=Release
	cmake --build build-native -j
	./build-native/edge_asr_cli

labs:
	$(PYTHON) labs/lab01_from_scratch_streaming_and_quant.py
	$(PYTHON) labs/lab02_production_sherpa_vi_benchmark.py
	$(PYTHON) labs/lab03_streaming_release_gate_and_cpp.py

release-gate:
	$(PYTHON) -m edge_asr.release_gate \
		--run-date "$$(date -u +%Y-%m-%d)" \
		--output-dir artifacts/release-gate \
		--report-md reports/latest-release-gate.qmd \
		--force

render:
	quarto render

clean:
	rm -rf artifacts build-native _site .quarto .pytest_cache .ruff_cache
