.PHONY: install dev test lint gate quick canonical certify dist clean

install:
	python -m pip install -e .

dev:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

gate:
	python verify_build.py

certify:
	python tools/certify_precision.py --digits 40 60 80 100 120 --json certification.json

quick:
	qfmt --config configs/quick.yaml --output outputs/quick

canonical:
	qfmt --config configs/canonical.yaml --output outputs/canonical

# Release archive built from the committed tree, plus its checksum.
dist:
	@rm -rf dist && mkdir -p dist
	@V=$$(python -c "import tomllib,pathlib;print(tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['version'])"); \
	git archive --format=zip --prefix=qfmt-research-simulator-$$V/ -o dist/qfmt-research-simulator-$$V.zip HEAD; \
	cd dist && sha256sum qfmt-research-simulator-$$V.zip > SHA256SUMS.txt && cat SHA256SUMS.txt

clean:
	rm -rf outputs/quick_local .pytest_cache build dist *.egg-info src/*.egg-info certification.json
