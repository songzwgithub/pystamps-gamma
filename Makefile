PYTHON ?= python
DIST_DIR ?= dist

.PHONY: help check-python check-rust install install-editable build smoke test-v2 clean

help:
	@echo "pySTAMPS-GAMMA V2 Baseline targets"
	@echo "  make check-python       Check Python >= 3.12"
	@echo "  make check-rust         Check Cargo/Rust"
	@echo "  make install            Install from source"
	@echo "  make install-editable   Editable source install"
	@echo "  make build              Build sdist + wheel"
	@echo "  make smoke              Import Python, native extension and run V2 selftest"
	@echo "  make test-v2            Run pytest on V2 baseline suite"
	@echo "  make clean              Remove generated build artifacts"

check-python:
	@$(PYTHON) -c 'import sys; assert sys.version_info >= (3,12), "Python >= 3.12 is required"; print("Python:", sys.version.split()[0])'

check-rust:
	@command -v cargo >/dev/null 2>&1 || { echo "ERROR: cargo not found. Install Rust first."; exit 2; }
	@cargo --version
	@rustc --version

install: check-python check-rust
	$(PYTHON) -m pip install .

install-editable: check-python check-rust
	$(PYTHON) -m pip install -e .

build: check-python check-rust
	$(PYTHON) -m pip install --upgrade build setuptools-rust
	rm -rf build $(DIST_DIR)
	$(PYTHON) -m build --sdist --wheel

smoke:
	$(PYTHON) -c 'import pystamps; import pystamps.kernels._stage2_native as n; print("pySTAMPS:", pystamps.__version__); print("native:", n.__file__)'
	$(PYTHON) -m pystamps.measurement selftest
	@command -v pystamps >/dev/null
	pystamps --help >/dev/null
	@echo "PASS: pySTAMPS V2 baseline smoke test"

test-v2:
	$(PYTHON) -m pytest tests/test_measurement_v2_baseline.py

clean:
	rm -rf build dist
	rm -rf ./*.egg-info
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
