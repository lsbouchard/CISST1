PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: all reproduce quick figures transport check test
.NOTPARALLEL:
all: reproduce

reproduce: figures transport check

figures:
	$(PYTHON) scripts/generate_figures.py
	$(PYTHON) scripts/solve_contact_transparency.py
	$(PYTHON) scripts/reciprocal_device.py
	$(PYTHON) scripts/robustness.py
	$(PYTHON) scripts/spectral_tests.py
	$(PYTHON) scripts/hahn_transport.py
	$(PYTHON) scripts/plot_hahn_baths.py
	$(PYTHON) scripts/quantum_helix.py
	$(PYTHON) scripts/hopping_transport.py
	$(PYTHON) scripts/kramers_hopping.py
	$(PYTHON) scripts/alignment_bounds.py
	$(PYTHON) scripts/spatial_bath.py
	$(PYTHON) scripts/alignment_memory.py
	$(PYTHON) scripts/alignment_protocols.py

transport:
	$(PYTHON) scripts/winding_transfer.py
	$(PYTHON) scripts/winding_transfer.py --reservoirs
	$(PYTHON) scripts/benchmark_momentum.py --resume
	$(PYTHON) scripts/check_momentum.py --calculate-controls
	$(PYTHON) scripts/contact_sweep.py --calculate
	$(PYTHON) scripts/plot_momentum_contacts.py
	$(PYTHON) scripts/check_momentum.py

quick: figures test
	$(PYTHON) scripts/check_outputs.py --skip-transport

test:
	$(PYTHON) -m unittest discover -s scripts -p 'test_*.py'

check: test
	$(PYTHON) scripts/check_outputs.py
	$(PYTHON) scripts/check_momentum.py
	$(PYTHON) scripts/contact_sweep.py
