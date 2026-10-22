PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: all reproduce quick figures transport validate test
.NOTPARALLEL:
all: reproduce

reproduce: figures transport validate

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

transport:
	$(PYTHON) scripts/benchmark_momentum.py --resume
	$(PYTHON) scripts/validate_momentum.py --calculate-controls
	$(PYTHON) scripts/contact_sweep.py --calculate
	$(PYTHON) scripts/plot_momentum_contacts.py
	$(PYTHON) scripts/validate_momentum.py

quick: figures test
	$(PYTHON) scripts/validate_outputs.py --skip-transport

test:
	$(PYTHON) -m unittest discover -s scripts -p 'test_*.py'

validate: test
	$(PYTHON) scripts/validate_outputs.py
	$(PYTHON) scripts/validate_momentum.py
	$(PYTHON) scripts/contact_sweep.py
