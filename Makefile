PYTHON ?= python3

.PHONY: all figures validate test junction junction-validate junction-figures momentum feasibility-check material-check material-data anharmonic-check anharmonic-report
all: validate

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
	$(PYTHON) scripts/validate_momentum.py --render --quick
	$(PYTHON) scripts/plot_momentum_contacts.py

validate: figures
	$(PYTHON) scripts/test_alignment_memory.py
	$(PYTHON) scripts/validate_outputs.py
	$(PYTHON) scripts/test_models.py
	$(PYTHON) scripts/test_hopping_transport.py
	$(PYTHON) scripts/test_kramers_hopping.py
	$(PYTHON) scripts/test_alignment_extensions.py
	$(PYTHON) scripts/test_junction_transport.py
	$(PYTHON) scripts/validate_junction.py
	$(PYTHON) scripts/test_momentum_transport.py
	$(PYTHON) scripts/validate_momentum.py

test:
	$(PYTHON) scripts/test_alignment_memory.py
	$(PYTHON) scripts/test_models.py
	$(PYTHON) scripts/test_hopping_transport.py
	$(PYTHON) scripts/test_kramers_hopping.py
	$(PYTHON) scripts/test_alignment_extensions.py
	$(PYTHON) scripts/test_junction_transport.py
	$(PYTHON) scripts/test_momentum_transport.py

momentum:
	$(PYTHON) scripts/benchmark_momentum.py
	$(PYTHON) scripts/validate_momentum.py --calculate-controls
	$(PYTHON) scripts/validate_momentum.py

.PHONY: contact-sweep
contact-sweep:
	$(PYTHON) scripts/contact_sweep.py --calculate
	$(PYTHON) scripts/plot_momentum_contacts.py

junction:
	$(PYTHON) scripts/benchmark_junction.py
	$(PYTHON) scripts/validate_junction.py

junction-validate:
	$(PYTHON) scripts/test_junction_transport.py
	$(PYTHON) scripts/validate_junction.py

junction-figures:
	$(PYTHON) scripts/benchmark_junction.py --plots-only

feasibility-check:
	$(PYTHON) scripts/test_feasibility_transport.py
	$(PYTHON) scripts/test_secular_feasibility.py
	$(PYTHON) scripts/feasibility_constraints.py
	$(PYTHON) scripts/matched_hopping_feasibility.py
	$(PYTHON) scripts/secular_feasibility.py

material-check:
	$(PYTHON) scripts/test_sun_material.py

material-data:
	$(PYTHON) scripts/sun_charge_constraints.py
	$(PYTHON) scripts/sun_hanle.py
	$(PYTHON) scripts/sun_detector_dynamics.py

anharmonic-check:
	$(PYTHON) scripts/test_sun_anharmonic.py
	$(PYTHON) scripts/check_sun_structures.py

anharmonic-report:
	$(PYTHON) scripts/sun_intersite_transport.py
	$(PYTHON) scripts/summarize_sun_anharmonic.py

.PHONY: driven-check driven-report
driven-check:
	$(PYTHON) scripts/test_sun_driven.py

driven-report:
	$(PYTHON) scripts/summarize_sun_driven.py
