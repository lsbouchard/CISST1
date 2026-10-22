#!/usr/bin/env python3
"""Validate generated numerical data against the manuscript equations."""

from pathlib import Path
import csv
import math
import json
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"

HBAR = 1.054571817e-34
KB = 1.380649e-23
GAMMA_E_ABS = 1.76085963023e11
N_TURN = 10.5


def read_rows(filename):
    with (DATA / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(row, key):
    return float(row[key])


def assert_close(actual, expected, label, rtol=2e-12, atol=1e-14):
    if not (math.isfinite(actual) and math.isfinite(expected)) or not math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol):
        raise AssertionError(
            f"{label}: actual={actual:.17g}, expected={expected:.17g}"
        )


def validate_constants():
    rows = read_rows("model_constants.csv")
    actual = {row["constant"]: float(row["value"]) for row in rows}
    expected = {
        "hbar": HBAR,
        "kB": KB,
        "abs_gamma_e": GAMMA_E_ABS,
        "N_turn": N_TURN,
    }
    if actual.keys() != expected.keys():
        raise AssertionError(f"constant names differ: {actual.keys()}")
    for key, value in expected.items():
        assert_close(actual[key], value, key, rtol=0.0, atol=0.0)


def validate_barnett():
    rows = read_rows("barnett_estimate.csv")
    if len(rows) != 601:
        raise AssertionError(f"expected 601 Barnett rows, found {len(rows)}")
    for index, row in enumerate(rows):
        rate = as_float(row, "R_hop_s_inv")
        omega = 2.0 * math.pi * rate / N_TURN
        assert_close(as_float(row, "Omega_rad_s_inv"), omega, f"Omega[{index}]")
        assert_close(
            as_float(row, "B_equiv_T"),
            omega / GAMMA_E_ABS,
            f"B_B[{index}]",
        )
        for temperature in (300.0, 100.0, 10.0):
            expected = math.tanh(HBAR * omega / (2.0 * KB * temperature))
            key = f"P_eq_T_{int(temperature)}"
            assert_close(as_float(row, key), expected, f"{key}[{index}]")

    selected = read_rows("barnett_selected_values.csv")
    if len(selected) != 6:
        raise AssertionError(
            f"expected 6 selected Barnett rows, found {len(selected)}"
        )
    for index, row in enumerate(selected):
        rate = as_float(row, "R_hop_s_inv")
        omega = 2.0 * math.pi * rate / N_TURN
        polarization = math.tanh(HBAR * omega / (2.0 * KB * 300.0))
        assert_close(as_float(row, "Omega_rad_s_inv"), omega, f"selected Omega[{index}]")
        assert_close(
            as_float(row, "B_equiv_T"),
            omega / GAMMA_E_ABS,
            f"selected B_B[{index}]",
        )
        assert_close(
            as_float(row, "P_eq_percent_300K"),
            100.0 * polarization,
            f"selected P_B[{index}]",
        )


def parse_tex_number(cell):
    """Parse the restricted scientific-number syntax used in the table."""

    token = cell.strip().strip("$")
    marker = r"\times10^{"
    if marker not in token:
        return float(token)
    mantissa, exponent = token.split(marker, maxsplit=1)
    return float(mantissa) * 10.0 ** int(exponent.rstrip("}"))


def validate_barnett_table():
    table_path = TABLES / "barnett_table.tex"
    rows = []
    for line in table_path.read_text(encoding="utf-8").splitlines():
        if "&" not in line or r"R_{\rm hop}" in line:
            continue
        cells = line.removesuffix(r"\\").split("&")
        rows.append([parse_tex_number(cell) for cell in cells])
    if len(rows) != 6 or any(len(row) != 4 for row in rows):
        raise AssertionError("Barnett table must contain six four-column data rows")

    for index, (rate, omega_shown, field_shown, percent_shown) in enumerate(rows):
        omega = 2.0 * math.pi * rate / N_TURN
        field = omega / GAMMA_E_ABS
        percent = 100.0 * math.tanh(HBAR * omega / (2.0 * KB * 300.0))
        assert_close(omega_shown, omega, f"table Omega[{index}]", rtol=6e-3)
        assert_close(field_shown, field, f"table B_B[{index}]", rtol=6e-3)
        assert_close(percent_shown, percent, f"table P_B[{index}]", rtol=6e-3)


def validate_relaxation():
    rows = read_rows("relaxation_response.csv")
    if len(rows) != 800:
        raise AssertionError(f"expected 800 relaxation rows, found {len(rows)}")
    for index, row in enumerate(rows):
        omega_t1 = as_float(row, "omega_T1")
        amplitude = 1.0 / math.sqrt(1.0 + omega_t1**2)
        lag = math.degrees(math.atan(omega_t1))
        assert_close(
            as_float(row, "normalized_amplitude"),
            amplitude,
            f"amplitude[{index}]",
        )
        assert_close(as_float(row, "lag_deg"), lag, f"lag[{index}]")


def validate_length_scaling():
    rows = read_rows("length_scaling.csv")
    if len(rows) != 700:
        raise AssertionError(f"expected 700 length rows, found {len(rows)}")
    for index, row in enumerate(rows):
        length = as_float(row, "normalized_length")
        drift = 1.0 - math.exp(-length)
        diffusion = 1.0 - 1.0 / math.cosh(length)
        flux = math.tanh(length)
        assert_close(
            as_float(row, "drift_exit_density_over_s_star"),
            drift,
            f"drift[{index}]",
        )
        assert_close(
            as_float(row, "diffusive_exit_density_over_s_star"),
            diffusion,
            f"diffusion[{index}]",
        )
        assert_close(
            as_float(row, "left_outward_flux_over_Ds_s_star_per_ell_s"),
            flux,
            f"flux[{index}]",
        )


def validate_diffusion_map():
    rows = read_rows("diffusion_landscape_grid.csv")
    if len(rows) != 200 * 220:
        raise AssertionError(f"expected 44000 diffusion rows, found {len(rows)}")
    for index, row in enumerate(rows):
        t1_ns = as_float(row, "T1_ns")
        diffusion = as_float(row, "D_s_m2_s")
        ell_nm = math.sqrt(diffusion * t1_ns * 1e-9) * 1e9
        assert_close(as_float(row, "ell_s_nm"), ell_nm, f"ell_s[{index}]")


def validate_contacts():
    validation = read_rows("contact_validation.csv")
    expected_validation_cases = {
        "absorbing",
        "partial",
        "reflecting",
        "asymmetric_positive_drift",
        "asymmetric_negative_drift",
        "reflecting_with_drift",
    }
    if len(validation) != len(expected_validation_cases) or {row["case"] for row in validation} != expected_validation_cases:
        raise AssertionError("contact validation cases are incomplete")
    for row in validation:
        for key in ("max_abs_ode_residual", "max_abs_boundary_residual", "max_abs_balance_residual"):
            value = as_float(row, key)
            if not math.isfinite(value) or value < 0:
                raise AssertionError(f"invalid nonnegative finite residual: {row}")
        if as_float(row, "max_abs_ode_residual") > 1e-10:
            raise AssertionError(f"ODE residual failed: {row}")
        if as_float(row, "max_abs_boundary_residual") > 1e-10:
            raise AssertionError(f"boundary residual failed: {row}")
        if as_float(row, "max_abs_balance_residual") > 1e-10:
            raise AssertionError(f"balance residual failed: {row}")

    rows = read_rows("contact_transparency.csv")
    if len(rows) != 3 * 220:
        raise AssertionError(f"expected 660 contact rows, found {len(rows)}")
    for case in ("absorbing", "partial", "reflecting"):
        lengths = sorted(as_float(r, "L_over_ell_s") for r in rows if r["case"] == case)
        if len(lengths) != 220:
            raise AssertionError(f"missing or duplicate contact samples: {case}")
        for i, value in enumerate(lengths):
            assert_close(value, .05 + (8. - .05) * i / 219, f"contact length grid {case}[{i}]")
    from solve_contact_transparency import solve_profile, residuals
    for row in validation:
        if row["case"] in {"absorbing", "partial", "reflecting"}:
            continue
        L = as_float(row, "length_over_ell")
        tl, tr, pe = (as_float(row, k) for k in ("tau_left", "tau_right", "peclet"))
        current = residuals(solve_profile(L, tl, tr, peclet=pe), tl, tr, False)
        if not all(math.isfinite(v) and 0 <= v <= 1e-10 for v in current):
            raise AssertionError(f"recomputed contact residual failed: {row['case']}")
    for index, row in enumerate(rows):
        length = as_float(row, "L_over_ell_s")
        average = as_float(row, "average_s_over_s_star")
        left_flux = as_float(row, "left_outward_flux_norm")
        right_flux = as_float(row, "right_outward_flux_norm")
        total_flux = as_float(row, "total_outward_flux_norm")
        if row["case"] not in {"partial", "reflecting", "absorbing"}:
            raise AssertionError(f"unknown contact case: {row['case']}")
        # An independent zero-drift hyperbolic solution checks actual profiles,
        # not just algebraic relations between values stored by the generator.
        t = math.tanh(length / 2)
        if row["case"] == "absorbing":
            expected_mean, expected_flux = 1 - 2 * t / length, t
        elif row["case"] == "reflecting":
            expected_mean, expected_flux = 1., 0.
        else:
            tau = as_float(row, "tau_left")
            assert_close(tau, as_float(row, "tau_right"), "symmetric plotted contacts")
            expected_flux = tau * t / (tau + t)
            expected_mean = 1 - 2 * expected_flux / length
        assert_close(as_float(row, "peclet"), 0., "plotted drift")
        assert_close(average, expected_mean, f"independent contact mean[{index}]", atol=2e-12)
        assert_close(left_flux, expected_flux, f"independent left flux[{index}]", atol=2e-12)
        assert_close(right_flux, expected_flux, f"independent right flux[{index}]", atol=2e-12)
        assert_close(total_flux, left_flux + right_flux, f"flux sum[{index}]")
        assert_close(total_flux, length * (1.0 - average), f"balance[{index}]")
        if row["case"] in {"partial", "reflecting"}:
            tau_left = as_float(row, "tau_left")
            tau_right = as_float(row, "tau_right")
            assert_close(
                left_flux,
                tau_left * as_float(row, "left_boundary_s_over_s_star"),
                f"left Robin[{index}]",
            )
            assert_close(
                right_flux,
                tau_right * as_float(row, "right_boundary_s_over_s_star"),
                f"right Robin[{index}]",
            )
        elif row["case"] == "absorbing":
            assert_close(
                as_float(row, "left_boundary_s_over_s_star"),
                0.0,
                f"left absorbing[{index}]",
            )
            assert_close(
                as_float(row, "right_boundary_s_over_s_star"),
                0.0,
                f"right absorbing[{index}]",
            )
        if row["case"] == "reflecting":
            assert_close(average, 1.0, f"reflecting mean[{index}]")


def validate_device_outputs():
    from reciprocal_device import Device, slowest_pole, infer_parameters, node_rate
    device = Device()
    rows = read_rows("device_admittance.csv")
    if len(rows) != 160:
        raise AssertionError("expected 160 admittance samples")
    for row, omega in zip(rows, np.logspace(-3, 3, 160)):
        assert_close(as_float(row, "omega"), omega, "admittance frequency")
        Y, _ = device.response(omega)
        for key, value in {"Y_cL_real": Y[0, 1].real, "Y_cL_imag": Y[0, 1].imag,
                           "Y_Lc_real": Y[1, 0].real, "Y_Lc_imag": Y[1, 0].imag,
                           "common_inverse_abs": abs(Y[0, 1] + Y[0, 2]),
                           "differential_inverse_abs": abs(Y[0, 1] - Y[0, 2]),
                           "minimum_dissipation_eigenvalue": np.linalg.eigvalsh((Y + Y.conj().T)/2).min(),
                           "reciprocity_error": np.max(abs(Y - np.diag([1., -1., -1.]) @ Y.T @ np.diag([1., -1., -1.])))}.items():
            assert_close(as_float(row, key), value, key, atol=2e-11)
    rows = read_rows("device_load_decay.csv")
    if len(rows) != 90:
        raise AssertionError("expected 90 electrical loads")
    short = device.decay_rates()[0]
    for row, load in zip(rows, np.logspace(-3, 3, 90)):
        for key, value in {"RG": load*device.G, "spatial_rate": device.decay_rates(load)[0],
                           "short_rate": short, "node_rate": node_rate(device, load)}.items():
            assert_close(as_float(row, key), value, key, atol=2e-10)
    lengths = np.geomspace(.05, 30., 18)
    exact = np.array([slowest_pole(L, 1., .2, 1.) for L in lengths])
    observed = exact * np.exp(np.random.default_rng(20260904).normal(0., .02, len(lengths)))
    fit, singular, covariance = infer_parameters(lengths, observed)
    inferred = np.exp(fit.x)
    rows = read_rows("synthetic_thickness.csv")
    if len(rows) != 18:
        raise AssertionError("expected 18 synthetic thicknesses")
    for i, row in enumerate(rows):
        for key, value in {"length": lengths[i], "exact_rate": exact[i], "synthetic_rate": observed[i],
                           "fitted_rate": slowest_pole(lengths[i], *inferred), "log_standard_deviation": .02}.items():
            assert_close(as_float(row, key), value, key, rtol=1e-8)
    rows = read_rows("synthetic_parameter_recovery.csv")
    if [r["parameter"] for r in rows] != ["D", "Gamma", "kappa"]:
        raise AssertionError("incorrect inference parameter set")
    table = (TABLES / "synthetic_inference.tex").read_text()
    for i, row in enumerate(rows):
        for key, value in {"truth": [1., .2, 1.][i], "fitted": inferred[i],
                           "local_log_standard_error": np.sqrt(covariance[i, i])}.items():
            assert_close(as_float(row, key), value, key, rtol=1e-6)
        cells = " & ".join(f"{as_float(row, k):.3f}" for k in ["truth", "fitted", "local_log_standard_error"])
        if cells not in table:
            raise AssertionError("inference table does not match data")
    summary = json.loads((DATA / "device_parameters.json").read_text())
    if summary["device_parameters"] != device.__dict__ or summary["seed"] != 20260904 or summary["fit_success"] is not True:
        raise AssertionError("incorrect device metadata")
    np.testing.assert_allclose(summary["singular_values"], singular, rtol=1e-6)
    np.testing.assert_allclose(summary["fit_parameter_scales"], fit.parameter_scales, rtol=1e-12)
    np.testing.assert_allclose(summary["log_covariance"], covariance, rtol=1e-6)
    assert_close(summary["short_rate"], short, "short rate", atol=2e-10)
    assert_close(summary["open_rate"], device.decay_rates(np.inf)[0], "open rate", atol=2e-10)
    assert_close(summary["reduced_chi_squared"], sum(fit.fun**2)/15, "reduced chi squared", rtol=1e-8)


def validate_robustness():
    from robustness import contact_fits, length_information, load_data, port_data, elimination_data
    samples, fits = contact_fits()
    expected_sets = [("contact_misspecification.csv", samples),
                     ("contact_misspecification_fits.csv", fits),
                     ("length_identifiability.csv", length_information()),
                     ("geometry_load_comparison.csv", load_data()),
                     ("asymmetric_port_response.csv", port_data())]
    for filename, expected in expected_sets:
        actual = read_rows(filename)
        if len(actual) != len(expected):
            raise AssertionError(f"incorrect sample count: {filename}")
        for i, (row, ref) in enumerate(zip(actual, expected)):
            if row.keys() != ref.keys():
                raise AssertionError(f"incorrect columns: {filename}")
            for key, value in ref.items():
                if isinstance(value, str):
                    if row[key] != value:
                        raise AssertionError(f"incorrect label: {filename}")
                else:
                    assert_close(float(row[key]), value, f"{filename}[{i}].{key}", rtol=1e-6, atol=2e-9)
    for row in read_rows("geometry_load_comparison.csv"):
        assert_close(float(row['pole_product']), float(row['electrical_prediction']),
                     "load determinant identity", rtol=1e-9)
    table = (TABLES/"contact_misspecification.tex").read_text()
    for row in fits:
        values = [row['D'], row['Gamma'], row['kappa'], 100*row['rms_log_mismatch']]
        if " & ".join(f"{value:.3f}" for value in values) not in table:
            raise AssertionError("misspecification table differs from source data")
    actual = json.loads((DATA/"dynamic_elimination.json").read_text())
    for key, value in elimination_data().items():
        np.testing.assert_allclose(actual[key], value, rtol=1e-12)


def validate_spectral_outputs():
    from spectral_tests import example_data
    modes, frequency, loads, summary = example_data()
    for filename, expected in [("spectral_modes.csv", modes), ("spectral_admittance.csv", frequency),
                               ("spectral_load_bounds.csv", loads)]:
        actual = read_rows(filename)
        if len(actual) != len(expected):
            raise AssertionError(f"incorrect spectral sample count: {filename}")
        for i, (row, reference) in enumerate(zip(actual, expected)):
            if row.keys() != reference.keys():
                raise AssertionError(f"incorrect spectral columns: {filename}")
            for key, value in reference.items():
                assert_close(float(row[key]), value, f"{filename}[{i}].{key}", rtol=1e-8, atol=1e-10)
    actual = json.loads((DATA/"spectral_parameters.json").read_text())
    if actual.keys() != summary.keys():
        raise AssertionError("incorrect spectral metadata keys")
    for key, value in summary.items():
        if isinstance(value, (str, dict)):
            if actual[key] != value:
                raise AssertionError(f"incorrect spectral metadata: {key}")
        else:
            assert_close(actual[key], value, key, rtol=1e-8, atol=1e-10)


def validate_hahn_outputs():
    from hahn_transport import example_data
    alignment, transit, baths, summary = example_data()
    for filename, expected in [("hahn_alignment.csv", alignment), ("hahn_soc_transit.csv", transit),
                               ("hahn_bath_comparison.csv", baths)]:
        actual = read_rows(filename)
        if len(actual) != len(expected):
            raise AssertionError(f"incorrect Hahn sample count: {filename}")
        for i, (row, reference) in enumerate(zip(actual, expected)):
            if row.keys() != reference.keys():
                raise AssertionError(f"incorrect Hahn columns: {filename}")
            for key, value in reference.items():
                if isinstance(value, str):
                    if row[key] != value:
                        raise AssertionError(f"incorrect bath label: {filename}")
                else:
                    assert_close(float(row[key]), value, f"{filename}[{i}].{key}", rtol=1e-9, atol=1e-12)
    actual = json.loads((DATA/"hahn_parameters.json").read_text())
    if actual.keys() != summary.keys():
        raise AssertionError("incorrect Hahn metadata keys")
    for key, value in summary.items():
        if isinstance(value, (str, dict)):
            if actual[key] != value:
                raise AssertionError(f"incorrect Hahn metadata: {key}")
        else:
            assert_close(actual[key], value, key, rtol=1e-9, atol=1e-12)


def validate_hopping_outputs():
    rows = read_rows("hopping_event_count.csv")
    if len(rows) != 3003:
        raise AssertionError("incorrect hopping event-count sample count")
    for index, row in enumerate(rows):
        epsilon = (0.005, 0.02, 0.1)[index // 1001]
        count = index % 1001
        assert_close(float(row["events"]), count, "hopping event count", rtol=0, atol=0)
        assert_close(float(row["epsilon"]), epsilon, "hopping epsilon", rtol=0, atol=0)
        expected = 1 - (1 - epsilon)**count
        assert_close(float(row["polarization_over_target"]), expected, "hopping count polarization")
    rows = read_rows("hopping_waiting_loss.csv")
    if len(rows) != 351:
        raise AssertionError("incorrect hopping waiting-loss sample count")
    for row, ratio in zip(rows, np.logspace(-3, 4, 351)):
        assert_close(float(row["hop_rate_over_wait_rate"]), ratio, "hopping clock ratio")
        assert_close(float(row["events"]), 100, "waiting-loss count", rtol=0, atol=0)
        assert_close(float(row["epsilon"]), 0.02, "waiting-loss epsilon", rtol=0, atol=0)
        # Independently sum the finite affine recurrence rather than reuse its quotient.
        contraction = 0.98 * ratio / (ratio + 1)
        expected = 0.02 * math.fsum(contraction**j for j in range(100))
        assert_close(float(row["polarization_over_target"]), expected, "hopping waiting loss")
        assert_close(float(row["loss_free"]), 1 - 0.98**100, "hopping loss-free limit")


def validate_figure_files():
    expected = {
        "fig_model_schematic.pdf",
        "fig_barnett_estimate.pdf",
        "fig_relaxation_response.pdf",
        "fig_length_scaling.pdf",
        "fig_contact_transparency.pdf",
        "fig_spin_diffusion_landscape.pdf",
        "fig_device_inference.pdf",
        "fig_reciprocal_ports.pdf",
        "fig_device_loading.pdf",
        "fig_spectral_load.pdf",
        "fig_hahn_alignment.pdf",
        "fig_hahn_transit.pdf",
        "fig_hahn_baths.pdf",
        "fig_alignment_validity.pdf",
        "fig_hopping_alignment.pdf",
        "fig_thermal_alignment_bound.pdf",
        "fig_spatial_bath.pdf",
        "fig_momentum_transport.pdf",
        "fig_alignment_memory.pdf",
    }
    actual = {path.name for path in FIGURES.glob("*.pdf")}
    if actual != expected:
        raise AssertionError(f"figure set differs: actual={sorted(actual)}")
    for filename in expected:
        if (FIGURES / filename).stat().st_size < 1_000:
            raise AssertionError(f"figure file is unexpectedly small: {filename}")


def main():
    validate_constants()
    validate_barnett()
    validate_barnett_table()
    validate_relaxation()
    validate_length_scaling()
    validate_diffusion_map()
    validate_contacts()
    validate_device_outputs()
    validate_robustness()
    validate_spectral_outputs()
    validate_hahn_outputs()
    validate_quantum_outputs()
    validate_hopping_outputs()
    validate_microscopic_controls()
    validate_alignment_extensions()
    validate_figure_files()
    print("Validated constants, table, figures, and all generated numerical data.")


def validate_alignment_extensions():
    from scipy.optimize import minimize_scalar
    from spatial_bath import sampled_dynamics
    from hahn_transport import Helix
    rows = read_rows("thermal_alignment_envelope.csv")
    if len(rows) != 321:
        raise AssertionError("incomplete thermal envelope grid")
    for row in rows:
        budget, x, peak = (float(row[k]) for k in ("C", "optimal_x", "sharp_envelope"))
        assert_close(peak, math.tanh(x)*(-math.expm1(-budget/x)), "envelope value")
        assert_close(float(row["elementary_bound"]), min(1, budget), "elementary bound")
        if peak > min(1, budget)+1e-14:
            raise AssertionError("envelope violates bound")
        numerical = minimize_scalar(lambda t: -math.tanh(math.exp(t))*(-math.expm1(-budget/math.exp(t))),
                                    bounds=(-15, 12), method="bounded")
        assert_close(peak, -numerical.fun, "independent envelope maximization", atol=3e-11)
    examples = read_rows("thermal_alignment_examples.csv")
    if len(examples) != 9:
        raise AssertionError("incomplete lifetime examples")
    for row in examples:
        t1 = float(row["hypothetical_matched_T1_ps"])*1e-12
        n, temperature = float(row["active_turns"]), float(row["temperature_K"])
        budget = math.pi*n*HBAR/(KB*temperature*t1)
        assert_close(float(row["C"]), budget, "SI thermal budget")
        omega = float(row["optimal_abs_Omega_per_s"])
        assert_close(float(row["optimal_equivalent_field_T"]), omega/GAMMA_E_ABS, "optimal field")
        assert_close(float(row["optimal_transit_ps"]), 2*math.pi*n/omega*1e12, "optimal transit")
        assert_close(float(row["sharp_envelope"]), math.tanh(HBAR*omega/(2*KB*temperature))
                     *(-math.expm1(-2*math.pi*n/(omega*t1))), "physical envelope")
    curves = read_rows("thermal_alignment_speed.csv")
    if len(curves) != 1284:
        raise AssertionError("incomplete speed curves")
    for row in curves:
        budget, x = float(row["C"]), float(row["x"])
        assert_close(float(row["polarization_over_axis"]), math.tanh(x)*(-math.expm1(-budget/x)), "speed curve")
    rows = read_rows("spatial_bath_comparison.csv")
    if len(rows) != 402:
        raise AssertionError("incomplete spatial bath grid")
    for row in rows:
        mach = float(row["mach"])
        model = Helix(omega=mach, g=.01*mach)
        for key, value in sampled_dynamics(model, mach, turns=100).items():
            assert_close(float(row[key]), value, "spatial bath "+key)
        assert_close(float(row["collective_target"]), model.target(), "collective target")
        assert_close(float(row["collective_Pz_exit"]), float(model.polarization(200*math.pi/mach)), "collective exit")
        if float(row["max_rate_over_gap"]) >= 1e-5 or float(row["max_rate_times_tau_scale"]) >= 2.4e-4 or float(row["transit_over_tau_scale"]) <= 20:
            raise AssertionError("spatial bath scale separation differs from manuscript")


def validate_microscopic_controls():
    rows = read_rows('kramers_hopping_controls.csv')
    if len(rows) != 200:
        raise AssertionError('Expected 40 cases with five times each.')
    for row in rows:
        for name in ('doublet_x', 'doublet_y', 'doublet_z'):
            assert_close(float(row[name]), 0., name, atol=1e-12)
        assert_close(float(row['trace']), 1., 'Kramers trace', atol=1e-12)
        eigenvalue = float(row['minimum_eigenvalue'])
        if not math.isfinite(eigenvalue) or eigenvalue < -1e-12:
            raise AssertionError('Nonpositive Kramers control.')
    raw = read_rows('sun2024/figure4_raw_cells.csv')
    first_sheet = raw[0]['sheet']
    cells = {r['cell']: r['original_value'] for r in raw if r['sheet'] == first_sheet}
    if cells['C1'] != 'ICISS x 5':
        raise AssertionError('Published ICISS scale label changed.')
    derived = read_rows('sun2024/conversion_lengths_nm.csv')
    reported = {r['sample']: r for r in read_rows('sun2024/supplement_table_III.csv')}
    for index, row in enumerate(derived, 2):
        if row['sample'] != cells[f'A{index}']:
            raise AssertionError('Source sample ordering mismatch.')
        assert_close(float(row['ICISS_length_nm']), float(cells[f'C{index}'])/5, 'ICISS unscaling')
        assert_close(float(row['ISHE_length_nm']), float(cells[f'B{index}']), 'ISHE source')
        original = reported[row['sample'].replace(' ', '')]
        for protocol in ('ISHE', 'ICISS'):
            expected = float(original['lambda_'+protocol+'_nm'])*float(original['theta_'+protocol])
            # Distinct published representations differ by up to 1.1%; do not overwrite either.
            assert_close(float(row[protocol+'_length_nm']), expected, protocol+' cross-source consistency', rtol=.02)
    records = read_rows('dirac_pilot/energies.csv')
    if len(records) != 6:
        raise AssertionError('Expected six DIRAC engine controls.')
    energies = {(r['model'], float(r['symmetric_bond_displacement_A'])): float(r['energy_Eh']) for r in records}
    summary = json.loads((DATA/'dirac_pilot/summary.json').read_text())
    for r in records:
        if not math.isfinite(float(r['energy_Eh'])):
            raise AssertionError('Nonfinite pilot energy.')
        tag = ('sf' if r['model'] == 'spinfree-X2C' else 'soc')+f"_{float(r['symmetric_bond_displacement_A']):+.2f}".replace('+', 'p').replace('-', 'm')
        folder = DATA/'dirac_pilot'/tag
        import hashlib
        inputs = (folder/'pilot.inp').read_bytes()+(folder/'pilot.mol').read_bytes()
        if hashlib.sha256(inputs).hexdigest() != r['input_sha256']:
            raise AssertionError('DIRAC input provenance mismatch.')
    correction = lambda q: energies['X2C-AMFI', q]-energies['spinfree-X2C', q]
    assert_close(summary['relativistic_minus_spinfree_energy_Eh'], correction(0), 'DIRAC energy difference')
    assert_close(summary['central_derivative_of_energy_difference_Eh_per_A'], (correction(.01)-correction(-.01))/.02, 'DIRAC derivative')


def validate_quantum_outputs():
    from quantum_helix import example_data
    turns, scales, quantum, summary = example_data()
    for filename, expected in [("alignment_turns.csv", turns), ("orbital_recoil_scales.csv", scales),
                               ("quantum_helix_matching.csv", quantum)]:
        actual = read_rows(filename)
        if len(actual) != len(expected):
            raise AssertionError(f"incorrect quantum sample count: {filename}")
        for i, (row, reference) in enumerate(zip(actual, expected)):
            if row.keys() != reference.keys():
                raise AssertionError(f"incorrect quantum columns: {filename}")
            for key, value in reference.items():
                tolerance = 0. if key.endswith("_J") else 1e-12
                assert_close(float(row[key]), value, f"{filename}[{i}].{key}", rtol=1e-9, atol=tolerance)
    actual = json.loads((DATA/"quantum_helix_parameters.json").read_text())
    if actual.keys() != summary.keys():
        raise AssertionError("incorrect quantum completion metadata keys")
    for key, value in summary.items():
        if isinstance(value, (str, dict)):
            if actual[key] != value:
                raise AssertionError(f"incorrect quantum metadata: {key}")
        else:
            assert_close(actual[key], value, key, rtol=1e-9, atol=0.)


if __name__ == "__main__":
    main()
