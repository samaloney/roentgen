import json
from pathlib import Path

import numpy as np
import pytest

import astropy.units as u

from roentgen.absorption.material import Material, Response, Stack
from roentgen.response import compton
from roentgen.response.fluorescence import _escape_factor, fluorescence_escape
from roentgen.util import get_element_symbol, get_material_density

_SSW_TEST_DIR = Path(__file__).parent / "data" / "resp_calc_sswidl"
_COUNT_AREA = u.ct * u.cm**2 / u.photon  # counts per photon/cm2 of fluence
_SSW_CASES = sorted(p.stem for p in _SSW_TEST_DIR.glob("*.json"))

# density (g/cm3) for detector materials made fo more than one element,
# matching the constants in in fluorescence.pro/det_xsec.pro
_COMPOUND_DETECTORS = {
    "NaI": ({"Na": 22.99, "I": 126.90}, 3.67),
    "CsI": ({"Cs": 132.9, "I": 126.9}, 4.51),
    "CdTe": ({"Cd": 112.4, "Te": 127.6}, 5.85),
}


def _make_detector(name, thickness_cm):
    if name in _COMPOUND_DETECTORS:
        composition, density = _COMPOUND_DETECTORS[name]
        return Material(
            composition, thickness_cm * u.cm, density=density * u.g / u.cm**3, database="mcmaster"
        )
    return Material(name, thickness_cm * u.cm, database="mcmaster")


def _make_optical_path(z_list, gmcm_list):
    materials = []
    for z, gmcm in zip(z_list, gmcm_list):
        symbol = get_element_symbol(int(z))
        density = get_material_density(symbol)
        thickness = (gmcm * u.g / u.cm**2) / density
        materials.append(Material(symbol, thickness, density=density, database="mcmaster"))
    optical_path = materials[0]
    for m in materials[1:]:
        optical_path = optical_path + m
    return optical_path


def _edges(elo, ehi, n):
    return np.geomspace(elo, ehi, n + 1) * u.keV


def _load_case(name):
    with open(_SSW_TEST_DIR / f"{name}.json") as f:
        params = json.load(f)
    arrays = np.load(_SSW_TEST_DIR / f"{name}.npz")
    return params, arrays


@pytest.mark.parametrize("case_name", _SSW_CASES)
def test_response_matrix_matches_idl(case_name, monkeypatch):
    """response_matrix() output matches real resp_calc.pro output (generated
    via hissw + local sswidl), for a representative set of detectors/windows/
    angles. See the ``.json`` files under roentgen/tests/data/resp_calc_sswidl/
    for parameters.

    roentgen.response.compton uses precise astropy.constants values for the
    electron rest energy and classical electron radius, but klein.pro et al.
    hardcode rounded 3 signricant figures (511.0, 2.82e-13) so monkeypatched
    back here so this stays a true comparison against SSW."""
    monkeypatch.setattr(compton, "_ELECTRON_REST_ENERGY", 511.0)
    monkeypatch.setattr(compton, "_CLASSICAL_ELECTRON_RADIUS", 2.82e-13)

    params, golden = _load_case(case_name)

    detector = _make_detector(params["detector"], params["d"])
    optical_path = _make_optical_path(params["z"], params["gmcm"])
    response = Response(optical_path, detector)

    kwargs = dict(
        theta=params["theta"] * u.deg,
        area=params["area"] * u.cm**2,
        ssw_compatible=True,
    )
    if not params["nosigma"]:
        p0, p1 = params["func_par"]
        kwargs["fwhm"] = lambda e, p0=p0, p1=p1: (p0 + p1 * np.sqrt(e.value)) * u.keV

    rm = response.response_matrix(_edges(params["elo"], params["ehi"], params["nflux"]), **kwargs)

    np.testing.assert_allclose(
        rm.eloss_matrix.to_value(_COUNT_AREA),
        golden["eloss_matrix"],
        atol=1e-5,
        rtol=1e-3,
    )
    if not params["nosigma"]:
        np.testing.assert_allclose(
            rm.pulse_height_matrix.to_value(_COUNT_AREA),
            golden["pulse_height_matrix"],
            atol=1e-5,
            rtol=1e-3,
        )
        np.testing.assert_allclose(
            rm.smatrix.to_value(_COUNT_AREA / u.keV),
            golden["smatrix"],
            atol=1e-5,
            rtol=1e-3,
        )


def test_response_matrix_requires_mcmaster_detector():
    detector = Material("Si", 500 * u.micron)  # default database="nist"
    optical_path = Material("air", 1e-30 * u.um)
    response = Response(optical_path, detector)
    with pytest.raises(NotImplementedError):
        response.response_matrix(_edges(5, 50, 10))


def test_response_matrix_xcom_above_mcmaster_range():
    detector = Material("Si", 1 * u.mm, database="xcom")
    response = Response(Stack([]), detector)

    matrix = response.response_matrix([1000, 1200, 1400] * u.keV)

    assert np.all(np.isfinite(matrix.eloss_matrix))
    assert np.all(matrix.efficiency > 0)


def test_response_matrix_generic_fluorescence_material():
    # not in the fixed fluorescence list, so uses the generic model
    detector = Material("Au", 100 * u.micron, database="mcmaster")
    optical_path = Material("N", 1e-30 * u.um, database="mcmaster")
    response = Response(optical_path, detector)
    rm = response.response_matrix(_edges(5, 150, 10))
    assert np.all(np.isfinite(rm.eloss_matrix))
    assert np.all(rm.eloss_matrix >= 0)


@pytest.mark.parametrize("detector_name", ["Si", "Ge", "NaI", "CsI", "CdTe"])
def test_response_matrix_sanity(detector_name):
    """Basic shape/bounds sanity checks for all suported detector
    materials including CdTe, whose fluorescence normalisation
    deliberately diverges from resp_calc.pro see
    roentgen/response/fluorescence.py."""
    detector = _make_detector(detector_name, 0.1)
    optical_path = Material("N", 1e-30 * u.um, database="mcmaster")
    response = Response(optical_path, detector)

    nflux = 8
    rm = response.response_matrix(_edges(10, 80, nflux))

    assert rm.eloss_matrix.shape == (nflux, nflux)
    assert np.all(np.isfinite(rm.eloss_matrix))
    assert np.all(rm.eloss_matrix.value >= 0)
    assert np.all(rm.efficiency >= 0) and np.all(rm.efficiency <= 1)


def test_response_matrix_with_broadening_normalises_reasonably():
    detector = Material("Si", 0.05 * u.cm, database="mcmaster")
    optical_path = Material("N", 1e-30 * u.um, database="mcmaster")
    response = Response(optical_path, detector)

    fwhm = lambda e: (0.15 + 0.0 * e.value) * u.keV  # noqa: E731

    rm = response.response_matrix(_edges(5, 60, 12), fwhm=fwhm)

    assert rm.pulse_height_matrix.shape == (12, 12)
    assert rm.smatrix.shape == (12, 12)
    assert np.all(np.isfinite(rm.pulse_height_matrix))
    assert np.all(np.isfinite(rm.smatrix))
    assert rm.smatrix.unit == _COUNT_AREA / u.keV
    # broadening should conserve (approximately) the total counts per input bin
    np.testing.assert_allclose(
        rm.pulse_height_matrix.sum(axis=0).value,
        rm.eloss_matrix.sum(axis=0).value,
        atol=1e-3,
        rtol=1e-2,
    )


def test_response_matrix_edges_out_differs_from_edges_in():
    detector = Material("Ge", 0.5 * u.cm, database="mcmaster")
    optical_path = Material("N", 1e-30 * u.um, database="mcmaster")
    response = Response(optical_path, detector)

    edges_in = _edges(10, 100, 20)
    edges_out = edges_in[::2]
    rm = response.response_matrix(edges_in, edges_out)

    assert rm.eloss_matrix.shape == (10, 20)
    # the photopeak of an input bin lands in the output bin holding its centre energy
    centre_in = np.sqrt(edges_in[10].value * edges_in[11].value)
    peak_bin = np.argmax(rm.eloss_matrix[:, 10].value)
    assert edges_out[peak_bin].value <= centre_in <= edges_out[peak_bin + 1].value


def test_response_matrix_gives_counts_from_flux_density():
    """A photon fluence (flux density x bin width x exposure) through the DRM is counts."""
    detector = Material("Si", 0.05 * u.cm, database="mcmaster")
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    edges = _edges(10, 60, 12)
    rm = response.response_matrix(
        edges, fwhm=lambda e: (0.15 + 0.0 * e.value) * u.keV, area=3 * u.cm**2
    )

    centre = np.sqrt(edges[:-1] * edges[1:])
    flux = 5.0 * (centre / (10 * u.keV)) ** -2 * u.photon / (u.keV * u.s * u.cm**2)
    counts = rm.pulse_height_matrix @ (flux * np.diff(edges) * 100 * u.s)

    assert counts.unit.is_equivalent(u.ct)
    # a detector cannot count more photons than arrive on its area
    arriving = (flux * np.diff(edges) * 100 * u.s * 3 * u.cm**2).sum()
    assert counts.sum().to_value(u.ct) <= arriving.to_value(u.photon)


def test_response_matrix_window_attenuates_whole_response():
    """Every part of the response (photopeak, escape peaks and Compton continuum) scales with
    the window transmission, but resp_calc.pro leaves the Compton continuum unattenuated."""
    detector = Material("Ge", 0.5 * u.cm, database="mcmaster")
    window = Material("Al", 0.2 * u.cm, database="mcmaster")
    bare = Material("N", 1e-30 * u.um, database="mcmaster")
    edges = _edges(20, 100, 20)
    centers = 0.5 * (edges[:-1] + edges[1:])
    transmission = window.transmission(centers)

    def eloss(path, ssw):
        return (
            Response(path, detector).response_matrix(edges, ssw_compatible=ssw).eloss_matrix.value
        )

    np.testing.assert_allclose(
        eloss(window, False), eloss(bare, False) * transmission, rtol=1e-6, atol=1e-12
    )
    assert not np.allclose(eloss(window, True), eloss(bare, True) * transmission, rtol=1e-3)


def test_response_matrix_photons_above_output_range():
    """The full-energy peak of a photon above the last output edge is outside the output range,
    but its Compton continuum and escape peaks are not. resp_calc.pro spills the peak into the
    next column instead."""
    detector = _make_detector("CsI", 0.5)
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    edges_in = _edges(10, 150, 30)
    edges_out = edges_in[:26]
    above = edges_in[:-1] > edges_out[-1]

    corrected = response.response_matrix(edges_in, edges_out).eloss_matrix.value
    ssw = response.response_matrix(edges_in, edges_out, ssw_compatible=True).eloss_matrix.value

    # eloss_matrix includes the 1 cm2 area, so a column sums to a probability
    assert np.all(corrected.sum(axis=0) <= 1.0)
    assert np.all(corrected[:, above].sum(axis=0) > 0)
    assert ssw.sum(axis=0).max() > 1.0


def test_response_matrix_photons_below_output_range():
    """Nothing a photon below the first output edge does can be recorded above it, resp_calc.pro
    puts its peaks in the first output bin."""
    detector = _make_detector("Ge", 0.5)
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    edges_in = _edges(5, 100, 30)
    edges_out = edges_in[14:]
    below = edges_in[1:] < edges_out[0]

    corrected = response.response_matrix(edges_in, edges_out).eloss_matrix.value
    ssw = response.response_matrix(edges_in, edges_out, ssw_compatible=True).eloss_matrix.value

    assert below.any()
    assert np.all(corrected[:, below] == 0)
    assert np.all(ssw[:, below].sum(axis=0) > 0)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.geomspace(100, 10, 11), "strictly increasing"),
        ([10, 20, 20, 40, 80], "strictly increasing"),
        (10, "one-dimensional"),
        ([[10, 20], [20, 30]], "one-dimensional"),
        ([], "at least two edges"),
        ([10], "at least two edges"),
        ([10, np.nan, 30], "finite"),
        ([10, 20, np.inf], "finite"),
    ],
)
def test_response_matrix_rejects_invalid_edges(bad, message):
    detector = Material("Si", 500 * u.micron, database="mcmaster")
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    bad_edges = u.Quantity(bad, u.keV)
    with pytest.raises(ValueError, match=f"edges_in.*{message}"):
        response.response_matrix(bad_edges)
    with pytest.raises(ValueError, match=f"edges_out.*{message}"):
        response.response_matrix(_edges(10, 80, 8), bad_edges)


@pytest.mark.parametrize("ssw_compatible", [False, True])
@pytest.mark.parametrize(
    "edges_out",
    [
        [10, 25, 80],  # Fewer bins alone does not ensure alignment.
        [10, 25, 40, 80],
        [10, 20, 30, 40, 80],
        [5, 10, 20],
        [40, 80, 100],
        [10, 20, 20 + 1e-12, 80],  # Two edges cannot match the same input edge.
    ],
)
def test_response_matrix_rejects_unaligned_output_edges(edges_out, ssw_compatible, monkeypatch):
    response = Response(
        Material("Be", 1 * u.cm, database="mcmaster"),
        Material("Si", 500 * u.micron, database="mcmaster"),
    )

    def unexpected_calculation(*args, **kwargs):
        pytest.fail("Output edges must be validated before calculating the response")

    monkeypatch.setattr(
        response.detector, "photoelectric_linear_attenuation_coefficient", unexpected_calculation
    )
    with pytest.raises(ValueError, match="edges_out must be a subset of edges_in"):
        response.response_matrix(
            [10, 20, 40, 80] * u.keV,
            edges_out * u.keV,
            ssw_compatible=ssw_compatible,
        )


@pytest.mark.parametrize("ssw_compatible", [False, True])
@pytest.mark.parametrize("selection", [slice(None), slice(None, None, 2), slice(2, 7)])
def test_response_matrix_accepts_aligned_output_edges_in_other_units(selection, ssw_compatible):
    response = Response(
        Material("Be", 1 * u.cm, database="mcmaster"),
        Material("Si", 500 * u.micron, database="mcmaster"),
    )
    edges_in = _edges(5, 100, 8)
    edges_out = edges_in[selection].to(u.eV)

    rm = response.response_matrix(edges_in, edges_out, ssw_compatible=ssw_compatible)

    assert rm.eloss_matrix.shape == (edges_out.size - 1, edges_in.size - 1)
    np.testing.assert_allclose(rm.eout.to_value(u.keV), edges_in[selection].value)


@pytest.mark.parametrize("ssw_compatible", [False, True])
def test_scalar_fwhm_matches_constant_array(ssw_compatible):
    response = Response(
        Material("Be", 1 * u.mm, database="mcmaster"),
        Material("Si", 500 * u.micron, database="mcmaster"),
    )
    edges = [10, 11, 12, 13] * u.keV
    scalar = response.response_matrix(
        edges, fwhm=lambda energy: 500 * u.eV, ssw_compatible=ssw_compatible
    )
    vector = response.response_matrix(
        edges, fwhm=lambda energy: np.full(energy.shape, 0.5) * u.keV, ssw_compatible=ssw_compatible
    )
    np.testing.assert_allclose(scalar.pulse_height_matrix, vector.pulse_height_matrix)


@pytest.mark.parametrize("theta", [90.1, 120, 180, -120, np.nan, np.inf, [0, 30]])
def test_response_matrix_rejects_invalid_theta(theta):
    response = Response(Stack([]), _make_detector("Ge", 0.5))
    with pytest.raises(ValueError, match="theta must be a scalar angle"):
        response.response_matrix([10, 20, 40] * u.keV, theta=theta * u.deg)


def test_response_matrix_theta_limits():
    response = Response(Stack([]), _make_detector("Ge", 0.5))
    edges = [10, 20, 40] * u.keV
    grazing = response.response_matrix(edges, theta=90 * u.deg)
    np.testing.assert_allclose(grazing.eloss_matrix.value, 0, atol=1e-12)
    plus, minus = (response.response_matrix(edges, theta=t * u.deg) for t in (60, -60))
    np.testing.assert_allclose(plus.eloss_matrix, minus.eloss_matrix)


@pytest.mark.parametrize("ssw_compatible", [False, True])
@pytest.mark.parametrize("fwhm", [np.nan, np.inf, -1.0, 0.0])
def test_response_matrix_rejects_invalid_fwhm(fwhm, ssw_compatible):
    response = Response(Stack([]), _make_detector("Ge", 0.5))
    with pytest.raises(ValueError, match="fwhm must be finite and positive"):
        response.response_matrix(
            [10, 20, 40] * u.keV, fwhm=lambda energy: fwhm * u.keV, ssw_compatible=ssw_compatible
        )


@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")
def test_fwhm_invalid_only_at_escape_energy():
    # The model is valid across the output grid, but not at the 11.15 - 9.87 = 1.28 keV
    # deposit left by a Ge K-alpha escape.
    response = Response(Stack([]), _make_detector("Ge", 0.5))
    with pytest.raises(ValueError, match=r"1\.28 keV"):
        response.response_matrix(
            [5, 11.1, 11.2, 20] * u.keV,
            fwhm=lambda energy: np.sqrt(-0.1 + 0.05 * energy.value) * u.keV,
        )


def test_single_output_channel():
    response = Response(
        Material("Be", 1 * u.mm, database="mcmaster"),
        Material("Si", 500 * u.micron, database="mcmaster"),
    )
    rm = response.response_matrix([10, 15, 20] * u.keV, [10, 20] * u.keV)
    assert rm.eloss_matrix.shape == (1, 2)
    assert np.all(rm.eloss_matrix.value > 0)


def test_compton_input_bin_centers():
    edges = [1, 5, 50] * u.keV
    probability = np.array([0.0, 1.0])
    default = compton.compton_scatter_matrix(edges, edges, probability)
    legacy = compton.compton_scatter_matrix(edges, edges, probability, ssw_compatible=True)

    # Both 5–50 and 25–30 keV have the same arithmetic center (27.5 keV).
    narrow = compton.compton_scatter_matrix(edges, [25, 30] * u.keV, np.array([1.0]))
    np.testing.assert_allclose(default[:, 1], narrow[:, 0])
    assert default[0, 1] > 0
    # At the geometric center (15.81 keV), even backscatter deposits less than 1 keV.
    np.testing.assert_array_equal(legacy[:, 1], 0.0)


def test_ge_escape_at_small_attenuation_ratio(monkeypatch):
    detector = Material("Ge", 1 * u.cm, database="xcom")
    # Isolate the original Ge line from the generic model's expanded line list.
    # Keep the real XCOM attenuation coefficients at both energies.
    monkeypatch.setattr(
        detector._database,
        "k_shell",
        lambda symbol: (11.1 * u.keV, 0.471, [9.87] * u.keV, np.array([1.0])),
    )
    energy = 10 * u.GeV
    pe = detector.photoelectric_mass_attenuation_coefficient
    ratio = (pe(energy) / pe(9.87 * u.keV)).value

    default, _ = fluorescence_escape(energy, detector)
    legacy, _ = fluorescence_escape(energy, detector, ssw_compatible=True)

    # At this energy the leading term is accurate to better than one part per billion.
    fraction = 1 - 1 / detector._database.k_jump_ratio("Ge")
    np.testing.assert_allclose(default[0, 0], fraction * 0.471 * ratio / 4, rtol=1e-9, atol=0)
    expected_ssw = 0.471 / 2 * (1 - (1 / ratio) * np.log(1 + ratio))
    assert legacy[0, 0] == expected_ssw


def test_escape_factor_near_zero():
    ratios = np.array([0.0, 1e-18, 1e-5, 1e-4, 1.0])
    expected = [0.0, 5e-19, 4.999966666916665e-6, 4.999666691664667e-5, 1 - np.log(2)]
    np.testing.assert_allclose(_escape_factor(ratios), expected, rtol=1e-11, atol=0)


def test_coarse_photopeak_and_ssw_interpolation():
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), _make_detector("Ge", 0.5))
    edges = [10, 20, 40, 80] * u.keV
    output = [10, 40, 80] * u.keV
    default = response.response_matrix(edges, output)
    legacy = response.response_matrix(edges, output, ssw_compatible=True, fwhm=lambda e: 2 * u.keV)

    # At 30 keV the photopeak and both Ge escape lines lie below 40 keV.
    assert default.eloss_matrix.value[1, 1] == 0
    np.testing.assert_allclose(legacy.eloss_matrix.value[1, 1], legacy.efficiency[1] / 7)
    np.testing.assert_allclose(
        legacy.pulse_height_matrix.value, legacy.pulse_shape @ legacy.eloss_matrix.value
    )


def test_gaussian_tails_enter_cropped_channels():
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), _make_detector("Ge", 0.5))
    edges = [10, 11, 12, 13, 14] * u.keV
    full = response.response_matrix(edges, fwhm=lambda e: 2 * u.keV)
    crop = response.response_matrix(edges, edges[1:-1], fwhm=lambda e: 2 * u.keV)

    # Recoil and escape energies are below the selected channels.
    assert np.all(crop.eloss_matrix.value[:, [0, -1]] == 0)
    assert np.all(crop.pulse_height_matrix.value[:, [0, -1]] > 0)
    np.testing.assert_allclose(crop.pulse_height_matrix, full.pulse_height_matrix[1:-1])


def test_ge_escape_peaks_at_deposited_energies():
    from scipy.integrate import quad
    from scipy.stats import norm

    detector = _make_detector("Ge", 0.5)
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    edges = [10, 20, 40, 80] * u.keV
    rm = response.response_matrix(edges, fwhm=lambda e: 0.1 * e)

    # The 30 keV column has no Compton recoils above 10 keV. The two Ge
    # escape peaks fall on opposite sides of the 20 keV channel boundary.
    escape, lines = fluorescence_escape(30 * u.keV, detector)
    deposits = np.r_[30, 30 - lines.to_value(u.keV)]
    weights = np.r_[1 - escape.sum(), escape[0]]
    total = rm.efficiency[1] / weights[0]
    expected = [weights[2], weights[0] + weights[1], 0]
    np.testing.assert_allclose(rm.eloss_matrix.value[:, 1], total * np.array(expected))
    sigma = 0.1 * deposits / 2.36

    def density(energy):
        return weights @ norm.pdf(energy, loc=deposits, scale=sigma)

    integrated = [
        quad(density, lo, hi, epsabs=0)[0] for lo, hi in zip(edges.value[:-1], edges.value[1:])
    ]
    np.testing.assert_allclose(rm.pulse_height_matrix.value[:, 1], total * np.array(integrated))


@pytest.mark.parametrize(
    ("mixture", "emitter", "line", "line_yield", "legacy"),
    [
        ({"I": 1, "Na": 99}, "I", 0, 0.882, 0.12349652054555363),
        ({"I": 90, "Cs": 10}, "Cs", 0, 0.90, 0.07000492492857767),
        ({"I": 90, "Cs": 10}, "I", 1, 0.882, 0.057061021027091624),
        ({"Te": 1, "Cd": 99}, "Cd", 0, 0.84 * 53.2 / 185.8, 0.009208191360614867),
        ({"Te": 1, "Cd": 99}, "Te", 4, 0.875 * 53.7 / 187.7, 0.007086579822682725),
        ({"O": 30, "C": 20, "Xe": 50}, "Xe", 0, 0.90, 0.13014078668874082),
    ],
)
def test_fluorescence_mixture_weights(mixture, emitter, line, line_yield, legacy):
    detector = Material(mixture, 1 * u.cm, density=1 * u.g / u.cm**3, database="mcmaster")
    energy = 60 * u.keV
    default, lines = fluorescence_escape(energy, detector)
    ssw, _ = fluorescence_escape(energy, detector, ssw_compatible=True)

    # Use Material's independent mixture calculation at both energies.
    pe = detector.photoelectric_mass_attenuation_coefficient
    incident = pe(energy)
    share = (
        mixture[emitter]
        / sum(mixture.values())
        * detector._database.photoelectric(emitter, energy)
        / incident
    )
    ratio = (incident / pe(lines[line])).value
    line_yield *= 1 - 1 / detector._database.k_jump_ratio(emitter)
    expected = line_yield * share.value / 2 * (1 - np.log1p(ratio) / ratio)
    np.testing.assert_allclose(default[0, line], expected, rtol=1e-12)
    # Reference probabilities from the original fixed-weight implementation at 60 keV.
    np.testing.assert_allclose(ssw[0, line], legacy, rtol=1e-12)


def test_xcom_first_interaction_balance():
    from roentgen.absorption import xcom

    detector = Material("Ge", 2 * u.cm, database="xcom")
    response = Response(Stack([]), detector)
    for energy in (100, 3000):
        edges = np.append(np.linspace(1e-8, energy - 1, 41), energy + 1) * u.keV
        matrix = response.response_matrix(edges)
        total = xcom.total_mass_attenuation("Ge", energy * u.keV)
        coherent = xcom.coherent_mass_attenuation("Ge", energy * u.keV)
        expected = detector.absorption(energy * u.keV) * (1 - coherent / total)
        np.testing.assert_allclose(
            matrix.eloss_matrix[:, -1].sum().to_value(_COUNT_AREA), expected, rtol=2e-6
        )


def test_xcom_pair_escape_peaks(monkeypatch):
    # Isolate discrete peaks from the underlying Compton continuum.
    import roentgen.response.response_matrix as module

    monkeypatch.setattr(module, "compton_scatter_matrix", lambda *args, **kwargs: 0)
    detector = Material("Ge", 5 * u.cm, database="xcom")
    response = Response(Stack([]), detector)
    edges = [0, 1977, 1979, 2488, 2490, 2900, 2980, 2999, 3001] * u.keV
    matrix = response.response_matrix(edges)
    counts = matrix.eloss_matrix[:, -1].to_value(_COUNT_AREA)
    np.testing.assert_allclose(counts[-1], matrix.efficiency[-1])
    for peak in (1, 3):
        assert counts[peak] > 0
        assert counts[peak - 1] == counts[peak + 1] == 0
    legacy = response.response_matrix(edges, ssw_compatible=True)
    assert np.all(legacy.eloss_matrix[[1, 3], -1].value == 0)


@pytest.mark.filterwarnings("error::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize(
    "element, thickness_cm",
    [("Si", 0.01), ("Ge", 1.0), ("Pb", 10.0), ("Pb", 100.0)],
)
def test_pair_escape_matches_angular_integral(element, thickness_cm):
    from scipy.integrate import quad
    from scipy.special import exprel

    from roentgen.response.response_matrix import _pair_escape

    detector = Material(element, thickness_cm * u.cm, database="xcom")
    tau = (
        detector.photoelectric_linear_attenuation_coefficient(511 * u.keV) * detector.thickness
    ).to_value(u.one)
    # Include near-transparent slabs, equal incident and escape depths, and
    # highly oblique incidence where interactions cluster at the entrance.
    depths = np.array([1e-6, tau, 0.1, 5.0, 80.0, 1000.0])
    single, double = _pair_escape(detector, depths)

    # At fixed direction cosine, integrate the exponential interaction density
    # analytically over depth. Only the isotropic direction average remains.
    def single_at_angle(mu, depth):
        a = tau / mu
        front = exprel(-depth - a)
        back = np.exp(-min(depth, a)) * exprel(-abs(depth - a))
        return (front + back) / exprel(-depth) - 2 * np.exp(-a)

    expected = [
        quad(single_at_angle, 0, 1, args=(depth,), epsabs=1e-13, epsrel=1e-12)[0]
        for depth in depths
    ]
    both = quad(lambda mu: np.exp(-tau / mu), 0, 1, epsabs=1e-13, epsrel=1e-12)[0]
    np.testing.assert_allclose(single, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(double, both, rtol=1e-10, atol=1e-12)
    assert np.all(single >= 0) and double >= 0
    assert np.all(single + double <= 1)


def test_xcom_interaction_balance_between_table_points():
    detector = Material("Pb", 1 * u.cm, database="xcom")
    energy = 1174.5 * u.keV
    edges = [0, 1174, 1175] * u.keV
    response = Response(Stack([]), detector).response_matrix(edges)
    depositing = (
        detector.photoelectric_linear_attenuation_coefficient(energy)
        + detector.compton_linear_attenuation_coefficient(energy)
        + detector.pair_linear_attenuation_coefficient(energy)
    )
    total = depositing + detector.rayleigh_linear_attenuation_coefficient(energy)
    # This energy distinguishes the component sum from the interpolated total.
    assert abs((total / detector.linear_attenuation_coefficient(energy)).value - 1) > 1e-3
    expected = -np.expm1(-(total * detector.thickness).to_value(u.one)) * depositing / total
    np.testing.assert_allclose(
        response.eloss_matrix[:, -1].sum().to_value(_COUNT_AREA), expected.value, rtol=1e-10
    )


# Regression values for 3 MeV photons through a 2 cm Al window. Derived from
# mass-weighted XCOM coefficients and the angular integral above. The two
# escape channels include the Compton continuum. Counts include projected area.
@pytest.mark.parametrize(
    "material, density, angle, total, efficiency, double_bin, single_bin",
    [
        ("Ge", 5.32, 0, 3.51083063, 0.004281132, 0.33353079, 0.09948968),
        ("Ge", 5.32, 60, 2.01773434, 0.004816235, 0.19168585, 0.05754467),
        ("CdTe", 5.85, 0, 3.77883171, 0.027434876, 0.25666947, 0.33062379),
        ("CdTe", 5.85, 60, 2.09730797, 0.029541910, 0.14245538, 0.18669166),
    ],
)
def test_pair_response_with_window(
    material, density, angle, total, efficiency, double_bin, single_bin
):
    composition = _COMPOUND_DETECTORS["CdTe"][0] if material == "CdTe" else material
    detector = Material(composition, 5 * u.cm, density=density * u.g / u.cm**3, database="xcom")
    window = Material("Al", 2 * u.cm, database="xcom")
    edges = [0, 1977, 1979, 2488, 2490, 2900, 2980, 2999, 3001] * u.keV
    rm = Response(window, detector).response_matrix(edges, theta=angle * u.deg, area=7 * u.cm**2)
    counts = rm.eloss_matrix[:, -1].to_value(_COUNT_AREA)
    np.testing.assert_allclose(counts.sum(), total, rtol=1e-6)
    np.testing.assert_allclose(rm.efficiency[-1], efficiency, rtol=1e-6)
    np.testing.assert_allclose(counts[[1, 3]], [double_bin, single_bin], rtol=1e-6)


@pytest.mark.parametrize("peak", [1978, 2489])
def test_pair_escape_gaussian_tail(monkeypatch, peak):
    import roentgen.response.response_matrix as module

    # Isolate one escape peak. A crop starting one sigma above it retains
    # 15.8655% of its Gaussian area even though the peak itself is outside.
    def no_continuum(channels, photons, *args, **kwargs):
        return np.zeros((len(channels) - 1, len(photons) - 1))

    monkeypatch.setattr(module, "compton_scatter_matrix", no_continuum)
    response = Response(Stack([]), Material("Ge", 5 * u.cm, database="xcom"))
    edges = [0, peak - 2, peak + 1, peak + 10, 2999, 3001] * u.keV
    full = response.response_matrix(edges)
    cropped = response.response_matrix(edges, edges[2:4], fwhm=lambda e: 2.36 * u.keV)
    peak_area = full.eloss_matrix[1, -1]
    assert peak_area.value > 0
    assert cropped.eloss_matrix[0, -1].value == 0
    np.testing.assert_allclose(cropped.pulse_height_matrix[0, -1], 0.158655254 * peak_area)
