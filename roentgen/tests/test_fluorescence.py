import numpy as np
import pytest
from numpy.testing import assert_allclose

import astropy.units as u

from roentgen.absorption import mcmaster, xcom
from roentgen.absorption.cross_section_database import get_database
from roentgen.absorption.material import Material, Response, Stack
from roentgen.response import fluorescence
from roentgen.lines.lines import k_fluorescence_yield
from roentgen.response.fluorescence import fluorescence_escape

_ENERGY = np.array([20.0, 40.0, 60.0, 100.0])


@pytest.mark.parametrize(
    "z, expected",
    # the K yields hard coded in fluorescence.pro
    [(48, 0.84), (52, 0.875), (53, 0.882), (55, 0.90), (32, 0.54)],
)
def test_k_fluorescence_yield_matches_fluorescence_pro(z, expected):
    assert_allclose(k_fluorescence_yield(z), expected, rtol=1e-2)


@pytest.mark.parametrize(
    "material, density",
    [
        ("Ge", None),
        ({"Na": 22.99, "I": 126.9}, 3.67),
        ({"Cs": 132.9, "I": 126.9}, 4.51),
        ({"Cd": 112.4, "Te": 127.6}, 5.85),
    ],
)
@pytest.mark.parametrize("database", ["mcmaster", "xcom"])
def test_generic_matches_ported_constants(material, density, database):
    # Compare the generic model with the reference McMaster detector lines.
    kwargs = {} if density is None else {"density": density * u.g / u.cm**3}
    detector = Material(material, 1 * u.cm, database=database, **kwargs)
    reference = Material(material, 1 * u.cm, database="mcmaster", **kwargs)
    ported, _ = fluorescence_escape(_ENERGY * u.keV, reference, ssw_compatible=True)
    if database == "mcmaster" and "Na" in material:
        # The generic model needs iodine attenuation at the 1.041 keV Na line,
        # below the first iodine fit (1.072 keV). Public NaI uses the SSW lines.
        with pytest.raises(ValueError, match="No McMaster photoelectric fit for z=53"):
            fluorescence._generic(_ENERGY, detector, 0.0, ssw_compatible=False)
        return
    generic, _ = fluorescence._generic(_ENERGY, detector, 0.0, ssw_compatible=True)
    assert_allclose(generic.sum(axis=1), ported.sum(axis=1), rtol=0.1, atol=1e-4)


@pytest.mark.parametrize(
    "database, element, edge, legacy_edge",
    [
        # The include atteunation tables store single-precision edge energes.
        ("xcom", "Mg", np.float32(1.3050000667572021), 1.303),
        ("mcmaster", "Mg", np.float32(1.305), 1.303),
        ("xcom", "Ar", np.float32(3.2029), 3.2059),
        ("mcmaster", "Ar", np.float32(3.202), 3.2059),
        # Ge uses the detector-specific McMaster model.
        ("mcmaster", "Ge", np.float32(11.104), 11.1),
    ],
)
def test_fluorescence_uses_attenuation_threshold(database, element, edge, legacy_edge):
    detector = Material(element, 1 * u.mm, density=1 * u.g / u.cm**3, database=database)
    edge = float(edge)
    energies = np.array([edge - 1e-6, edge, edge + 1e-6, (edge + legacy_edge) / 2]) * u.keV
    pe = detector.photoelectric_mass_attenuation_coefficient(energies)
    assert pe[1] > 2 * pe[0]
    for legacy, threshold in [(False, edge), (True, legacy_edge)]:
        probability, _ = fluorescence_escape(energies, detector, ssw_compatible=legacy)
        np.testing.assert_array_equal(probability.sum(axis=1) > 0, energies.value >= threshold)


@pytest.mark.parametrize("database", ["mcmaster", "xcom", "xraylib", "xraydb"])
def test_generic_mixture_k_shell_fractions(database):
    if database in ("xraylib", "xraydb"):
        pytest.importorskip(database)
    detector = Material({"Fe": 2, "Cu": 3}, 1 * u.mm, density=8 * u.g / u.cm**3, database=database)
    db = detector._database
    energy = 30 * u.keV
    probability, lines = fluorescence_escape(energy, detector)
    pe = detector.photoelectric_mass_attenuation_coefficient
    total = pe(energy)
    # Summing the retained branches removes the dependence on line ordering.
    expected = 0.0
    for symbol, weight in [("Fe", 0.4), ("Cu", 0.6)]:
        _, yield_k, energies, rates = db.k_shell(symbol)
        share = weight * (db.photoelectric(symbol, energy) / total).value
        fraction = 1 - 1 / db.k_jump_ratio(symbol)
        ratio = (total / pe(energies)).value
        expected += (
            share * fraction * yield_k / 2 * np.average(1 - np.log1p(ratio) / ratio, weights=rates)
        )
    assert lines.size > 0
    assert_allclose(probability.sum(), expected, rtol=1e-11)


def test_generic_zero_below_k_edge():
    detector = Material("Au", 1 * u.mm, database="mcmaster")  # K edge 80.7 keV
    probability, line_energy = fluorescence_escape(np.array([50.0, 100.0]) * u.keV, detector)
    assert np.all(probability[0] == 0)
    assert np.all(probability[1] > 0)
    assert np.all(line_energy < 80.7 * u.keV)


@pytest.mark.parametrize("database", ["xraylib", "xraydb"])
def test_generic_other_database(database):
    pytest.importorskip(database)
    detector = Material("Au", 1 * u.mm, database=database)
    probability, _ = fluorescence_escape(np.array([100.0]) * u.keV, detector)
    assert 0 < probability.sum() < 1


def test_ported_constants_only_for_mcmaster():
    energy = np.array([30.0]) * u.keV
    _, mcmaster_lines = fluorescence_escape(energy, Material("Ge", 1 * u.cm, database="mcmaster"))
    _, xcom_lines = fluorescence_escape(energy, Material("Ge", 1 * u.cm, database="xcom"))
    assert len(mcmaster_lines) == 2  # fluorescence.pro's Ka/Kb
    assert len(xcom_lines) > 2  # generic model


@pytest.mark.parametrize(
    ("database", "reference"),
    [
        ("mcmaster", "xraylib"),
        ("xcom", "xraylib"),
        ("xraydb", "xraylib"),
        ("xraydb", "mcmaster"),
    ],
)
@pytest.mark.parametrize("element", ["Cd", "I", "Au"])
def test_k_shell_data_agrees_between_databases(database, reference, element):
    for name in (database, reference):
        if name in ("xraylib", "xraydb"):
            pytest.importorskip(name)
    k_edge, k_yield, energies, intensity = get_database(database).k_shell(element)
    ref_edge, ref_yield, _, _ = get_database(reference).k_shell(element)
    assert_allclose(k_edge.to_value(u.keV), ref_edge.to_value(u.keV), rtol=1e-3)
    assert_allclose(k_yield, ref_yield, rtol=0.05)
    assert energies.size == intensity.size > 0


@pytest.mark.parametrize("database", ["xraylib", "xraydb"])
def test_detector_database_supplies_k_shell_data(database, monkeypatch):
    pytest.importorskip(database)
    detector = Material("Au", 1 * u.mm, database=database)
    calls = []
    original = detector._database.k_shell
    monkeypatch.setattr(
        detector._database, "k_shell", lambda element: calls.append(element) or original(element)
    )
    probability, _ = fluorescence_escape(np.array([100.0]) * u.keV, detector)
    assert calls == ["Au"]
    assert 0 < probability.sum() < 1


@pytest.mark.parametrize("element", ["I", "Au", "Pb", "U"])
def test_xraylib_k_shell_branching_rates_sum_to_one(element):
    pytest.importorskip("xraylib")
    _, _, _, rates = get_database("xraylib").k_shell(element)
    # Check raw rates before fluorescence normalises them: omitted or duplicated
    # transitions must not be hidden by that normalisation. Allow table rounding.
    assert_allclose(rates.sum(), 1.0, rtol=0, atol=5e-5)


@pytest.mark.parametrize("expected_energy", [115.278, 115.558])
def test_xraylib_uranium_outer_shell_escape_lines(expected_energy):
    pytest.importorskip("xraylib")
    detector = Material("U", 1 * u.mm, database="xraylib")
    probability, energies = fluorescence_escape(np.array([150.0]) * u.keV, detector)
    # Uranium's KO and KP groups must each contribute one escape line.
    matching = np.isclose(energies.to_value(u.keV), expected_energy, rtol=0, atol=1e-3)
    assert np.count_nonzero(matching) == 1
    assert probability[0, matching][0] > 0


@pytest.mark.parametrize(
    "z, fitted",
    # "fitted values" column of Table III.IV, Bambynek et al., Rev. Mod. Phys. 44, 716 (1972)
    [
        (14, 0.047),
        (26, 0.347),
        (32, 0.540),
        (48, 0.840),
        (53, 0.882),
        (79, 0.964),
        (82, 0.968),
        (92, 0.976),
    ],
)
def test_k_fluorescence_yield_reproduces_bambynek_table(z, fitted):
    assert_allclose(k_fluorescence_yield(z), fitted, atol=6e-4)


@pytest.mark.parametrize("database", ["mcmaster", "xcom"])
def test_carbon_below_line_cutoff(database):
    detector = Material("C", 1 * u.mm, database=database)
    probability, lines = fluorescence_escape([5, 10] * u.keV, detector)
    assert probability.shape == (2, 0)
    assert lines.shape == (0,) and lines.unit == u.keV

    # Photoabsorption still produces a full-energy peak without modeled escape.
    rm = Response(Stack([]), detector).response_matrix([5, 10, 15] * u.keV)
    assert np.all(rm.efficiency > 0)
    assert_allclose(rm.eloss_matrix.value, np.diag(rm.efficiency))


@pytest.mark.parametrize("database", ["xraylib", "xraydb"])
def test_optional_backend_sub_kev_lines(database):
    pytest.importorskip(database)
    detector = Material("C", 1 * u.mm, database=database)
    probability, lines = fluorescence_escape(5 * u.keV, detector)
    assert lines.size > 0
    assert np.all((lines >= 0.1 * u.keV) & (lines < 1 * u.keV))
    assert np.all(probability > 0)


def test_cutoff_preserves_original_branching_fractions(monkeypatch):
    database = get_database("xcom")
    monkeypatch.setattr(
        database, "k_shell", lambda symbol: (1.1 * u.keV, 0.2, [0.9, 1.0] * u.keV, np.array([3, 1]))
    )
    _, _, energies, branching = fluorescence._k_shell(database, "Na")
    assert_allclose(energies, [1.0])
    assert_allclose(branching, [0.25])


@pytest.mark.parametrize("missing", [True, False])
def test_mixture_does_not_hide_missing_or_invalid_data(monkeypatch, missing):
    detector = Material({"C": 1, "Si": 1, "Ge": 1}, 1 * u.mm, database="xcom")
    original = detector._database.k_shell

    def lookup(symbol):
        if symbol != "Ge":
            return original(symbol)
        if missing:
            return 11.1 * u.keV, 0.54, [] * u.keV, np.array([])
        raise ValueError("unexpected backend error")

    monkeypatch.setattr(detector._database, "k_shell", lookup)
    with pytest.raises(ValueError, match="Ge" if missing else "unexpected backend error"):
        fluorescence_escape(30 * u.keV, detector)


@pytest.mark.parametrize("line, intensity", [(np.nan, 1.0), (1.5, 0.0), (1.5, np.nan)])
def test_invalid_line_data_raise(monkeypatch, line, intensity):
    detector = Material("Si", 1 * u.mm, database="xcom")
    monkeypatch.setattr(
        detector._database,
        "k_shell",
        lambda symbol: (1.84 * u.keV, 0.05, [line] * u.keV, np.array([intensity])),
    )
    with pytest.raises(ValueError, match="Invalid K fluorescence.*Si"):
        fluorescence_escape(10 * u.keV, detector)


def test_hydrogen_in_mixture_contributes_attenuation_without_escape_lines():
    pytest.importorskip("xraylib")
    detector = Material({"H": 1, "Si": 4}, 1 * u.mm, density=1 * u.g / u.cm**3, database="xraylib")
    probability, lines = fluorescence_escape(10 * u.keV, detector)
    _, _, si_lines, _ = detector._database.k_shell("Si")
    assert_allclose(lines, si_lines)
    assert 0 < probability.sum() < 1


@pytest.mark.parametrize("database", ["xcom", "xraylib", "xraydb"])
@pytest.mark.parametrize(
    "element, expected", [("Ge", 7.392), ("Cd", 6.275), ("Te", 6.085), ("I", 6.039), ("Cs", 5.949)]
)
def test_k_jump_ratio_matches_tabulated(database, element, expected):
    # Reference K-shell jump factors from xraylib.
    if database != "xcom":
        pytest.importorskip(database)
    assert_allclose(get_database(database).k_jump_ratio(element), expected, rtol=1e-3)


# Regression values from the the bundled data, not an indepnedent comparison.
# Divide the photoelectric coefficients above and below the K edge using
# XCOM's paired rows or the adjacent McMaster fits at edge3.
@pytest.mark.parametrize(
    "database, element, expected",
    [
        ("xcom", "Na", 11.88770),
        ("xcom", "Mg", 12.06594),
        ("mcmaster", "Na", 11.74323),
        ("mcmaster", "Mg", 11.59179),
        ("mcmaster", "P", 9.95422),
        ("mcmaster", "Ar", 9.90906),
        ("mcmaster", "Y", 6.85497),
    ],
)
def test_jump_uses_attenuation_edge(database, element, expected):
    # The fluorescence line list places these edges away from the actual jump.
    detector = Material(element, 1 * u.cm, density=1 * u.g / u.cm**3, database=database)
    assert_allclose(detector._database.k_jump_ratio(element), expected, rtol=1e-6)
    probability, _ = fluorescence_escape(30 * u.keV, detector)
    assert np.all(probability >= 0)
    assert 0 < probability.sum() < 1


@pytest.mark.parametrize("database, data", [("xcom", xcom), ("mcmaster", mcmaster)])
def test_bundled_k_jump_ratios(database, data):
    # Sodium is the first element with a K edge above the 1 keV table minimum.
    db = get_database(database)
    for z in range(11, 95):
        if z not in data.MISSING_ELEMENTS:
            ratio = db.k_jump_ratio(z)
            assert np.isfinite(ratio) and ratio > 1, (database, z, ratio)


def test_magnesium_response_probabilities():
    detector = Material("Mg", 1 * u.cm, density=1 * u.g / u.cm**3, database="xcom")
    response = Response(Stack([]), detector).response_matrix(np.linspace(1, 3, 101) * u.keV)
    assert np.all(response.eloss_matrix.value >= 0)
    assert np.all((response.efficiency >= 0) & (response.efficiency <= 1))


@pytest.mark.parametrize("database", ["mcmaster", "xcom"])
@pytest.mark.parametrize("ratio", [None, np.nan, np.inf, -1.0, 0.0, 0.9, 1.0])
def test_invalid_jump_ratio_bypassed_only_in_ssw_mode(monkeypatch, database, ratio):
    detector = Material("Ge", 1 * u.mm, database=database)
    monkeypatch.setattr(detector._database, "_k_jump_ratio", lambda element: ratio)
    with pytest.raises(ValueError, match="Invalid K jump ratio for Ge"):
        fluorescence_escape(30 * u.keV, detector)
    probability, _ = fluorescence_escape(30 * u.keV, detector, ssw_compatible=True)
    assert probability.sum() > 0


def test_k_shell_fraction_applied_unless_ssw_compatible():
    detector = Material(
        {"Cd": 112.4, "Te": 127.6}, 1 * u.mm, density=5.85 * u.g / u.cm**3, database="mcmaster"
    )
    energy = np.array([40.0, 100.0]) * u.keV
    corrected, _ = fluorescence_escape(energy, detector)
    ssw, _ = fluorescence_escape(energy, detector, ssw_compatible=True)
    ratio = corrected / ssw
    # McMaster's Cd and Te K jump ratios are about 6.5 and 6.2
    assert_allclose(ratio[:, :4], 1 - 1 / 6.505, rtol=2e-3)
    assert_allclose(ratio[:, 4:], 1 - 1 / 6.207, rtol=2e-3)


def test_cdte_jump_ratio_once_per_emitter(monkeypatch):
    detector = Material({"Cd": 112.4, "Te": 127.6}, 1 * u.mm, database="mcmaster")
    database = detector._database
    original = database.k_jump_ratio
    calls = []

    def record(element):
        calls.append(element)
        return original(element)

    monkeypatch.setattr(database, "k_jump_ratio", record)
    fluorescence_escape(_ENERGY * u.keV, detector, ssw_compatible=True)
    assert not calls
    fluorescence_escape(_ENERGY * u.keV, detector)
    assert sorted(calls) == ["Cd", "Te"]
