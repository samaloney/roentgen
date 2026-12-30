import numpy as np
import pytest
from numpy.testing import assert_allclose

import astropy.units as u

from roentgen.absorption.material import Material
from roentgen.absorption.xcom import (
    MISSING_ELEMENTS,
    _XCOMTable,
    _xcom_directory,
    coherent_mass_attenuation,
    incoherent_mass_attenuation,
    pair_mass_attenuation,
    photoelectric_mass_attenuation,
    total_mass_attenuation,
)

# real resp_calc.pro/xcom_obj->xsec() output, generated via hissw + local
# sswidl (same validation approach as as the McMaster/response_matrix tessts):
#   o = obj_new('xcom')
#   pe[i] = o->xsec(energy, z[i], 'PE')
_ELEMENTS = ["H", "C", "Si", "Fe", "Ge", "Cd", "Te", "Au"]
_PE_5KEV_IDL = [
    2.9317839e-02,
    1.8656542e01,
    2.4379736e02,
    1.3737897e02,
    2.4408688e02,
    7.6394366e02,
    8.9671320e02,
    6.5796136e02,
]
_PE_30KEV_IDL = [
    6.1658873e-05,
    5.7057630e-02,
    1.1606640e00,
    7.7628818e00,
    1.3353038e01,
    3.6884659e01,
    7.0745950e00,
    2.6113611e01,
]


def test_photoelectric_matches_idl_5kev():
    result = [photoelectric_mass_attenuation(el, 5 * u.keV).to_value("cm2/g") for el in _ELEMENTS]
    assert_allclose(result, _PE_5KEV_IDL, rtol=1e-5)


def test_photoelectric_matches_idl_30kev():
    result = [photoelectric_mass_attenuation(el, 30 * u.keV).to_value("cm2/g") for el in _ELEMENTS]
    assert_allclose(result, _PE_30KEV_IDL, rtol=1e-5)


def test_missing_elements():
    # SSW's own bundled xcom.fits has no table for z=91 either (mat_vs_z
    # raises "No table for z = 91"); z=93,94 are simply outside the range
    # mat_vs_z's lookup table (QORD) covers at all (it only maps z=1-92).
    assert MISSING_ELEMENTS == [91, 93, 94]


def test_missing_element_raises():
    with pytest.raises(ValueError):
        photoelectric_mass_attenuation(91, 30 * u.keV)


def test_energy_out_of_range_raises():
    with pytest.raises(ValueError):
        photoelectric_mass_attenuation("Si", 1e-3 * u.keV)
    with pytest.raises(ValueError):
        photoelectric_mass_attenuation("Si", 1e10 * u.keV)


@pytest.mark.parametrize("z", [z for z in range(1, 93) if z not in MISSING_ELEMENTS])
def test_all_elements_finite_and_positive(z):
    energy = u.Quantity([1, 10, 100, 1000, 1e5], "keV")
    for func in (
        photoelectric_mass_attenuation,
        coherent_mass_attenuation,
        incoherent_mass_attenuation,
        total_mass_attenuation,
    ):
        result = func(z, energy)
        assert np.all(np.isfinite(result))
        assert np.all(result.value > 0)


@pytest.mark.parametrize(
    ("z", "edge", "below", "above"),
    [
        (63, 1.7999999523162842, 3970.770263671875, 4149.09912109375),
        (89, 1.0799999237060547, 5610.24609375, 5689.826171875),
    ],
)
def test_xcom_triplicate_energies_preserve_both_sides_of_edge(z, edge, below, above):
    table = _XCOMTable(z)
    interpolator = table._interp["photoelectric"]
    log_edge = np.log10(edge)
    edge_index = np.searchsorted(interpolator.x, log_edge)

    assert np.all(np.diff(interpolator.x) > 0)
    assert interpolator.x[edge_index] == log_edge
    log_below = np.nextafter(log_edge, -np.inf)
    assert interpolator.x[edge_index - 1] == log_below
    assert_allclose(10 ** interpolator(log_below), below)
    assert_allclose(photoelectric_mass_attenuation(z, edge * u.keV).to_value("cm2/g"), above)


def _component_sum(element, energy):
    return (
        photoelectric_mass_attenuation(element, energy)
        + coherent_mass_attenuation(element, energy)
        + incoherent_mass_attenuation(element, energy)
        + pair_mass_attenuation(element, energy)
    )


@pytest.mark.parametrize("z", [z for z in range(1, 93) if z not in MISSING_ELEMENTS])
def test_total_at_tabulated_energies(z):
    # At repeated edges the public API selects the upper side.
    with (_xcom_directory / f"z{z:02d}.csv").open() as table:
        rows = (line for line in table if not line.startswith("#"))
        energy = np.unique(np.loadtxt(rows, delimiter=",", skiprows=1, usecols=0)) * u.keV
    assert_allclose(_component_sum(z, energy), total_mass_attenuation(z, energy), rtol=1e-6)


@pytest.mark.parametrize("element", ["H", "Si", "Ge", "Cd", "Pb"])
def test_interpolated_high_energy_total(element):
    # The total and components are interpolated independently. The largest
    # discrepancy in the bundled pair-production range is about 0.56% for H.
    energy = np.geomspace(1022, 1e8, 2001) * u.keV
    assert_allclose(
        _component_sum(element, energy), total_mass_attenuation(element, energy), rtol=0.006
    )


@pytest.mark.parametrize("energy", [3 * u.MeV, [0.1, 1.022, 1.7, 3] * u.MeV])
@pytest.mark.parametrize(
    "name, component", [("rayleigh", coherent_mass_attenuation), ("pair", pair_mass_attenuation)]
)
def test_xcom_material_components(name, component, energy):
    density = 5850 * u.kg / u.m**3
    detector = Material({"Cd": 2, "Te": 3}, 1 * u.mm, density=density, database="xcom")
    expected = 0.4 * component("Cd", energy) + 0.6 * component("Te", energy)
    mass = getattr(detector, f"{name}_mass_attenuation_coefficient")(energy)
    linear = getattr(detector, f"{name}_linear_attenuation_coefficient")(energy)
    assert mass.shape == linear.shape == energy.shape
    assert_allclose(mass.to_value("cm2/g"), expected.to_value("cm2/g"))
    assert_allclose(linear.to_value("1/cm"), (expected * density).to_value("1/cm"))


@pytest.mark.parametrize("database", ["nist", "mcmaster", "xraylib", "xraydb"])
def test_pair_requires_xcom(database):
    detector = Material("Ge", 1 * u.mm, database=database)
    with pytest.raises(NotImplementedError, match="pair production"):
        detector.pair_linear_attenuation_coefficient(30 * u.keV)


def test_mcmaster_rayleigh_component():
    from roentgen.absorption import mcmaster

    detector = Material("Ge", 1 * u.cm, database="mcmaster")
    energy = [30, 100] * u.keV
    expected = mcmaster.rayleigh_mass_attenuation("Ge", energy)
    assert_allclose(detector.rayleigh_mass_attenuation_coefficient(energy), expected)


def test_material_database_xcom():
    detector = Material("Ge", 500 * u.um, database="xcom")
    pe = detector.photoelectric_mass_attenuation_coefficient(30 * u.keV)
    assert_allclose(pe.to_value("cm2/g"), 13.353038, rtol=1e-5)

    transmission = detector.transmission(u.Quantity([10, 30, 60], "keV"))
    assert np.all((transmission >= 0) & (transmission <= 1))


def test_material_default_database_rejects_component_access():
    detector = Material("Ge", 500 * u.um)  # default database="nist"
    with pytest.raises(NotImplementedError):
        detector.photoelectric_mass_attenuation_coefficient(30 * u.keV)
    with pytest.raises(NotImplementedError):
        detector.rayleigh_mass_attenuation_coefficient(30 * u.keV)


@pytest.mark.parametrize(
    ("z", "edge", "below", "above"),
    [
        (63, 1.7999999523162842, 3970.770263671875, 4149.09912109375),
        (89, 1.0799999237060547, 5610.24609375, 5689.826171875),
    ],
)
def test_xcom_triplicate_edge(z, edge, below, above):
    interp = _XCOMTable(z)._interp["photoelectric"]
    log_edge = np.log10(edge)
    index = np.searchsorted(interp.x, log_edge)

    assert np.all(np.diff(interp.x) > 0)
    assert interp.x[index] == log_edge
    assert interp.x[index - 1] == np.nextafter(log_edge, -np.inf)
    assert_allclose(10 ** interp.y[index - 1], below)
    assert_allclose(
        photoelectric_mass_attenuation(z, edge * u.keV).to_value("cm2/g"),
        above,
    )


def test_pair_production_threshold_and_tabulated_channels():
    pair = pair_mass_attenuation("Ge", [1, 1.022, 1.023, 1.1, 3] * u.MeV)
    values = pair.to_value(u.cm**2 / u.g)
    assert np.all(values[:2] == 0)
    assert 0 < values[2] < values[3]
    np.testing.assert_allclose(
        values[3:], [5.75779677e-6, 0.00446041208 + 1.07073120e-5], rtol=1e-6
    )


def test_electron_field_pair_threshold():
    # Isolate the electron contributoin on Ge. The nuclear
    # channel is already open and dominates the total near 2044 keV.
    table = _XCOMTable(32)
    del table._pairs[1022.0]
    energies = np.array([2043.0, 2044.0, 2045.0, 2100.0])
    electron = table.evaluate("pair", energies)
    np.testing.assert_array_equal(electron[:2], 0.0)
    # The first positive Ge sample is at 2100 keV. Below it the reduced
    # coefficient is constant, leaving only the cubic threshold factor.
    first = 5.3259543442152335e-9
    assert_allclose(electron[2], first * ((1 / 2045) / (56 / 2100)) ** 3, rtol=1e-10)
    assert_allclose(electron[3], first, rtol=1e-12)
