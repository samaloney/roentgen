import numpy as np
import pytest
from numpy.testing import assert_allclose

import astropy.units as u

from roentgen.absorption.cross_section_database import get_database
from roentgen.absorption.material import Material, Response, Stack

_DATABASES = ["xraylib", "xraydb"]
_ENERGY = u.Quantity([5, 10, 30, 100], "keV")


@pytest.fixture(params=_DATABASES)
def database(request):
    pytest.importorskip(request.param)
    return request.param


def test_components_sum_to_total(database):
    fe = Material("Fe", 1 * u.mm, database=database)
    total = fe.mass_attenuation_coefficient(_ENERGY)
    parts = (
        fe.photoelectric_mass_attenuation_coefficient(_ENERGY)
        + fe.compton_mass_attenuation_coefficient(_ENERGY)
        + fe.rayleigh_mass_attenuation_coefficient(_ENERGY)
    )
    assert_allclose(total.to_value("cm2/g"), parts.to_value("cm2/g"), rtol=1e-6)


def test_xraylib_and_xraydb_agree_with_each_other():
    pytest.importorskip("xraylib")
    pytest.importorskip("xraydb")
    # both wrap the Elam tables
    a, b = (get_database(d).total("Fe", _ENERGY) for d in _DATABASES)
    assert_allclose(a.to_value("cm2/g"), b.to_value("cm2/g"), rtol=1e-3)


def test_scalar_energy_returns_scalar(database):
    result = Material("Si", 1 * u.mm, database=database).mass_attenuation_coefficient(30 * u.keV)
    assert result.isscalar
    assert 0 < result.to_value("cm2/g") < 1e4


@pytest.mark.parametrize("energy", [0.01 * u.keV, 1e4 * u.keV])
def test_out_of_range_energy_raises(database, energy):
    with pytest.raises(ValueError):
        get_database(database).total("Fe", energy)


def _response(database, material, density):
    detector = Material(material, 1 * u.mm, density=density * u.g / u.cm**3, database=database)
    return Response(Stack([]), detector)


@pytest.mark.parametrize(
    ("material", "density", "escape_range"),
    [("Ge", 5.32, (90, 97)), ({"Cd": 112.4, "Te": 127.6}, 5.85, (70, 83))],
)
def test_detector_response(database, material, density, escape_range):
    response = _response(database, material, density)
    edges = np.arange(5, 106, 2) * u.keV
    output = edges[::2]
    plain = response.response_matrix(edges, output)
    rm = response.response_matrix(edges, output, fwhm=lambda e: 2 * u.keV, scattering_function=True)

    count_area = u.ct * u.cm**2 / u.photon
    for matrix, unit in (
        (rm.eloss_matrix, count_area),
        (rm.pulse_height_matrix, count_area),
        (rm.smatrix, count_area / u.keV),
    ):
        assert matrix.shape == (25, 50)
        assert matrix.unit == unit
        assert np.all(np.isfinite(matrix))
        assert np.all(matrix.value >= 0)

    # At 104 keV the Compton continuum, K escape peaks and photopeak are separated.
    centers = (output[:-1] + output[1:]).to_value(u.keV) / 2
    escape = (centers >= escape_range[0]) & (centers <= escape_range[1])
    assert rm.eloss_matrix.value[escape, -1].sum() > 0
    assert rm.eloss_matrix.value[-1, -1] > 0
    assert not np.allclose(rm.eloss_matrix.value[:5, -1], plain.eloss_matrix.value[:5, -1])
    assert_allclose(rm.eloss_matrix.value[escape, -1], plain.eloss_matrix.value[escape, -1])
    assert not np.allclose(rm.pulse_height_matrix.value, rm.eloss_matrix.value)
    assert_allclose(rm.smatrix, rm.pulse_height_matrix / np.diff(output)[:, None])


def test_backends_agree_on_broadened_cdte_response():
    pytest.importorskip("xraylib")
    pytest.importorskip("xraydb")
    edges = np.arange(5, 106, 2) * u.keV
    matrices = []
    for database in _DATABASES:
        response = _response(database, {"Cd": 112.4, "Te": 127.6}, 5.85)
        rm = response.response_matrix(
            edges, edges[::2], fwhm=lambda e: 2 * u.keV, scattering_function=True
        )
        matrices.append(rm.pulse_height_matrix.value)

    # Allow for differences in line energies and yields. Compare the total
    # absolute discrepancy per incident bin so channel differences cannot cancel.
    a, b = matrices
    assert np.all(np.abs(a - b).sum(axis=0) < 0.01 * a.sum(axis=0))


@pytest.mark.parametrize("shape", [(), (4,), (2, 2), (2, 1, 2), (0, 2)])
@pytest.mark.parametrize("component", ["", "photoelectric_", "compton_", "rayleigh_"])
def test_mixture_attenuation_preserves_shape(database, component, shape):
    material = Material({"Cd": 2, "Te": 3}, 1 * u.mm, database=database)
    coefficient = getattr(material, f"{component}mass_attenuation_coefficient")
    energies = _ENERGY[: int(np.prod(shape))].reshape(shape)
    result = coefficient(energies.to(u.eV))
    expected = [coefficient(e).to_value("cm2/g") for e in energies.reshape(-1)]
    assert result.shape == shape
    assert_allclose(result.to_value("cm2/g"), np.reshape(expected, shape))
