import numpy as np
import pytest
from scipy.integrate import quad
from numpy.testing import assert_allclose

import astropy.units as u

from roentgen.absorption.material import Material, Response
from roentgen.response.compton import _ELECTRON_REST_ENERGY, _HC_KEV_ANGSTROM
from roentgen.response.compton import _compton_max_electron_energy as compton_max_electron_energy
from roentgen.response.compton import _klein as klein
from roentgen.response.compton import _load_scattering_function_table
from roentgen.response.compton import compton_scatter_matrix, incoherent_scattering_function

ENERGY = 30.0
MU = np.cos(np.array([0.3, 1.0, 2.5]))


def test_limits():
    assert_allclose(incoherent_scattering_function(26, 1e4 / u.angstrom), 26, rtol=1e-6)
    # S goes as q**2 below the table
    s1, s2 = incoherent_scattering_function(26, np.array([1e-4, 2e-4]) / u.angstrom)
    assert_allclose(s2 / s1, 4)


def test_unsupported_z():
    with pytest.raises(ValueError, match="z=99"):
        incoherent_scattering_function(99, 1.0 / u.angstrom)


def test_klein_default_unchanged_and_hydrogen_nearly_free():
    free = klein(ENERGY, MU)
    assert_allclose(klein(ENERGY, MU, {1: 1.0}), free, rtol=5e-2)
    assert np.all(klein(ENERGY, MU, {26: 1.0}) < free)


def test_matches_xraylib():
    xraylib = pytest.importorskip("xraylib")
    angle = np.arccos(MU)
    for z in (6, 26, 79):
        expected = [xraylib.SF_Compt(z, ENERGY / 12.3984 * np.sin(th / 2)) / z for th in angle]
        assert_allclose(klein(ENERGY, MU, {z: 1.0}) / klein(ENERGY, MU), expected, rtol=2e-3)


def test_response_matrix_scattering_function_changes_continuum_shape_only():
    detector = Material("Ge", 0.5 * u.cm, database="mcmaster")
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    edges = np.geomspace(10, 100, 60) * u.keV

    def matrix(**kwargs):
        return response.response_matrix(edges, **kwargs).eloss_matrix

    plain = matrix()
    corrected = matrix(scattering_function=True)
    assert not np.allclose(plain, corrected)
    # same total interaction probability per input energy, only redistributed (away from the top
    # of the output grid, where the continuum is truncated)
    assert_allclose(plain.sum(axis=0)[:50], corrected.sum(axis=0)[:50], rtol=1e-2)


def _klein_nishina_total(energy):
    """Analytic total Klein-Nishina cross-section, cm2 per electron."""
    a = energy / 510.99895
    r2 = 7.940787e-26
    return (
        2
        * np.pi
        * r2
        * (
            (1 + a) / a**2 * (2 * (1 + a) / (1 + 2 * a) - np.log(1 + 2 * a) / a)
            + np.log(1 + 2 * a) / (2 * a)
            - (1 + 3 * a) / (1 + 2 * a) ** 2
        )
    )


@pytest.mark.parametrize("energy", [30.0, 150.0, 500.0])
def test_exact_klein_integrates_to_total_cross_section(energy):
    mu = np.linspace(-1, 1, 20001)
    exact = 2 * np.pi * np.trapezoid(klein(energy, mu, exact=True), mu)
    assert_allclose(exact, _klein_nishina_total(energy), rtol=1e-4)
    # klein.pro's version is low by a factor E'/E
    assert 2 * np.pi * np.trapezoid(klein(energy, mu, exact=False), mu) < 0.97 * exact


def test_response_matrix_ssw_compatible_changes_continuum():
    detector = Material("Ge", 0.5 * u.cm, database="mcmaster")
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    edges = np.geomspace(10, 100, 60) * u.keV
    corrected = response.response_matrix(edges).eloss_matrix
    ssw = response.response_matrix(edges, ssw_compatible=True).eloss_matrix
    assert not np.allclose(corrected, ssw)


def test_compton_last_bin_width_not_oversized():
    # 300 keV photons have a maximum electron energy of 162 keV, well above the last channel edge
    channel_edges = np.linspace(1, 50, 99) * u.keV
    photon_edges = np.array([299.0, 301.0]) * u.keV
    corrected = compton_scatter_matrix(channel_edges, photon_edges, np.array([1.0]))
    ssw = compton_scatter_matrix(channel_edges, photon_edges, np.array([1.0]), ssw_compatible=True)
    # the part of the continuum inside the channels can't exceed the Compton probability
    assert corrected.sum() < 1.0
    assert ssw.sum() > 1.0


def test_response_flags_are_keyword_only():
    detector = Material("Ge", 0.5 * u.cm, database="mcmaster")
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    args = ([10, 20, 40] * u.keV, None, None, 0 * u.deg, 1 * u.cm**2)
    response.response_matrix(*args)
    with pytest.raises(TypeError):
        response.response_matrix(*args, True)
    with pytest.raises(TypeError):
        response.response_matrix(*args, False, True)


def test_scattering_function_rejects_ssw_compatibility():
    detector = Material("Ge", 0.5 * u.cm, database="mcmaster")
    response = Response(Material("N", 1e-30 * u.um, database="mcmaster"), detector)
    with pytest.raises(ValueError, match="scattering_function.*ssw_compatible"):
        response.response_matrix(
            [10, 20, 40] * u.keV, scattering_function=True, ssw_compatible=True
        )


def test_compton_options_are_keyword_only():
    args = ([1, 5, 10] * u.keV, [50, 100] * u.keV, np.array([1.0]))
    with pytest.raises(TypeError):
        compton_scatter_matrix(*args, False)
    with pytest.raises(TypeError):
        compton_scatter_matrix(*args, exact=False)


def test_compton_rejects_elements_in_ssw_mode():
    with pytest.raises(ValueError, match="elements.*ssw_compatible"):
        compton_scatter_matrix(
            [1, 5, 10] * u.keV,
            [50, 100] * u.keV,
            np.array([1.0]),
            elements={32: 1.0},
            ssw_compatible=True,
        )


def _angle_cosine(energy, electron_energy):
    return np.clip(
        1.0 - electron_energy / (energy / _ELECTRON_REST_ENERGY * (energy - electron_energy)), -1, 1
    )


def _compton_column(energy, elements=None):
    """Matrix column of a unit-probability Compton interaction, on channels that run past the
    maximum electron energy, and the channel edges."""
    edges = np.linspace(0.0, 1.3 * compton_max_electron_energy(energy), 60)
    photon_edges = energy * np.array([0.999, 1.001])  # arithmetic center is energy
    column = compton_scatter_matrix(
        edges * u.keV, photon_edges * u.keV, np.array([1.0]), elements=elements
    )
    return column[:, 0], edges


@pytest.mark.filterwarnings("error::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("elements", [None, {26: 1.0}, {31: 0.5, 33: 0.5}])
@pytest.mark.parametrize("energy", [30.0, 100.0, 500.0])
def test_compton_scatter_matrix_integrates_over_channels(energy, elements):
    column, edges = _compton_column(energy, elements)
    t = np.minimum(edges, compton_max_electron_energy(energy))
    mu = _angle_cosine(energy, t)

    # The log-log interpolation of S(q,Z) changes slope at each tabulated q.
    # Map those knots to cos(theta) once for both the channels and the total.
    knots = np.empty(0)
    if elements is not None:
        q = np.asarray(_load_scattering_function_table()["q"])
        knots = 1.0 - 2.0 * (q * _HC_KEV_ANGSTROM / energy) ** 2

    def integral(a, b):
        if a == b:
            return 0.0
        points = knots[(knots > a) & (knots < b)]
        return quad(
            lambda m: klein(energy, np.array([m]), elements)[0],
            a,
            b,
            points=points if points.size else None,
            limit=points.size + 50,  # Keep the usual adaptive budget beyond the known splits.
            epsabs=0,
            epsrel=1e-10,
        )[0]

    expected = np.array([integral(b, a) for a, b in zip(mu[:-1], mu[1:])]) / integral(-1.0, 1.0)
    assert_allclose(column, expected, rtol=1e-9, atol=1e-12)
    assert_allclose(column.sum(), 1.0, rtol=1e-12)


@pytest.mark.parametrize("energy", [30.0, 100.0, 500.0])
def test_compton_scatter_matrix_matches_xraylib(energy):
    xraylib = pytest.importorskip("xraylib")
    column, edges = _compton_column(energy)
    theta = np.arccos(_angle_cosine(energy, np.minimum(edges, compton_max_electron_energy(energy))))

    def rate(angle):
        return 2 * np.pi * np.sin(angle) * xraylib.DCS_KN(energy, angle)

    expected = np.array(
        [quad(rate, a, b, epsabs=0, epsrel=1e-10)[0] for a, b in zip(theta[:-1], theta[1:])]
    )
    assert_allclose(column, expected / xraylib.CS_KN(energy), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("energy", [500.0, 1e4, 1e6, 1e8])
@pytest.mark.parametrize("elements", [None, {31: 1.0, 33: 1.0}])
def test_compton_conservation_across_channel_widths(energy, elements):
    photons = [energy - 1, energy + 1] * u.keV
    probability = np.array([0.37])
    for n in (1, 10, 1000):
        edges = np.linspace(0, energy, n + 1) * u.keV
        column = compton_scatter_matrix(edges, photons, probability, elements=elements)[:, 0]
        assert np.all(column >= 0)
        assert_allclose(column.sum(), probability[0], rtol=1e-12)


@pytest.mark.filterwarnings("error::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("energy", [1e4, 1e6, 1e8])
def test_high_energy_cropped_channels(energy):
    # Independent angular integral. Half angles resolve forward scattering
    # without subtracting nearly equal cosines at high energies.
    alpha = energy / _ELECTRON_REST_ENERGY

    def rate(theta):
        k = 1 / (1 + 2 * alpha * np.sin(theta / 2) ** 2)
        return np.sin(theta) * k**2 * (k + 1 / k - np.sin(theta) ** 2)

    fractions = np.array([0.1, 0.5, 0.9])
    theta = 2 * np.arcsin(np.sqrt(fractions / (2 * alpha * (1 - fractions))))
    total = quad(rate, 0, np.pi, epsabs=0, epsrel=1e-12)[0]
    expected = [
        quad(rate, lo, hi, epsabs=0, epsrel=1e-12)[0] / total
        for lo, hi in zip(theta[:-1], theta[1:])
    ]
    matrix = compton_scatter_matrix(
        fractions * energy * u.keV, [energy - 1, energy + 1] * u.keV, np.ones(1)
    )
    assert_allclose(matrix[:, 0], expected, rtol=1e-10)


@pytest.mark.parametrize("energy", [30.0, 500.0, 1e4, 1e6, 1e8])
@pytest.mark.parametrize("elements", [None, {31: 1.0, 33: 1.0}])
def test_compton_rebinning_consistency(energy, elements):
    """Integrating wide channels agrees with summing their subchannels."""
    photons = [energy - 1, energy + 1] * u.keV
    edges = np.linspace(0, compton_max_electron_energy(energy), 4097) * u.keV
    probability = np.array([0.37])
    fine = compton_scatter_matrix(edges, photons, probability, elements=elements)[:, 0]
    coarse = compton_scatter_matrix(edges[::1024], photons, probability, elements=elements)[:, 0]
    assert_allclose(coarse, fine.reshape(coarse.size, -1).sum(axis=1), rtol=1e-10, atol=1e-14)
