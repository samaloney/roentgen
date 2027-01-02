"""
Compton scattering physics: the Klein-Nishina differential cross-section and
the single-Compton-scatter contribution to a detector response matrix.

Port of SSW's ``klein.pro``, ``klein_elctrn.pro``,
``compton_max_electron_energy.pro``, and ``resp_calc_compton_scatter.pro``.
The public `compton_scatter_matrix` takes `astropy.units.Quantity` energies;
the underscore-prefixed kernels below work on plain `numpy` arrays of energy
values in keV, matching the reference implementation closely to ease
validation, and are internal.

``klein.pro``'s ``tot``/``enew``/``electron_max`` keyword outputs aren't
ported: ``resp_calc_compton_scatter.pro`` never uses them, so only
the differential cross-section itself is needed here.

`_klein` is the plain free-electron Klein-Nishina cross-section (``klein.pro``
has a transcription error, which ``exact=False`` reproduces). Passing ``elements``
multiplies it by the incoherent scattering function S(q,Z) of J.H. Hubbell, Wm.J. Veigele, E.A. Briggs, R.T. Brown,
D.T. Cromer and R.J. Howerton, J. Phys. Chem. Ref. Data 4, 471 (1975);
erratum 6, 615 (1977), which accounts for bound-electron effects (suppresses
low-momentum-transfer scattering, more significant at low energy / high Z).
The tabulated data (z=1-98, see :download:`scripts/extract_scattering_function.py
<../../scripts/extract_scattering_function.py>`) is independent of the
cross-section database used for the interaction probabilities.
See :doc:`/examples/tutorial_14` for a comparison of the two continua.
"""

from functools import cache

import numpy as np

import astropy.constants as const
import astropy.units as u
from astropy.io import ascii

import roentgen
from roentgen.util.edges import edge_products, interp_linear_extrap

__all__ = ["incoherent_scattering_function", "compton_scatter_matrix"]

_ELECTRON_REST_ENERGY = (const.m_e * const.c**2).to_value(u.keV)  # ~511 keV
_CLASSICAL_ELECTRON_RADIUS = (const.alpha**2 * const.a0).to_value(u.cm)  # ~2.818e-13 cm
_HC_KEV_ANGSTROM = (const.h * const.c).to_value(u.keV * u.angstrom)  # ~12.398

# Fine electron-energy grid the continuum shape is evaluated and normalised on, from
# resp_calc_compton_scatter.pro: log spaced from 0.1 keV to 2% above the maximum electron energy
_FINE_GRID_MIN_ENERGY = 0.1  # keV
_FINE_GRID_MAX_MARGIN = 1.02
_FINE_GRID_EDGES = 101

# Reuse one rule for every smooth interval, independent of photon energy.
_QUADRATURE_NODES, _QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(16)

_SCATTERING_FUNCTION_FILE = roentgen._data_directory / "incoherent_scattering_function.csv"


@cache
def _load_scattering_function_table():
    return ascii.read(_SCATTERING_FUNCTION_FILE, format="csv", comment="#")


@u.quantity_input(q=1 / u.angstrom)
def incoherent_scattering_function(z, q):
    """
    The incoherent scattering function S(q,Z) of an atom.

    Log-log interpolated from Hubbell et al. (1975), tends to ``z`` at large
    ``q`` and goes as ``q**2`` below the tabulated range.

    Parameters
    ----------
    z : `int`
        Atomic number, 1-98.
    q : `astropy.units.Quantity`
        Momentum transfer variable sin(theta/2)/wavelength, in units of inverse length.

    Returns
    -------
    `numpy.ndarray`
        S(q,Z), dimensionless.
    """
    table = _load_scattering_function_table()
    column = f"z{int(z):02d}"
    if column not in table.colnames:
        raise ValueError(f"No incoherent scattering function data for z={z} (supported: 1-98).")
    table_q = np.asarray(table["q"], dtype=float)
    table_s = np.asarray(table[column], dtype=float)

    q = np.asarray(q.to_value(1 / u.angstrom), dtype=float)
    # interpolate in log-log, the clipped q below table_q[0] is then scaled back with S ~ q**2
    clipped = np.clip(q, table_q[0], table_q[-1])
    s = np.exp(np.interp(np.log(clipped), np.log(table_q), np.log(table_s)))
    return np.where(q < table_q[0], table_s[0] * (q / table_q[0]) ** 2, s)


def _scattering_factor(photon_energy, one_minus_mu, elements):
    """S(q,Z) averaged over ``elements`` per electron, so it multiplies a per-electron
    Klein-Nishina cross-section."""
    q = photon_energy / _HC_KEV_ANGSTROM * np.sqrt(one_minus_mu / 2.0)
    atoms = sum(
        weight * incoherent_scattering_function(z, q << (1 / u.angstrom))
        for z, weight in elements.items()
    )
    electrons = sum(weight * z for z, weight in elements.items())
    return atoms / electrons


def _compton_max_electron_energy(photon_energy):
    """
    Maximum kinetic energy of a Compton-scattered electron.

    From finematics (conservation of energy and momentum) alone.

    Parameters
    ----------
    photon_energy : `numpy.ndarray` or float
        Incident photon energy in keV.

    Returns
    -------
    Maximum scattered-electron kinetic energy, in keV.
    """
    alpha = photon_energy / _ELECTRON_REST_ENERGY
    return photon_energy / (0.5 / alpha + 1.0)


def _klein(photon_energy, mu, elements=None, exact=True):
    """
    Klein-Nishina differential Compton scattering cross-section, in
    cm2 electron-1 sr-1.

    Free-electron formula, unless ``elements`` is given in which case it is
    multiplied by the incoherent scattering function S(q,Z) (see the module
    docstring).

    ``klein.pro`` has ``(1/(1+alpha(1-mu)))**3`` where the Klein-Nishina formula has a
    power of 2, i.e. an extra factor of E'/E that makes it integrate to less than the true
    total cross-section (by 5% at 30 keV, 34% at 500 keV). The default ``exact=True`` uses the
    correct power, ``exact=False`` reproduces ``klein.pro``.

    Parameters
    ----------
    photon_energy : float
        Incident photon energy in keV (scalar).
    mu : `numpy.ndarray`
        Cosine of the angle between the incident and scattered photons.
    elements : `dict`, optional
        ``{atomic number: relative number of atoms}`` of the scatterer
        (e.g. mass fraction / atomic mass), enables the S(q,Z) correction.
    exact : `bool`, optional
        Use the exact Klein-Nishina formula instead of the ``klein.pro`` one. Default `True`.
    """
    alpha = photon_energy / _ELECTRON_REST_ENERGY
    one_minus_mu = 1.0 - mu
    alpha_one_minus_mu = alpha * one_minus_mu
    one_plus_alpha_term = 1.0 + alpha_one_minus_mu
    one_plus_mu2 = 1.0 + mu**2
    result = (
        _CLASSICAL_ELECTRON_RADIUS**2
        * (1.0 / one_plus_alpha_term) ** (2 if exact else 3)
        * (one_plus_mu2 / 2.0)
        * (1.0 + alpha_one_minus_mu**2 / one_plus_mu2 / one_plus_alpha_term)
    )
    if elements is not None:
        result = result * _scattering_factor(photon_energy, one_minus_mu, elements)
    return result


def _klein_electron(photon_energy, electron_energy, elements=None, exact=True):
    """
    Klein-Nishina differential Compton cross-section as a function of a the kinetic energy of the scattered electron.

    Parameters
    ----------
    photon_energy : float
        Incident photon energy in keV (scalar).
    electron_energy : `numpy.ndarray`
        Kinetic energy of the scattered electron, in keV.
    elements, exact : optional
        As for `_klein`.

    Returns
    -------
    `numpy.ndarray`
        Same shape as ``electron_energy``; zero wherever kinematically invalid.
    """
    alpha = photon_energy / _ELECTRON_REST_ENERGY
    electron_energy = np.asarray(electron_energy, dtype=float)
    differential_cross_section = np.zeros_like(electron_energy)

    mu = np.full_like(electron_energy, 2.0)  # out-of-range cosine sentinal, recieved from _klein()
    kinematically_possible = photon_energy > electron_energy
    mu[kinematically_possible] = (
        1.0
        - electron_energy[kinematically_possible]
        / (photon_energy - electron_energy[kinematically_possible])
        / alpha
    )

    valid = np.abs(mu) <= 1.0
    if np.any(valid):
        dsigma_dmu = 2.0 * np.pi * _klein(photon_energy, mu[valid], elements, exact)
        differential_cross_section[valid] = (
            dsigma_dmu * (1.0 + alpha * (1.0 - mu[valid])) ** 2 / alpha / photon_energy
        )
    return differential_cross_section


def _value_locate(edges_1d, values):
    """Index i such that edges_1d[i] <= value < edges_1d[i+1] (ascending edges_1d)."""
    return np.searchsorted(edges_1d, values, side="right") - 1


def _channel_fractions(photon_energy, channel_edges, elements):
    r"""Integrate the Compton probability in each recoil energy channel.

    Parameters
    ----------
    photon_energy : float
        Incident photon energy in keV.
    channel_edges : `numpy.ndarray`
        Increasing recoil energy edges in keV.
    elements : `dict` or `None`
        Relative atom counts by atomic number, or `None` for free electrons.

    Returns
    -------
    `numpy.ndarray`
        Channel fractions normalized over the full physical recoil range.

    Notes
    -----
    For recoil energy :math:`T`, use :math:`x = \ln(E/(E-T))` to resolve
    the narrow forward peak at high energies. With :math:`k = e^{-x}` and
    :math:`\mu = \cos\theta`, the Jacobian :math:`|d\mu/dx| = 1/(\alpha k)`
    gives the Klein-Nishina integrand :math:`1 + k^2 - k(1-\mu^2)` up to
    a constant that cancels in the normalization.
    """
    alpha = photon_energy / _ELECTRON_REST_ENERGY
    xmax = np.log1p(2 * alpha)
    tmax = _compton_max_electron_energy(photon_energy)
    t = np.clip(channel_edges, 0.0, tmax)
    edges = np.log1p(t / (photon_energy - t))
    edges[t == tmax] = xmax

    # Include the unobserved tails and split at each change of slope in S(q,Z).
    boundaries = [edges, [0.0, xmax]]
    if elements is not None:
        q = np.asarray(_load_scattering_function_table()["q"])
        knots = np.log1p(2 * alpha * (q * _HC_KEV_ANGSTROM / photon_energy) ** 2)
        boundaries.append(knots[knots < xmax])
    grid = np.unique(np.concatenate(boundaries))

    half_width = np.diff(grid) / 2
    x = grid[:-1, None] + half_width[:, None] * (1 + _QUADRATURE_NODES)
    k = np.exp(-x)
    # Keep 1 - mu directly to retain small momentum transfers near the forward direction.
    one_minus_mu = np.expm1(x) / alpha
    kernel = 1 + k**2 - k * one_minus_mu * (2 - one_minus_mu)
    if elements is not None:
        kernel *= _scattering_factor(photon_energy, one_minus_mu, elements)
    integrals = half_width * (kernel @ _QUADRATURE_WEIGHTS)

    # Bin by left endpoint. The first and last buckets are outside the output grid.
    bins = np.searchsorted(edges, grid[:-1], side="right")
    weights = np.bincount(bins, weights=integrals, minlength=edges.size + 1)
    return weights[1:-1] / integrals.sum()


@u.quantity_input
def compton_scatter_matrix(
    channel_edges: u.Quantity[u.keV],
    photon_edges: u.Quantity[u.keV],
    compton_probability,
    *,
    elements=None,
    ssw_compatible=False,
):
    """Estimate the single-scatter Compton contribution to a detector response.

    By default, Gauss-Legendre quadrature integrates in the logarithm of
    the incident to scattered photon energy ratio. The integration splits at
    at channel edges and scattering-function knots. Normalisation covers
    the full recoil range, including losses outside the output grid.
    With ``ssw_compatible=True``, the legacy calculation interpolates from
    a 100-bin logarithmic grid to channel centers. Its channle probabilities
    may sum to more or less than the interaction probability even with full
    recoil coverage.

    Parameters
    ----------
    channel_edges : `astropy.units.Quantity`
        Output (energy-loss) bin edges.
    photon_edges : `astropy.units.Quantity`
        Input photon energy bin edges. The default uses arithmetic bin centers
        to match the interaction probabilities. With ``ssw_compatible=True``, the
        Compton continuum uses geometric centers as in SSW.
    compton_probability : `numpy.ndarray`
        Probability of a Compton interaction in the detector, one per input
        photon energy bin.
    elements : `dict`, keyword-only, optional
        Atomic numbers mapped to relative atom counts for the incoherent
        scattering function. The default uses free-electron scattering.
    ssw_compatible : `bool`, keyword-only, optional
        Use the geometric photon bin centers, legacy Klein-Nishina formula
        and unclipped final channel width of ``resp_calc_compton_scatter.pro``.
        The default (`False`) uses arithmetic centers, the standard formula
        and integrates only the part of each channel wihtin the recoil range.

    Returns
    -------
    `numpy.ndarray`
        Dimensionless ``(n_output_bins, n_photon_bins)`` matrix of the
        Compton-scatter contribution to the response (a probability).

    Raises
    ------
    ValueError
        If ``elements`` is supplied with ``ssw_compatible=True``.
    """
    if ssw_compatible and elements is not None:
        raise ValueError("elements cannot be supplied with ssw_compatible=True")

    photon_edges = photon_edges.to_value(u.keV)
    channel_edges = channel_edges.to_value(u.keV)
    photon_bins = edge_products(photon_edges)
    photon_center = photon_bins.gmean if ssw_compatible else photon_bins.mean

    channel_bins = edge_products(channel_edges)
    channel_edges_1 = channel_bins.edges_1

    n_photon_bins = photon_center.size
    n_channel_bins = channel_bins.width.size
    compton_matrix = np.zeros((n_channel_bins, n_photon_bins))

    max_electron_energy = _compton_max_electron_energy(photon_center)
    valid_photon_bins = np.flatnonzero(max_electron_energy > channel_edges_1[0])
    if valid_photon_bins.size == 0:
        return compton_matrix

    if not ssw_compatible:
        for i in valid_photon_bins:
            compton_matrix[:, i] = (
                _channel_fractions(photon_center[i], channel_edges_1, elements)
                * compton_probability[i]
            )
        return compton_matrix

    # Legacy sampling adjusts the center and width of the last populated channel.
    channel_center = channel_bins.gmean
    channel_width = channel_bins.width
    channel_edges_2 = channel_bins.edges_2
    limited_max_energy = np.minimum(max_electron_energy, channel_edges_2[1, n_channel_bins - 1])
    max_channel_index = np.minimum(
        _value_locate(channel_edges_1, max_electron_energy), n_channel_bins - 1
    )
    for i in range(valid_photon_bins[0], n_photon_bins):
        channel_center_i = channel_center.copy()
        channel_width_i = channel_width.copy()
        if max_channel_index[i] >= 0:
            channel_center_i[max_channel_index[i]] = np.sqrt(
                channel_edges_2[0, max_channel_index[i]] * limited_max_energy[i]
            )
            channel_width_i[max_channel_index[i]] = (
                max_electron_energy[i] - channel_edges_2[0, max_channel_index[i]]
            )

        fine_grid_edges = np.geomspace(
            _FINE_GRID_MIN_ENERGY, max_electron_energy[i] * _FINE_GRID_MAX_MARGIN, _FINE_GRID_EDGES
        )
        fine_bins = edge_products(fine_grid_edges)
        fine_width, fine_center = fine_bins.width, fine_bins.gmean

        differential_cross_section = _klein_electron(
            photon_center[i], fine_center, elements, exact=False
        )
        total_cross_section = np.sum(fine_width * differential_cross_section)

        n_valid_channels = max_channel_index[i] + 1
        channel_cross_section = np.zeros(n_channel_bins)
        channel_cross_section[:n_valid_channels] = interp_linear_extrap(
            channel_center_i[:n_valid_channels], fine_center, differential_cross_section
        )

        channel_cross_section = (
            (channel_cross_section / total_cross_section) * channel_width_i * compton_probability[i]
        )
        compton_matrix[:, i] = channel_cross_section

    return compton_matrix
