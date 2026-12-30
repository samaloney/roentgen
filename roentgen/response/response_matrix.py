"""Detector response matrices based on SolarSoft's ``resp_calc.pro``.

The response combines photoelectric absorption, K-shell fluorescence
escape and single Compton scattering, with optional Gaussian broadening.
See :ref:`response-model-limits` and :ref:`response-ssw-compatibility`.

For XCOM detectors the default response also includes Rayleigh losses and
pair production with annihilation escape.

In compatibility mode, window transmission uses the database selected
for each optical element and CdTe escape attenuation uses per-line indexing.
SSW uses McMaster coefficients for the window and can index the wrong CdTe
line when calculating several photon energies at once.

.. todo::
    Support arbitrary output grids by integrating the response within each
    input bin, using quadrature weights normalized to preserve the per-photon response.
    Retain the existing calculation for ssw_compatible=True.

"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expn

import astropy.units as u
from astropy.units import Quantity

import roentgen
from roentgen.response.compton import compton_scatter_matrix
from roentgen.response.fluorescence import fluorescence_escape
from roentgen.response.pulse_spread import _broaden_peaks, pulse_spread_matrix
from roentgen.util import get_atomic_number
from roentgen.util.edges import edge_products, interp_linear_extrap

__all__ = ["ResponseMatrix"]


def _pair_depth_rule():
    """Map Gauss-Legendre nodes to fractional depth x = u**4 on [0, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(32)
    u = (nodes + 1) / 2
    return u[:, None] ** 4, weights * 2 * u**3


_PAIR_DEPTH_NODES, _PAIR_DEPTH_WEIGHTS = _pair_depth_rule()


@dataclass
class ResponseMatrix:
    """
    Detector response matrices and associated energy grids.

    ``pulse_shape`` describes Gaussian broadening at output channel centers.
    In default mode it acts on the binned Compton continuum only. Discrete
    peaks are broadened at their deposited energies. Only SSW mode
    guarantees ``pulse_height_matrix == pulse_shape @ eloss_matrix``
    up to floating-point rounding.
    """

    # input photon energy bin edges, shape (n_photon + 1,)
    ein: u.Quantity
    # output (PHA channel) energy bin edges, shape (n_output + 1,)
    eout: u.Quantity
    # (n_output, n_photon) energy-loss matrix, before resolution broadening, in ct cm2 / ph:
    # ``eloss_matrix @ fluence`` gives counts per output bin for the photon fluence
    # (ph / cm2) in each input bin
    eloss_matrix: u.Quantity
    # (n_output, n_photon) pulse-height matrix, after resolution broadening
    # same units (``None`` if no ``fwhm`` was given)
    pulse_height_matrix: u.Quantity | None
    # pulse_height_matrix per unit output energy, in ct cm2 / (ph keV), i.e. counts/keV from
    # ``smatrix @ fluence`` (``None`` if no ``fwhm`` was given)
    smatrix: u.Quantity | None
    # relative (dimensionless) photopeak efficiency per input photon energy bin
    efficiency: np.ndarray
    # (n_output, n_output) dimensionless Gaussian resolution pulse-spread matrix (``None`` if no ``fwhm`` was given)
    pulse_shape: np.ndarray | None


def _edges_kev(value):
    return np.atleast_1d(value.to_value(u.keV)).astype(float)


def _deposit_ssw(matrix, centers, energy, amount, overwrite=False):
    """Deposit peaks using the channel interpolation and indexing of SSW.

    Parameters
    ----------
    matrix : `numpy.ndarray`
        Dimensionless energy-loss probabilities of shape ``(n_output, n_photon)``.
        Rows represent output channels and columns represent input photon bins.
    centers : `numpy.ndarray`
        Increasing output channel centers in keV, of length ``n_output``.
    energy : `numpy.ndarray`
        Deposited peak energies in keV, one per input photon bin.
    amount : `numpy.ndarray`
        Peak probabilities to distribute, one per input photon bin.
    overwrite : `bool`, optional
        If `True`, assign the weighted photopeak probabilities to the target
        entries. If `False` (default), add escape peak probabilities to the
        existing entries and skip peaks beyond the last flattened position.

    Returns
    -------
    None
        The target entries of ``matrix`` are updated in place.

    Notes
    -----
    SSW's ``resp_calc.pro`` interpolates a fractional channel index from
    ``centers``, clamps negative indices to zero and splits each peak
    linearly between adjacent indices. In IDL's flattened array the output
    channel varies fastest, so a peak above the last channel can spill into
    the next photon column. Indices past the end of the array are clipped
    to its last element after the escape peak selection.
    """
    n_output_bins, nflux = matrix.shape
    position = np.maximum(interp_linear_extrap(energy, centers, np.arange(n_output_bins)), 0.0)
    columns = np.arange(nflux)
    if not overwrite:
        # SSW drops escape peaks beyond the last element of the flattened matrix.
        columns = np.flatnonzero(position + columns * n_output_bins <= matrix.size - 1)
        position = position[columns]
        amount = amount[columns]
    flat_position = position + columns * n_output_bins
    index_lo = np.floor(flat_position).astype(int)
    weight_hi = flat_position - index_lo
    last = matrix.size - 1
    for index, weight in (
        (np.minimum(index_lo, last), 1.0 - weight_hi),
        (np.minimum(index_lo + 1, last), weight_hi),
    ):
        # IDL arrays are indexed with the output energy varying fastest
        rows, cols = index % n_output_bins, index // n_output_bins
        if overwrite:
            matrix[rows, cols] = amount * weight
        else:
            matrix[rows, cols] += amount * weight


def _deposit_peaks(matrix, edges, energy, amount):
    """Bin discrete peaks in left-closed channels, including the final upper edge."""
    columns = np.flatnonzero((energy >= edges[0]) & (energy <= edges[-1]))
    rows = np.searchsorted(edges[1:-1], energy[columns], side="right")
    matrix[rows, columns] += amount[columns]


def _pair_escape(detector, optical_depth):
    """Calculate annihilation photon escape probabilities given pair production.

    Parameters
    ----------
    detector : `~roentgen.absorption.material.Material`
        Slab supplying the thickness and photoelectric attenuation at 511 keV.
    optical_depth : `numpy.ndarray`
        Positive dimensionless optical depths along the incident ray, one
        per photon energy with a nonzero pair-production probability.

    Returns
    -------
    single : `numpy.ndarray`
        Probability of exactly one photon escaping at each incident energy.
    double : float
        Probability of both photons escaping, independent of incident energy.

    Notes
    -----
    Assume local charged-particle stopping and isotropic, back-to-back emission
    in an infinite slab. Approximate capture by photoelectric absorption alone.
    The angular average of exp(-tau / cos(angle)) is E2(tau). For both photons
    to escape the combined path crosses the whole slab, independent of depth.

    The expected number of of escaping photons is symmetric about the midplane.
    Fold the incident interaction density onto the front half of the slab
    and use a fourth-power substitution to resolve the logarithmic slope
    of E2 near either surface.
    """
    mu = detector.photoelectric_linear_attenuation_coefficient(511 * u.keV)
    tau = (mu * detector.thickness).to_value(u.one)
    double = expn(2, tau)

    # Beyond 40 optical depths either the interaction density or the escape
    # probability is exponentially suppressed on both sides of the midplane.
    limit = np.minimum(0.5, 40 / np.maximum(optical_depth, tau))
    depth = limit * _PAIR_DEPTH_NODES
    density = np.exp(-optical_depth * depth) + np.exp(-optical_depth * (1 - depth))
    density *= optical_depth / -np.expm1(-optical_depth)
    escapes = expn(2, tau * depth) + expn(2, tau * (1 - depth))
    single = limit * (_PAIR_DEPTH_WEIGHTS @ (density * (escapes - 2 * double)))
    return np.maximum(single, 0), double


@u.quantity_input
def _compute_response_matrix(
    response,
    nflux: int,
    elo: Quantity[u.keV],
    ehi: Quantity[u.keV],
    fwhm=None,
    eout: Quantity[u.keV] | None = None,
    edges_in: Quantity[u.keV] | None = None,
    edges_out: Quantity[u.keV] | None = None,
    theta: Quantity[u.deg] = 0 * u.deg,
    area: Quantity[u.cm**2] = 1 * u.cm**2,
    nosigma: bool = False,
    linearpha: bool = False,
    *,
    scattering_function: bool = False,
    ssw_compatible: bool = False,
):
    """Compute the full detector energy-redistribution (response) matrix.

    Private direct port of ``resp_calc.pro``, keeping its full set of
    options. The public entry point is `Response.response_matrix`, which
    forwards to this.

    Port of SSW's ``resp_calc.pro`` for a grid of input photon
    energies, the probability of a photon beeing measured in each output
    (PHA) energy bin, including the photopeak, single Compton-scatter
    escape, K-shell fluorescence escape peaks, and (unless ``nosigma``)
    Gaussian resolution broadening.

    ``response.detector`` must be an `~roentgen.absorption.material.Material`
    built with McMaster, XCOM, xraylib or xraydb (a single
    element, or a dict of elements), the photoelectric/Compton split this
    needs isn't available from the default NIST-backed data.

    Fluorescence escape uses the constants from ``resp_calc.pro`` for Ge, Si, NaI, CsI,
    CdTe and SXS (`roentgen.response.fluorescence.SUPPORTED_DETECTORS`) with ``database="mcmaster"``,
    and otherwise a generic model using the database's own K-shell data.

    Parameters
    ----------
    response : `~roentgen.absorption.material.Response`
        Supplies the the detector (``response.detector``) and window/filter
        stack (``response.optical_path``).
    nflux : `int`
        Number of input photon energy bins (log-spaced from ``elo`` to
        ``ehi``), unless ``edges_in`` is given.
    elo, ehi : `astropy.units.Quantity`
        Lower/upper energy limits of the input photon grid.
    fwhm : callable, optional
        ``fwhm(energy) -> fwhm``, the detector's energy resolution as a
        function of energy, taking and returning `astropy.units.Quantity`.
        Required unless ``nosigma=True``.
    eout : `astropy.units.Quantity`, optional
        Output (PHA channel) bin edges. Defaults to the input photon edges
        (or a linear grid if ``linearpha``).
    edges_in, edges_out : `astropy.units.Quantity`, optional
        Explicit input/output bin edges, overiding ``nflux``/``eout``.
    theta : `astropy.units.Quantity`, optional
        Angle of incidence from the detector normal. Default 0 deg.
    area : `astropy.units.Quantity`, optional
        Detector geometric area. Default 1 cm2.
    nosigma : `bool`, optional
        If `True`, skip resolution broadening (``pulse_height_matrix`` and
        ``smatrix`` on the result will be `None`).
    linearpha : `bool`, optional
        If `True` and ``eout`` isn't given, use a a linear (rather than log)
        output energy grid.
    scattering_function : `bool`, optional
        If `True`, include the incoherent scattering function S(q,Z) in the
        Compton continuum shape (see `roentgen.response.compton`), otherwise
        plain Klein-Nishina as in ``resp_calc.pro``.
    ssw_compatible : `bool`, optional
        Use the legacy Compton, fluorescence and peak redistribution
        calculations from ``resp_calc.pro``. The default (`False`) uses
        the corrected calculations. See :ref:`response-ssw-compatibility`
        for differences and the limits of IDL agreement.

    Returns
    -------
    `ResponseMatrix`
        ``eloss_matrix`` and ``pulse_height_matrix`` are in ct cm2 / ph and
        ``smatrix`` in ct cm2 / (ph keV), as in ``resp_calc.pro``. They include
        the detector ``area`` but not the input bin widths, so
        ``pulse_height_matrix @ (flux * np.diff(ein) * exposure)`` is the counts
        per output bin for a photon flux density ``flux`` in ph / (keV s cm2)
        at the detector and an ``exposure`` time (and ``smatrix @ ...`` the
        counts per output keV). ``efficiency`` and ``pulse_shape`` are
        dimensionless.

    Raises
    ------
    NotImplementedError
        If the detector's database does not provide photoelectric and Compton coefficients.
    ValueError
        If broadening is requested without ``fwhm``, or if both
        ``scattering_function`` and ``ssw_compatible`` are enabled.
    """
    if scattering_function and ssw_compatible:
        raise ValueError("scattering_function=True is incompatible with ssw_compatible=True")

    detector = response.detector
    optical_path = response.optical_path
    cos_theta = np.cos(theta.to_value(u.rad))

    elo_kev = elo.to_value(u.keV)
    ehi_kev = ehi.to_value(u.keV)

    if edges_in is not None:
        ein_edges = _edges_kev(edges_in)
    else:
        ein_edges = np.exp(np.arange(nflux + 1) * np.log(ehi_kev / elo_kev) / nflux) * elo_kev

    ein_bins = edge_products(ein_edges)
    ein_center = ein_bins.mean
    nflux = ein_bins.width.size

    if edges_out is not None:
        eout_edges = _edges_kev(edges_out)
    elif eout is not None:
        eout_edges = _edges_kev(eout)
    elif linearpha:
        eout_edges = np.arange(nflux + 1) * (ehi_kev - elo_kev) / nflux + elo_kev
    else:
        eout_edges = ein_edges

    eout_bins = edge_products(eout_edges)
    eout_center, eout_width = eout_bins.mean, eout_bins.width
    n_output_bins = eout_width.size
    eloss_matrix = np.zeros((n_output_bins, nflux))
    if not nosigma and fwhm is None:
        raise ValueError("fwhm must be given unless nosigma=True")
    broadened = None if nosigma or ssw_compatible else np.zeros_like(eloss_matrix)

    ein_center_quantity = u.Quantity(ein_center, u.keV)
    photoelectric_coefficient = detector.photoelectric_linear_attenuation_coefficient(
        ein_center_quantity
    ).to_value(1 / u.cm)
    compton_coefficient = detector.compton_linear_attenuation_coefficient(
        ein_center_quantity
    ).to_value(1 / u.cm)
    total_coefficient = photoelectric_coefficient + compton_coefficient
    pair_coefficient = np.zeros_like(total_coefficient)
    database = detector._database
    if database.name == "xcom" and not ssw_compatible:

        def mixture(component):
            mass = sum(
                fraction * component(symbol, ein_center_quantity)
                for symbol, fraction in zip(detector.list_symbols, detector.fractional_masses)
            )
            return (mass * detector.density).to_value(1 / u.cm)

        # Rayleigh removes the photon from the primary beam without a pulse.
        pair_coefficient = mixture(database.pair)
        total_coefficient += mixture(database.rayleigh) + pair_coefficient
    detector_thickness_cm = detector.thickness.to_value(u.cm)
    # resp_calc.pro caps the optical depth at 40 to avoid float32 overflow, which makes no
    # difference in double precision: exp(-40) is below machine epsilon
    interaction_probability = 1.0 - np.exp(-total_coefficient * detector_thickness_cm / cos_theta)
    photoelectric_probability = (
        interaction_probability * photoelectric_coefficient / total_coefficient
    )
    compton_probability = interaction_probability * compton_coefficient / total_coefficient

    # window/filter attenuation -- reuses Material/Stack.transmission() directly
    # (see module docstring for why this differs from xsec.pro's 'AB' type)
    window_transmission = optical_path.transmission(ein_center_quantity) ** (1.0 / cos_theta)
    if not ssw_compatible:
        # photons stopped by a window never reach the detector to Compton scatter, resp_calc.pro
        # applies the windows to the photopeak only
        compton_probability = compton_probability * window_transmission

    fluorescence_probability, fluorescence_energy = fluorescence_escape(
        ein_center_quantity, detector, theta=theta, ssw_compatible=ssw_compatible
    )
    fluorescence_energy = fluorescence_energy.to_value(u.keV)
    n_fluorescence_lines = fluorescence_energy.size
    total_fluorescence_probability = fluorescence_probability.sum(axis=1)

    efficiency = (
        (1.0 - total_fluorescence_probability) * window_transmission * photoelectric_probability
    )

    def add_peak(energy, amount, *, photopeak=False):
        if ssw_compatible:
            _deposit_ssw(eloss_matrix, eout_center, energy, amount, overwrite=photopeak)
            return
        _deposit_peaks(eloss_matrix, eout_edges, energy, amount)
        if broadened is not None:
            _broaden_peaks(broadened, eout_edges, energy, amount, fwhm)

    add_peak(ein_center, efficiency, photopeak=True)
    for line in range(n_fluorescence_lines):
        escape_energy = ein_center - fluorescence_energy[line]
        escape_contribution = (
            fluorescence_probability[:, line] * efficiency / (1.0 - total_fluorescence_probability)
        )
        add_peak(escape_energy, escape_contribution)

    # Add pair events after fluorescence so K escape applies only to photoabsorption.
    active = np.flatnonzero((pair_coefficient > 0) & (interaction_probability > 0))
    if active.size:
        depth = total_coefficient[active] * detector_thickness_cm / cos_theta
        single, double = _pair_escape(detector, depth)
        pairs = (
            window_transmission * interaction_probability * pair_coefficient / total_coefficient
        )[active]
        full = pairs * np.maximum(1 - single - double, 0)
        efficiency[active] += full
        for loss, amount in ((0, full), (511, pairs * single), (1022, pairs * double)):
            contribution = np.zeros_like(ein_center)
            contribution[active] = amount
            add_peak(ein_center - loss, contribution)

    # Compton-scatter continuum
    # number of atoms per gram of each element, the weights S(q,Z) is averaged with
    elements = None
    if scattering_function:
        zs = [int(get_atomic_number(symbol)) for symbol in detector.list_symbols]
        elements = {
            z: fraction / roentgen.elements.loc[z]["atomic mass"].value
            for z, fraction in zip(zs, detector.fractional_masses)
        }
    continuum = compton_scatter_matrix(
        u.Quantity(eout_edges, u.keV),
        u.Quantity(ein_edges, u.keV),
        compton_probability,
        ssw_compatible=ssw_compatible,
        elements=elements,
    )

    eloss_matrix += continuum

    # projected detector area, converting photons per cm2 to counts
    drm_scale = area.to(u.cm**2) * cos_theta * u.ct / u.photon
    pulse_height_matrix = smatrix = pulse_shape = None
    if not nosigma:
        pulse_shape = pulse_spread_matrix(u.Quantity(eout_edges, u.keV), fwhm)
        if ssw_compatible:
            pulse_height_matrix = (pulse_shape @ eloss_matrix) * drm_scale
        else:
            pulse_height_matrix = (broadened + pulse_shape @ continuum) * drm_scale
        smatrix = pulse_height_matrix / u.Quantity(eout_width, u.keV)[:, None]

    eloss_matrix = eloss_matrix * drm_scale

    return ResponseMatrix(
        ein=u.Quantity(ein_edges, u.keV),
        eout=u.Quantity(eout_edges, u.keV),
        eloss_matrix=eloss_matrix,
        pulse_height_matrix=pulse_height_matrix,
        smatrix=smatrix,
        efficiency=efficiency,
        pulse_shape=pulse_shape,
    )
