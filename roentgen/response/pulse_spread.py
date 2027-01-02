"""
Detector energy-resolution (Gaussian pulse-height) broardening.

Port of SSW's ``pulse_spread.pro``. IDL's ``gaussint(x)`` is the
standard normal CDF, i.e. `scipy.stats.norm.cdf`.

Unlike the IDL version, the FWHM-vs-energy relationship is passed as a
Python callable (``fwhm_func(energy) -> fwhm``, in Quantities) rather than an
IDL function-name string plus a seperate parameter vector, which is the the
more idiomatic choice in Python.
"""

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

import astropy.units as u

from roentgen.util.edges import edge_products

__all__ = ["pulse_spread_matrix"]

# FWHM -> Gaussian sigma. IDL literally divides by 2.36 (not the more precise
# 2 * sqrt(2 * ln(2)) = 2.3548...), kept as-is for numerical equivalence.
# TODO switch to more accurate value onc verified
_FWHM_TO_SIGMA = 2.36


def _resolution_sigma(energy, fwhm_func):
    """Convert the detector's energy resolution to Gaussian standard deviations.

    Parameters
    ----------
    energy : `numpy.ndarray`
        Deposited energies in keV.
    fwhm_func : callable
        Resolution model accepting an `astropy.units.Quantity` of energies
        in keV and returning the full width at half maximum as an energy
        quantity. The result may be scalar or broadcastable to ``energy.shape``.

    Returns
    -------
    sigma : `numpy.ndarray`
        Gaussian standard deviations in keV, broadcast to the shape of
        ``energy`` as a read-only view.

    Raises
    ------
    ValueError
        If the FWHM is not finite and positive at every energy.

    Notes
    -----
    Both response modes divide the FWHM by 2.36 to match the conversion
    used in SSW's ``pulse_spread.pro``.
    """
    sigma = fwhm_func(energy * u.keV).to_value(u.keV) / _FWHM_TO_SIGMA
    sigma = np.broadcast_to(sigma, energy.shape)
    invalid = ~(np.isfinite(sigma) & (sigma > 0))
    if np.any(invalid):
        raise ValueError(
            "fwhm must be finite and positive at every deposited energy, "
            f"but is not at {energy[invalid][0]:.4g} keV"
        )
    return sigma


def _broaden_peaks(matrix, edges, energy, amount, fwhm_func):
    r"""
    Add Gaussian-broadened peaks to the pulse-height matrix in place.

    Parameters
    ----------
    matrix : `numpy.ndarray`
        Dimensionless response probabilities of shape ``(n_output, n_photon)``.
        Rows represent output channels and columns represent input photon bins.
    edges : `numpy.ndarray`
        Increasing output channel edges in keV, of length ``n_output + 1``.
    energy : `numpy.ndarray`
        Deposited peak energies in keV, one per input photon bin.
    amount : `numpy.ndarray`
        Peak probabilities before broadening, one per input photon bin.
        Zero entries are skipped when evaluating the resolution model.
    fwhm_func : callable
        Resolution model evaluated at the deposited energies. It accepts
        and returns energy quantities as described in `_resolution_sigma`.

    Returns
    -------
    None
        The contributions are added directly to ``matrix``.

    Notes
    -----
    For a peak of probability :math:`p` at energy :math:`E`, the contribution
    to the channel bounded by :math:`a` and :math:`b` is

    .. math::

        p \left[\Phi\left(\frac{b-E}{\sigma(E)}\right)
        - \Phi\left(\frac{a-E}{\sigma(E)}\right)\right],

    where :math:`\Phi` is the standard normal cumulative distribution function.
    Peaks outside the grid can contribute through their tails. Probability
    outside the grid is lost without renormalizing the recorded channels.
    """
    # Skip inactive lines whose nominal deposited energy can be negative below the K edge.
    columns = np.flatnonzero(amount)
    if not columns.size:
        return
    sigma = _resolution_sigma(energy[columns], fwhm_func)
    for col, width in zip(columns, sigma):
        z = (edges - energy[col]) / width
        # Use the survival function above the peak to avoid subtracting CDFs near one.
        lower, upper = z[:-1], z[1:]
        sign = np.where(lower > 0, -1.0, 1.0)
        matrix[:, col] += amount[col] * sign * (ndtr(sign * upper) - ndtr(sign * lower))


@u.quantity_input
def pulse_spread_matrix(eout_edges: u.Quantity[u.keV], fwhm_func):
    """The Gaussian pulse-spread matrix: the probability that a photon
    depositing its energy in output bin ``i`` is measured in output bin
    ``j``, for every ``(i, j)``.

    Parameters
    ----------
    eout_edges : `astropy.units.Quantity`
        Output (PHA channel) bin edges, 1D ``(n+1,)`` or 2D ``(2, n)``.
    fwhm_func : callable
        ``fwhm_func(energy) -> fwhm``, the detector's energy resolution
        (FWHM) as a function of energy, taking and returning
        `astropy.units.Quantity`.

    Returns
    -------
    `numpy.ndarray`
        Dimensionless ``(n_output, n_output)`` pulse-spread matrix. Multiply into an
        energy-loss matrix of shape ``(n_output, n_photon)`` with ``@`` to
        apply the broadening.
    """
    eout_bins = edge_products(eout_edges.to_value(u.keV))
    eout_center = eout_bins.mean
    eout_edges_2 = eout_bins.edges_2
    n_output = eout_bins.width.size

    sigma = _resolution_sigma(eout_center, fwhm_func)

    pulse_spread = np.zeros((n_output, n_output))
    for i in range(n_output):
        z_upper = (eout_edges_2[1, :] - eout_center[i]) / sigma[i]
        z_lower = (eout_edges_2[0, :] - eout_center[i]) / sigma[i]
        pulse_spread[:, i] = norm.cdf(z_upper) - norm.cdf(z_lower)
    return pulse_spread
