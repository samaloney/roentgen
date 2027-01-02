"""
K-shell x-ray fluorescence escape from a detector.

The six supported detector types (Ge, Si, NaI, CsI, CdTe and SXS) uses
line energies, fluorescence yields and branching ratios from SSW's
``fluorescence.pro``. By default, each element's photoelectric coefficient
is weight by its mass fraction in the detector. The same composition
determines the emitting element's share of photoabsorption and the the ratio
of incident to escape-line attenuation.

With ``ssw_compatible=True``, use the original fixed mixture weights,
including the different CdTe weights for branching, attenuation and
the shared CsI weight for escape-line attenuation.

.. todo::
    Given ``roengen``'s additional line support `roentgen.lines`
    (emission_lines.csv has energy + relative intensity per transition, e.g.
    Kα1,2 vs Kβ) and K-edge energies already in electron_binding_energies.csv
    The one missing piece is the absolute K-shell fluorescence yield w_K(Z)
    (probability of X-ray emission vs. Auger electron) but could use
    semi-empirical formula (Bambynek/Krause-type fit) that covers Z≈5–100
    without needing a new bundled table the fluorescence code could be expanded
    to support more elements over a wider energy range.
"""

import numpy as np

import astropy.units as u

__all__ = ["SUPPORTED_DETECTORS", "fluorescence_escape"]

SUPPORTED_DETECTORS = {
    frozenset({"Ge"}): "Ge",
    frozenset({"Si"}): "Si",
    frozenset({"Na", "I"}): "NaI",
    frozenset({"Cs", "I"}): "CsI",
    frozenset({"Cd", "Te"}): "CdTe",
    frozenset({"Xe", "C", "O"}): "SXS",
}


def _escape_factor(ratio):
    r"""Calculate the attenuation factor for fluorescence escape.

    Parameters
    ----------
    ratio : `numpy.ndarray`
        Nonnegative, dimension ratios of the photoelectric attenuation
        coefficient at each incident energy to the escape line
        energy, divided by the cosine of the incidence angle.

    Returns
    -------
    factor : `numpy.ndarray`
        Dimensionless values of :math:`1 - \ln(1 + r) / r` with the same
        shape as ``ratio``. The limiting value at :math:`r = 0` is zero.

    Notes
    -----
    For :math:`r < 10^{-4}`, use the Taylor expansion to avoid cancellation
    when subtracting two nearly equal numbers and division by zero at the
    origin.

    .. math::

        1 - \frac{\ln(1 + r)}{r}
        = \frac{r}{2} - \frac{r^2}{3} + \frac{r^3}{4} + O(r^4).

    For larger ratios, evaluate the logarithm with `numpy.log1p`.
    """
    small = ratio < 1e-4
    factor = np.empty_like(ratio, dtype=float)
    # The series also gives the limiting value at r = 0.
    r = ratio[small]
    factor[small] = r * (0.5 - r * (1 / 3 - r / 4))
    r = ratio[~small]
    factor[~small] = 1.0 - np.log1p(r) / r
    return factor


def _finalise(
    energy_kev,
    incident_weighted_pe,
    escape_weighted_pe,
    yield_weight,
    k_edge_energy,
    escape_line_energy,
    theta_deg,
    ssw_compatible,
):
    """Shared tail of fluorescence.pro: build escape_probability[num, n_lines]
    from the per-line total-interaction ratio and yield weight, zeroing lines
    below their K edge."""
    cos_theta = np.cos(np.radians(theta_deg))
    n_escape_lines = len(escape_line_energy)
    escape_probability = np.zeros((energy_kev.size, n_escape_lines))
    for line in range(n_escape_lines):
        ratio = (incident_weighted_pe / cos_theta) / escape_weighted_pe[line]
        if ssw_compatible:
            factor = 1.0 - (1.0 / ratio) * np.log(1.0 + ratio)
        else:
            factor = _escape_factor(ratio)
        escape_probability[:, line] = yield_weight[:, line] / 2.0 * factor
        escape_probability[energy_kev < k_edge_energy[line], line] = 0.0
    return escape_probability, np.asarray(escape_line_energy, dtype=float)


def _ge(energy_kev, theta_deg, photoelectric, ssw_compatible):
    incident_weighted_pe = photoelectric("Ge", energy_kev)
    escape_line_energy = [9.87, 10.98]
    k_edge_energy = [11.1, 11.1]
    escape_weighted_pe = photoelectric("Ge", escape_line_energy)
    yield_weight = np.tile([0.471, 0.0691], (energy_kev.size, 1))
    return _finalise(
        energy_kev,
        incident_weighted_pe,
        escape_weighted_pe,
        yield_weight,
        k_edge_energy,
        escape_line_energy,
        theta_deg,
        ssw_compatible,
    )


def _si(energy_kev, theta_deg, photoelectric, ssw_compatible):
    incident_weighted_pe = photoelectric("Si", energy_kev)
    escape_line_energy = [1.839 - 0.118]
    k_edge_energy = [1.839]
    escape_weighted_pe = photoelectric("Si", escape_line_energy)
    yield_weight = np.tile([0.03], (energy_kev.size, 1))
    return _finalise(
        energy_kev,
        incident_weighted_pe,
        escape_weighted_pe,
        yield_weight,
        k_edge_energy,
        escape_line_energy,
        theta_deg,
        ssw_compatible,
    )


def _nai(energy_kev, theta_deg, photoelectric, ssw_compatible):
    pe_na = photoelectric("Na", energy_kev, 23.0)
    pe_i = photoelectric("I", energy_kev, 126.9)
    incident_weighted_pe = pe_na + pe_i
    iodine_fraction = pe_i / incident_weighted_pe

    escape_line_energy = [29.0]
    k_edge_energy = [33.2]
    escape_weighted_pe = [
        photoelectric("Na", escape_line_energy, 23.0)[0]
        + photoelectric("I", escape_line_energy, 126.9)[0]
    ]

    yield_weight = (0.882 * iodine_fraction)[:, None]
    return _finalise(
        energy_kev,
        incident_weighted_pe,
        escape_weighted_pe,
        yield_weight,
        k_edge_energy,
        escape_line_energy,
        theta_deg,
        ssw_compatible,
    )


def _csi(energy_kev, theta_deg, photoelectric, ssw_compatible):
    pe_cs = photoelectric("Cs", energy_kev, 132.9)
    pe_i = photoelectric("I", energy_kev, 126.9)
    incident_weighted_pe = pe_cs + pe_i
    cesium_fraction = pe_cs / incident_weighted_pe
    iodine_fraction = pe_i / incident_weighted_pe

    escape_line_energy = [30.2, 29.0]
    k_edge_energy = [36.0, 33.2]
    escape_cs = photoelectric("Cs", escape_line_energy)
    escape_i = photoelectric("I", escape_line_energy)
    escape_weighted_pe = escape_cs + escape_i
    if ssw_compatible:
        # SSW applies the Cs weight to both terms after adding them.
        escape_weighted_pe *= 132.9

    yield_weight = np.stack([0.90 * cesium_fraction, 0.882 * iodine_fraction], axis=1)
    return _finalise(
        energy_kev,
        incident_weighted_pe,
        escape_weighted_pe,
        yield_weight,
        k_edge_energy,
        escape_line_energy,
        theta_deg,
        ssw_compatible,
    )


def _cdte(energy_kev, theta_deg, photoelectric, ssw_compatible):
    # NOTE: fluorescence.pro's CdTe branch broadcasts mu0/mu1 to (num, 8)
    # arrays and then indexes them in the shared kp loop with a bare scalar
    # `mu0[i]`.
    #
    # So for num > 1 input
    # energies (i.e. any real resp_calc.pro call, which always has more than
    # one photon energy bin) most of the 8 escape lines get normalised
    # against the wrong K-line's mu0. This is a latent bug in the reference
    # implementation. Thi s port implements the clearly-intended
    # per-line indexing instead , so CdTe fluorescence here will disagree with real
    # resp_calc.pro output whenever more than one photon energy is used.

    # Only SSW uses separate weights for branching and attenuation.
    pe_cd_local = photoelectric("Cd", energy_kev, 186.6)
    pe_te_local = photoelectric("Te", energy_kev, 211.9)
    local_total = pe_cd_local + pe_te_local
    cadmium_fraction = pe_cd_local / local_total
    tellurium_fraction = pe_te_local / local_total

    cd_line_weights = np.array([53.2, 100.0, 27.3, 5.3])
    cd_line_weights = 0.84 * cd_line_weights / cd_line_weights.sum()
    te_line_weights = np.array([53.7, 100.0, 28.2, 5.8])
    te_line_weights = 0.875 * te_line_weights / te_line_weights.sum()

    escape_line_energy = [22.9841, 23.1736, 26.09, 26.684, 27.2, 27.47, 31.0, 31.7]
    k_edge_energy = [26.711] * 4 + [31.813] * 4

    def cdte_mixture_pe(x):
        return photoelectric("Cd", x, 112.4) + photoelectric("Te", x, 127.6)

    incident_weighted_pe = cdte_mixture_pe(energy_kev) if ssw_compatible else local_total
    escape_weighted_pe = cdte_mixture_pe(escape_line_energy)

    yield_weight = np.tile(np.concatenate([cd_line_weights, te_line_weights]), (energy_kev.size, 1))
    yield_weight[:, 0:4] *= cadmium_fraction[:, None]
    yield_weight[:, 4:8] *= tellurium_fraction[:, None]
    return _finalise(
        energy_kev,
        incident_weighted_pe,
        escape_weighted_pe,
        yield_weight,
        k_edge_energy,
        escape_line_energy,
        theta_deg,
        ssw_compatible,
    )


def _sxs(energy_kev, theta_deg, photoelectric, ssw_compatible):
    pe_xe = photoelectric("Xe", energy_kev, 0.9, 131.3)
    pe_c = photoelectric("C", energy_kev, 0.1, 12.0)
    pe_o = photoelectric("O", energy_kev, 0.1, 32.0)
    incident_weighted_pe = pe_xe + pe_c + pe_o
    xenon_fraction = pe_xe / incident_weighted_pe

    escape_line_energy = [29.6]
    k_edge_energy = [34.58]
    escape_weighted_pe = [
        photoelectric("Xe", escape_line_energy, 0.9, 131.3)[0]
        + photoelectric("C", escape_line_energy, 0.1, 12.0)[0]
        + photoelectric("O", escape_line_energy, 0.1, 32.0)[0]
    ]

    yield_weight = (0.90 * xenon_fraction)[:, None]
    return _finalise(
        energy_kev,
        incident_weighted_pe,
        escape_weighted_pe,
        yield_weight,
        k_edge_energy,
        escape_line_energy,
        theta_deg,
        ssw_compatible,
    )


_DISPATCH = {
    "Ge": _ge,
    "Si": _si,
    "NaI": _nai,
    "CsI": _csi,
    "CdTe": _cdte,
    "SXS": _sxs,
}


def fluorescence_escape(energy, detector, theta=0 * u.deg, ssw_compatible=False):
    """
    K-shell fluorescence escape probabilities and energies for a detector.

    Parameters
    ----------
    energy : `astropy.units.Quantity`
        Incident photon energy.
    detector : `~roentgen.absorption.material.Material`
        The detector material. Must be a single element or a dict-of-elements
        `Material` matching one of `SUPPORTED_DETECTORS` (Ge, Si, NaI
        i.e. {Na, I}, CsI i.e. {Cs, I}, CdTe i.e. {Cd, Te}, or SXS i.e.
        {Xe, C, O}) — the same fixed set the reference implementation
        supports, since fluorescence yield data isn't tabulated elsewhere. The
        detector's database supplies the photoelectric coefficients, weighted
        by the detector's normalised mass fractions.
    theta : `astropy.units.Quantity`, optional
        Angle of incidence from the detector normal. Default 0 deg.
    ssw_compatible : `bool`, optional
        Use the fixed mixture weights and logarithm from ``fluorescence.pro``.
        The latter can lose precision at small attenuation ratios. Default is `False`.

    Returns
    -------
    escape_probability : `numpy.ndarray`
        ``(n_energy, n_lines)`` probability of fluorescence escape at each
        line, per incident photon.
    escape_line_energy : `astropy.units.Quantity`
        Escape line energies.
    """
    masses = {
        symbol.capitalize(): fraction
        for symbol, fraction in zip(detector.list_symbols, detector.fractional_masses)
    }
    symbols = frozenset(masses)
    name = SUPPORTED_DETECTORS.get(symbols)
    if name is None:
        supported = ", ".join(sorted(SUPPORTED_DETECTORS.values()))
        raise ValueError(
            f"No fluorescence escape data for detector material "
            f"{sorted(symbols)}. Supported: {supported}."
        )
    theta_deg = theta.to_value(u.deg)
    energy_kev = np.atleast_1d(energy.to_value(u.keV)).astype(float)

    def photoelectric(element, energy_kev, *ssw_weights):
        """Weight each coefficient by the detector composition or the original SSW factors."""
        energy = u.Quantity(energy_kev, u.keV)
        pe = detector._database.photoelectric(element, energy).to_value("cm2/g")
        if not ssw_compatible:
            return pe * masses[element]
        # Preserve the order of multiplication in the SXS formula.
        for weight in ssw_weights:
            pe = pe * weight
        return pe

    escape_probability, escape_line_energy = _DISPATCH[name](
        energy_kev, theta_deg, photoelectric, ssw_compatible
    )
    return escape_probability, u.Quantity(escape_line_energy, u.keV)
