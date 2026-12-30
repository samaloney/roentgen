"""
K-shell x-ray fluorescence escape from a detector.

McMaster detectors made of Ge, Si, NaI, CsI, CdTe or SXS use
line energies, fluorescence yields and branching ratios from SSW's
``fluorescence.pro``. By default, each element's photoelectric coefficient
is weighted by its mass fraction in the detector. The same composition
determines the emitting element's share of photoabsorption and the ratio
of incident to escape-line attenuation.

By default, McMaster and XCOM fluorescence starts at the same photoelectric
edge used for the jump ratio. The optional backends supply their own edges.
With ``ssw_compatible=True``, retain the original detector thresholds or the
generic line-list thresholds and use the original fixed mixture weights,
including the different CdTe weights for branching, attenuation and
the shared CsI weight for escape-line attenuation.

Those constants are McMaster-based, so they are only used for a detector built
with ``database="mcmaster"``. Any other detector (including those six elements with
another database) uses a generic model built from the same formula: for each
element, the K lines (energies and relative intensities) share the K-shell
fluorescence yield ω_K(Z) and are weighted by that element's share of the
photoelectric absorption at the incident energy. The K-shell data (K edge, ω_K, lines)
comes from the detector's own cross-section database
(`~roentgen.absorption.cross_section_database.CrossSectionDatabase.k_shell`), so all of a
`~roentgen.absorption.material.Material`'s numbers have one source. Databases without
K-shell data of their own use roentgen's bundled data, ω_K from the semiempirical fit of
Bambynek et al. [1]_ and the lines in `roentgen.lines`. The generic model retains lines at or above
1 keV for McMaster and XCOM and 0.1 keV for xraylib and xraydb. Omitted
lines do not transfer their branching fractions to the retained lines.
xraydb warns that its attenuation data below 0.8 keV are unreliable.

Only photoabsorption in the K shell can lead to K fluorescence, so (unless
``ssw_compatible``) each element's share is multiplied by its K-shell fraction
1 - 1/J above the K edge, J the database's K edge jump ratio
(`~roentgen.absorption.cross_section_database.CrossSectionDatabase.k_jump_ratio`: tabulated
by xraylib and xraydb, otherwise measured across the edge of the database's own
photoelectric cross-section). ``fluorescence.pro`` omits it, so its escape is
about 1/0.84 too high for Cd and Te.

.. [1] Bambynek et al., Rev. Mod. Phys. 44, 716 (1972).
"""

import numpy as np

import astropy.units as u

__all__ = ["SUPPORTED_DETECTORS", "fluorescence_escape"]

#: Hard coded detector support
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
    return escape_probability, u.Quantity(escape_line_energy, u.keV)


def _ge(energy_kev, theta_deg, photoelectric, ssw_compatible, k_edge_energy):
    incident_weighted_pe = photoelectric("Ge", energy_kev)
    escape_line_energy = [9.87, 10.98]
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


def _si(energy_kev, theta_deg, photoelectric, ssw_compatible, k_edge_energy):
    incident_weighted_pe = photoelectric("Si", energy_kev)
    escape_line_energy = [1.839 - 0.118]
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


def _nai(energy_kev, theta_deg, photoelectric, ssw_compatible, k_edge_energy):
    pe_na = photoelectric("Na", energy_kev, 23.0)
    pe_i = photoelectric("I", energy_kev, 126.9)
    incident_weighted_pe = pe_na + pe_i
    iodine_fraction = pe_i / incident_weighted_pe

    escape_line_energy = [29.0]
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


def _csi(energy_kev, theta_deg, photoelectric, ssw_compatible, k_edge_energy):
    pe_cs = photoelectric("Cs", energy_kev, 132.9)
    pe_i = photoelectric("I", energy_kev, 126.9)
    incident_weighted_pe = pe_cs + pe_i
    cesium_fraction = pe_cs / incident_weighted_pe
    iodine_fraction = pe_i / incident_weighted_pe

    escape_line_energy = [30.2, 29.0]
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


def _cdte(energy_kev, theta_deg, photoelectric, ssw_compatible, k_edge_energy):
    # NOTE: fluorescence.pro's CdTe branch broadcasts mu0/mu1 to (num, 8)
    # arrays and then indexes them in the shared kp loop with a bare scalar
    # `mu0[i]`.
    #
    # So for num > 1 input
    # energies (i.e. any real resp_calc.pro call, which always has more than
    # one photon energy bin) most of the 8 escape lines get normalised
    # against the wrong K-line's mu0. This is a latent bug in the reference
    # implementation. This port implements the clearly-intended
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


def _sxs(energy_kev, theta_deg, photoelectric, ssw_compatible, k_edge_energy):
    pe_xe = photoelectric("Xe", energy_kev, 0.9, 131.3)
    pe_c = photoelectric("C", energy_kev, 0.1, 12.0)
    pe_o = photoelectric("O", energy_kev, 0.1, 32.0)
    incident_weighted_pe = pe_xe + pe_c + pe_o
    xenon_fraction = pe_xe / incident_weighted_pe

    escape_line_energy = [29.6]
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


# Original fluorescence.pro thresholds in keV, used only in compatibility mode.
_SSW_K_EDGES = {
    "Ge": 11.1,
    "Si": 1.839,
    "I": 33.2,
    "Cs": 36.0,
    "Cd": 26.711,
    "Te": 31.813,
    "Xe": 34.58,
}

# element of each escape line of the fluorescence.pro blocks above
_LINE_ELEMENTS = {
    "Ge": ["Ge", "Ge"],
    "Si": ["Si"],
    "NaI": ["I"],
    "CsI": ["Cs", "I"],
    "CdTe": ["Cd"] * 4 + ["Te"] * 4,
    "SXS": ["Xe"],
}


def _k_shell(database, symbol):
    """Return the K edge, yield and retained lines with their original branching fractions."""
    k_edge, k_yield, energies, intensity = database.k_shell(symbol)
    cutoff = database.min_line_energy
    if not np.isfinite(k_edge) or k_edge <= 0 * u.keV or not 0 <= k_yield <= 1:
        raise ValueError(f"Invalid K edge or yield for {symbol} in {database.name}.")
    if not np.all(np.isfinite(energies)) or np.any(energies <= 0 * u.keV):
        raise ValueError(f"Invalid K fluorescence energies for {symbol} in {database.name}.")
    if not energies.size and not intensity.size:
        if k_edge > cutoff and k_yield > 0:
            raise ValueError(f"No K fluorescence line data for {symbol} in {database.name}.")
        return k_edge.to_value(u.keV), k_yield, np.empty(0), np.empty(0)

    total = intensity.sum()
    if (
        intensity.shape != energies.shape
        or not np.all(np.isfinite(intensity))
        or np.any(intensity < 0)
        or total <= 0
    ):
        raise ValueError(f"Invalid K fluorescence intensities for {symbol} in {database.name}.")
    branching = intensity / total
    keep = energies >= cutoff
    return k_edge.to_value(u.keV), k_yield, energies[keep].to_value(u.keV), branching[keep]


def _generic(energy_kev, detector, theta_deg, ssw_compatible):
    """Same model as the detector specific blocks, from `roentgen.lines` data."""
    energy = u.Quantity(energy_kev, u.keV)

    incident_pe = detector.photoelectric_mass_attenuation_coefficient(energy).to_value("cm2/g")

    line_energy, k_edge_energy, yield_weight = [], [], []
    for symbol, mass_fraction in zip(detector.list_symbols, detector.fractional_masses):
        # H and He have no occupied outer shell to fill a K vacancy.
        if mass_fraction == 0 or symbol in ("H", "He"):
            continue
        k_edge, k_yield, energies, branching = _k_shell(detector._database, symbol)
        if energies.size == 0:
            continue
        element_pe = detector._database.photoelectric(symbol, energy).to_value("cm2/g")
        element_share = element_pe * mass_fraction / incident_pe
        if not ssw_compatible:
            k_edge = detector._database._k_edge_kev(symbol, k_edge)
            element_share = element_share * (1 - 1 / detector._database.k_jump_ratio(symbol))
        for line, branch in zip(energies, branching):
            line_energy.append(line)
            k_edge_energy.append(k_edge)
            yield_weight.append(k_yield * branch * element_share)
    if not line_energy:
        return np.zeros((energy_kev.size, 0)), u.Quantity([], u.keV)

    escape_weighted_pe = detector.photoelectric_mass_attenuation_coefficient(
        u.Quantity(line_energy, u.keV)
    ).to_value("cm2/g")
    return _finalise(
        energy_kev,
        incident_pe,
        escape_weighted_pe,
        np.stack(yield_weight, axis=1),
        k_edge_energy,
        line_energy,
        theta_deg,
        ssw_compatible,
    )


def fluorescence_escape(energy, detector, theta=0 * u.deg, ssw_compatible=False):
    """
    K-shell fluorescence escape probabilities and energies for a detector.

    Parameters
    ----------
    energy : `astropy.units.Quantity`
        Incident photon energy.
    detector : `~roentgen.absorption.material.Material`
        The detector material, built with a database that provides the
        photoelectric component. Ge, Si, NaI, CsI, CdTe and SXS ({Xe, C, O})
        built with ``database="mcmaster"`` use the constants ported from
        ``fluorescence.pro``, anything else the generic model described in the
        module docstring, with K-shell data from the detector's database.
    theta : `astropy.units.Quantity`, optional
        Angle of incidence from the detector normal. Default 0 deg.
    ssw_compatible : `bool`, optional
        Omit the K-shell fraction 1 - 1/J, use the original SSW logarithm and, for the six McMaster detector
        types, the fixed SSW mixture weights. The generic model always
        uses the detector mass fractions. Default is `False`.

    Returns
    -------
    escape_probability : `numpy.ndarray`
        ``(n_energy, n_lines)`` probability of fluorescence escape at each
        line, per incident photon.
    escape_line_energy : `astropy.units.Quantity`
        Escape line energies. When the generic model has no lines within
        the backend energy range, this array is empty and the the probability
        array has shape ``(n_energy, 0)``.

    Raises
    ------
    ValueError
        If a contributing element lacks line data for a K edge above the
        cutoff, or if its K-shell data are invalid.
    """
    theta_deg = theta.to_value(u.deg)
    energy_kev = np.atleast_1d(energy.to_value(u.keV)).astype(float)
    masses = {
        symbol.capitalize(): fraction
        for symbol, fraction in zip(detector.list_symbols, detector.fractional_masses)
    }
    name = SUPPORTED_DETECTORS.get(frozenset(masses))
    if name is None or detector._database.name != "mcmaster":
        return _generic(energy_kev, detector, theta_deg, ssw_compatible)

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

    line_elements = _LINE_ELEMENTS[name]
    if ssw_compatible:
        edges = _SSW_K_EDGES
    else:
        # Lines from the same emitter share a threshold and K-shell fraction.
        emitters = dict.fromkeys(line_elements)
        edges = {
            element: detector._database._k_edge_kev(element, _SSW_K_EDGES[element])
            for element in emitters
        }
        fractions = {
            element: 1 - 1 / detector._database.k_jump_ratio(element) for element in emitters
        }
    thresholds = [edges[element] for element in line_elements]
    escape_probability, escape_line_energy = _DISPATCH[name](
        energy_kev, theta_deg, photoelectric, ssw_compatible, thresholds
    )
    if not ssw_compatible:
        # escape is linear in each line's yield weight
        escape_probability = escape_probability * [fractions[element] for element in line_elements]
    return escape_probability, escape_line_energy
