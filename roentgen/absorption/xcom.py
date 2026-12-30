"""
NIST XCOM photon cross-sections.

Current NIST data (unlike the McMaster et al. 1969/1970 coefficients in
`roentgen.absorption.mcmaster`), valid over a much wider energy range
(1 keV to 100 GeV) and additionally separating out coherent
(Rayleigh) scattering, incoherent (Compton) scattering, photoelectric
absorption, and nuclear/electron-field pair production.

The default XCOM detector response treats coherent scattering as a
zero-deposit loss and includes pair production with annihilation escape.

Source: SSW's ``$SSW/packages/xray/dbase/xcom.fits`` (see
:download:`scripts/extract_xcom.py <../../scripts/extract_xcom.py>`), the
same data ``xsec.pro``'s ``use_xcom`` path reads via its own ``xcom`` IDL object.
Covers z=1-92 except z=91, for which SSW's own bundled data has no table
either (see `MISSING_ELEMENTS`).

Per-element tables are log/log interpolated (same convention as
`~roentgen.absorption.material.MassAttenuationCoefficient`): out-of-range
energies raise `ValueError` naturally from the interpolator, using each
element's own tabulated range rather than one shared cutoff.
"""

import numpy as np
from scipy import interpolate

import astropy.units as u
from astropy.io import ascii
from astropy.table import QTable

import roentgen
from roentgen.util import get_atomic_number

__all__ = [
    "MISSING_ELEMENTS",
    "photoelectric_mass_attenuation",
    "coherent_mass_attenuation",
    "incoherent_mass_attenuation",
    "pair_mass_attenuation",
    "total_mass_attenuation",
]

_xcom_directory = roentgen._data_directory / "xcom"

MISSING_ELEMENTS = sorted(
    set(range(1, 95)) - {int(p.stem[1:]) for p in _xcom_directory.glob("z*.csv")}
)

_COMPONENT_COLUMNS = ("coherent", "incoherent", "photoelectric", "total_with_coherent")


class _XCOMTable:
    """
    Per-element XCOM cross-section components, log/log interpolated.
    """

    def __init__(self, z):
        path = _xcom_directory / f"z{z:02d}.csv"
        if not path.exists():
            raise ValueError(f"No XCOM data for z={z}. Missing elements (z): {MISSING_ELEMENTS}.")
        table = QTable(ascii.read(path, format="csv", comment="#"))
        energy = np.asarray(table["energy_kev"], dtype=float)

        # Repeated energies mark absorption edges. Keep the first and last
        # rows for the two sides of the edge, including runs of three rows.
        _, first, counts = np.unique(energy, return_index=True, return_counts=True)
        last = first + counts - 1
        keep = np.union1d(first, last)

        # The K edge is the highest-energy upward discontinuity. Some repeated
        # grid points differ only by roundoff.
        pe = np.asarray(table["photoelectric"], dtype=float)
        jumps = pe[last] / pe[first]
        edges = np.flatnonzero((energy[first] > 1.0) & (jumps > 1) & ~np.isclose(jumps, 1))
        self.k_edge_kev = energy[first[edges[-1]]] if edges.size else None
        self.k_jump_ratio = jumps[edges[-1]] if edges.size else None

        # remove repeated values and replace with the cloest but different number
        # could use a simalr appraoch in MassAttenuationCoefficient
        log_energy = np.log10(energy)
        lower_side = first[counts > 1]
        log_energy[lower_side] = np.nextafter(log_energy[lower_side], -np.inf)
        log_energy = log_energy[keep]

        self._interp = {
            column: interpolate.interp1d(
                log_energy,
                np.log10(np.asarray(table[column], dtype=float)[keep]),
                bounds_error=True,
                assume_sorted=True,
            )
            for column in _COMPONENT_COLUMNS
        }

        # Factor out the cubic threshold dependence before log interpolation.
        # Below the first positive sample hold only the reduced coefficient fixed.
        self._pairs = {}
        for name, threshold in (("pair_nuclear", 1022.0), ("pair_electron", 2044.0)):
            values = np.asarray(table[name], dtype=float)[keep]
            positive = (energy[keep] > threshold) & (values > 0)
            scale = (1 - threshold / energy[keep][positive]) ** 3
            self._pairs[threshold] = log_energy[positive], np.log10(values[positive] / scale)

    def evaluate(self, column, energy_kev):
        if column == "pair":
            # Use the same bounds check as the other components.
            self._interp["total_with_coherent"](np.log10(energy_kev))
            return sum(
                np.maximum(0, 1 - threshold / energy_kev) ** 3
                * 10 ** np.interp(np.log10(energy_kev), grid, reduced)
                for threshold, (grid, reduced) in self._pairs.items()
            )
        return 10 ** self._interp[column](np.log10(energy_kev))


_CACHE = {}


def _get_table(z):
    table = _CACHE.get(z)
    if table is None:
        table = _CACHE[z] = _XCOMTable(z)
    return table


def _resolve_z(element):
    return get_atomic_number(element) if isinstance(element, str) else int(element)


@u.quantity_input(energy=u.keV)
def _evaluate(element, energy, column):
    table = _get_table(_resolve_z(element))
    scalar_input = energy.isscalar
    energy_kev = np.atleast_1d(energy.to_value(u.keV)).astype(float)
    result = table.evaluate(column, energy_kev)
    result = result[0] if scalar_input else result
    return u.Quantity(result, "cm2/g")


def photoelectric_mass_attenuation(element, energy):
    """
    The photoelectric mass attenuation coefficient for a element.

    Parameters
    ----------
    element : `str` or `int`
        An element symbol, name, or atomic number.
    energy : `astropy.units.Quantity`
        Energy, valid from 1 keV to 1e8 keV for this element (out-of-range
        raises `ValueError`).

    Returns
    -------
    `astropy.units.Quantity`
        Mass attenuation coefficient in cm2/g.
    """
    return _evaluate(element, energy, "photoelectric")


def coherent_mass_attenuation(element, energy):
    """
    The coherent (Rayleigh) scattering mass attenuation coefficient for an element.

    Parameters
    ----------
    element : `str` or `int`
        An element symbol, name, or atomic number.
    energy : `astropy.units.Quantity`
        Energy, valid from 1 keV to 1e8 keV for this element (out-of-range
        raises `ValueError`).

    Returns
    -------
    `astropy.units.Quantity`
        Mass attenuation coefficient in cm2/g.
    """
    return _evaluate(element, energy, "coherent")


def incoherent_mass_attenuation(element, energy):
    """
    The incoherant (Compton) scattering mass attenuation coefficient for an element.

    Parameters
    ----------
    element : `str` or `int`
        An element symbol, name, or atomic number.
    energy : `astropy.units.Quantity`
        Energy, valid from 1 keV to 1e8 keV for this element (out-of-range
        raises `ValueError`).

    Returns
    -------
    `astropy.units.Quantity`
        Mass attenuation coefficient in cm2/g.
    """
    return _evaluate(element, energy, "incoherent")


def pair_mass_attenuation(element, energy):
    """Return the combined nuclear- and electron-field pair attenuation.

    Parameters
    ----------
    element : str or int
        Element symbol, name or atomic number.
    energy : `astropy.units.Quantity`
        Photon energies from 1 keV to 100 GeV.

    Returns
    -------
    `astropy.units.Quantity`
        Pair-production mass attenuation coefficient in cm²/g.

    Notes
    -----
    Each contribution vanishes at and below its threshold (1022 keV for
    the nuclear field and 2044 keV for the electron field). Above threshold,
    the interpolator divides out ``(1 - threshold / energy)**3``, interpolates
    the reduced coefficient in log-log space and restores the factor.
    Between threshold and the first positive sample it holds the reduced
    coefficient at that sample's value.
    """
    return _evaluate(element, energy, "pair")


def total_mass_attenuation(element, energy):
    """
    The total mass attenuation coefficient (photoelectric + coherent +
    incoherent + both pair-production channels) from the tabulated total.

    Parameters
    ----------
    element : `str` or `int`
        An element symbol, name, or atomic number.
    energy : `astropy.units.Quantity`
        Energy, valid from 1 keV to 1e8 keV for this element (out-of-range
        raises `ValueError`).

    Returns
    -------
    `astropy.units.Quantity`
        Mass attenuation coefficient in cm2/g.
    """
    return _evaluate(element, energy, "total_with_coherent")
