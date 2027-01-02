"""
Pluggable cross-section data sources for `~roentgen.absorption.material.Material`.

Choose the database for each material with ``database``. See
:doc:`/guide/databases` for installation examples, energy ranges and
the distinction between the NIST total attenuation and XCOM tables.

The optional `xraylib <https://github.com/tschoonj/xraylib>`__ and
`xraydb <https://xraypy.github.io/XrayDB/>`__ backends supply both
component cross-sections and K-shell data. The bundled scattering
function is available independently of these optional packages.
"""

import re
from numbers import Integral

import numpy as np

import astropy.units as u

import roentgen
from roentgen.absorption import mcmaster, xcom
from roentgen.lines import lines
from roentgen.util import get_atomic_number

__all__ = [
    "CrossSectionDatabase",
    "NISTDatabase",
    "McMasterDatabase",
    "XCOMDatabase",
    "XrayLibDatabase",
    "XrayDBDatabase",
    "get_database",
]


def _atomic_number(element):
    # plain int: xraydb treats numpy integers as element names
    return int(get_atomic_number(element)) if isinstance(element, str) else int(element)


class CrossSectionDatabase:
    """Interface for a source of per-element mass attenuation coefficients.

    Every method below shares the same signature and units:

    Parameters
    ----------
    element : `str` or `int`
        An element symbol, name, or atomic number.
    energy : `astropy.units.Quantity`
        Energy at which to evaluate the coefficient. Valid range depends on
        the concrete database.

    Returns
    -------
    `astropy.units.Quantity`
        Mass attenuation coefficient, in cm2/g.
    """

    # short name used to select this database, e.g. `Material(..., database="nist")`
    name = None

    #: Lowest fluorescence line energy used for photoelectric attenuation.
    min_line_energy = 1 * u.keV

    def total(self, element, energy):
        """Total mass attenuation coefficient."""
        raise NotImplementedError

    def photoelectric(self, element, energy):
        """Photoelectric-only mass attenuation coefficient, in cm2/g."""
        raise NotImplementedError(
            f"The '{self.name}' database does not provide component "
            "(photoelectric/compton/rayleigh) cross-sections, only the total. "
            "Construct the Material with a database that provides components (e.g. 'mcmaster', 'xcom', 'xraylib', 'xraydb')."
        )

    def compton(self, element, energy):
        """Incoherent (Compton) scattering mass attenuation coefficient, in cm2/g."""
        raise NotImplementedError(
            f"The '{self.name}' database does not provide component "
            "(photoelectric/compton/rayleigh) cross-sections, only the total. "
            "Construct the Material with a database that provides components (e.g. 'mcmaster', 'xcom', 'xraylib', 'xraydb')."
        )

    def rayleigh(self, element, energy):
        """Coherent (Rayleigh) scattering mass attenuation coefficient, in cm2/g."""
        raise NotImplementedError(
            f"The '{self.name}' database does not provide component "
            "(photoelectric/compton/rayleigh) cross-sections, only the total. "
            "Construct the Material with a database that provides components (e.g. 'mcmaster', 'xcom', 'xraylib', 'xraydb')."
        )

    def pair(self, element, energy):
        """Combined nuclear- and electron-field pair production in cm**2/g."""
        raise NotImplementedError(
            f"The '{self.name}' database does not provide pair production. Use database='xcom'."
        )

    def k_shell(self, element):
        """K-shell data used for fluorescence escape: ``(k_edge, fluorescence_yield,
        line_energies, line_intensities)``, the K edge and line energies as
        `astropy.units.Quantity` and the yield and relative line intensities dimensionless.

        Defaults to roentgen's bundled data (`roentgen.lines.k_shell`), which databases that
        ship their own K-shell data override so that a `Material` gets all of its numbers from
        one source."""
        return lines.k_shell(_atomic_number(element))

    def _k_edge_kev(self, element, line_edge_kev):
        """Use the line-data threshold unless attenuation has a separate K edge."""
        return line_edge_kev

    def k_jump_ratio(self, element):
        """Return the photoelectric K-edge jump ratio.

        Parameters
        ----------
        element : str or int
            Element symbol or atomic number.

        Returns
        -------
        float
            Ratio of the photoelectric coefficients immediately above and
            below the K edge. The fluorescence model approximates the K-shell
            fraction above the edge by ``1 - 1 / J``.

        Raises
        ------
        ValueError
            If the ratio is unavailable, non-finite or at most one.
        """
        ratio = self._k_jump_ratio(element)
        if ratio is None or not np.isfinite(ratio) or ratio <= 1:
            raise ValueError(f"Invalid K jump ratio for {element} in {self.name}: {ratio}.")
        return float(ratio)

    def _k_jump_ratio(self, element):
        raise NotImplementedError(f"No K jump ratios for {self.name}.")


class NISTDatabase(CrossSectionDatabase):
    """roentgen's default per-element/compound total mass attenuation data,
    from NIST's *X-Ray Mass Attenuation Coefficients* tables (Hubbell &
    Seltzer) -- not to be confused with `XCOMDatabase`, a *different* NIST
    source (NIST XCOM) that this module also provides."""

    name = "nist"

    def total(self, element, energy):
        # deferred import: material.py imports this module for `get_database`,
        # so importing MassAttenuationCoefficient at module scope would be circular.
        from roentgen.absorption.material import MassAttenuationCoefficient

        if isinstance(element, Integral):
            if element not in roentgen.elements["z"]:
                raise ValueError(f"Unknown atomic number: {element}")
            element = roentgen.elements.loc[element]["symbol"]
        return MassAttenuationCoefficient(element).func(energy)


class McMasterDatabase(CrossSectionDatabase):
    """McMaster et al. 1969/1970 coefficients (matches SSW xray's xsec.pro/det_xsec.pro)."""

    name = "mcmaster"

    def _k_edge_kev(self, element, line_edge_kev):
        return mcmaster._k_edge_kev(element)

    def _k_jump_ratio(self, element):
        return mcmaster._k_jump_ratio(element)

    def total(self, element, energy):
        return mcmaster.total_mass_attenuation(element, energy)

    def photoelectric(self, element, energy):
        return mcmaster.photoelectric_mass_attenuation(element, energy)

    def compton(self, element, energy):
        return mcmaster.compton_mass_attenuation(element, energy)

    def rayleigh(self, element, energy):
        return mcmaster.rayleigh_mass_attenuation(element, energy)


class XCOMDatabase(CrossSectionDatabase):
    """NIST XCOM data, bundled with SSW (matches ``xsec.pro``'s
    ``use_xcom`` path)."""

    name = "xcom"

    def _k_edge_kev(self, element, line_edge_kev):
        edge = xcom._get_table(_atomic_number(element)).k_edge_kev
        if edge is None:
            raise ValueError(f"No XCOM K edge for {element}.")
        return edge

    def _k_jump_ratio(self, element):
        return xcom._get_table(_atomic_number(element)).k_jump_ratio

    def total(self, element, energy):
        return xcom.total_mass_attenuation(element, energy)

    def photoelectric(self, element, energy):
        return xcom.photoelectric_mass_attenuation(element, energy)

    def compton(self, element, energy):
        return xcom.incoherent_mass_attenuation(element, energy)

    def rayleigh(self, element, energy):
        return xcom.coherent_mass_attenuation(element, energy)

    def pair(self, element, energy):
        return xcom.pair_mass_attenuation(element, energy)


class XrayLibDatabase(CrossSectionDatabase):
    """Cross-sections from the optional ``xraylib`` package."""

    name = "xraylib"
    min_line_energy = 0.1 * u.keV

    def _cs(self, function_name, element, energy):
        try:
            import xraylib
        except ImportError:
            raise ImportError(
                "database='xraylib' requires the optional xraylib package: pip install xraylib"
            ) from None
        z = _atomic_number(element)
        # xraylib only accepts scalar energies
        energy_kev = np.asarray(energy.to_value(u.keV), dtype=float).ravel()
        result = np.array([getattr(xraylib, function_name)(z, e) for e in energy_kev])
        return u.Quantity(result, "cm2/g").reshape(energy.shape)

    @u.quantity_input(energy=u.keV)
    def total(self, element, energy):
        return self._cs("CS_Total", element, energy)

    @u.quantity_input(energy=u.keV)
    def photoelectric(self, element, energy):
        return self._cs("CS_Photo", element, energy)

    @u.quantity_input(energy=u.keV)
    def compton(self, element, energy):
        return self._cs("CS_Compt", element, energy)

    @u.quantity_input(energy=u.keV)
    def rayleigh(self, element, energy):
        return self._cs("CS_Rayl", element, energy)

    def k_shell(self, element):
        try:
            import xraylib
        except ImportError:
            raise ImportError(
                "database='xraylib' requires the optional xraylib package: pip install xraylib"
            ) from None
        z = _atomic_number(element)
        energies, rates = [], []
        # Individual L/M/N transitions; xraylib supplies O/P rates as groups.
        # Exclude KA_LINE/KB_LINE and individual O/P constants to avoid overlap.
        for name in dir(xraylib):
            if re.fullmatch(r"K(?:[LMN]\d|[OP])_LINE", name):
                try:
                    energy = xraylib.LineEnergy(z, getattr(xraylib, name))
                    rate = xraylib.RadRate(z, getattr(xraylib, name))
                except ValueError:  # transition doesn't exist for this element
                    continue
                if rate > 0:
                    energies.append(energy)
                    rates.append(rate)
        return (
            u.Quantity(xraylib.EdgeEnergy(z, xraylib.K_SHELL), u.keV),
            xraylib.FluorYield(z, xraylib.K_SHELL),
            u.Quantity(energies, u.keV),
            np.array(rates),
        )

    def _k_jump_ratio(self, element):
        import xraylib  # k_shell, called first by fluorescence, gives the install hint

        return xraylib.JumpFactor(_atomic_number(element), xraylib.K_SHELL)


class XrayDBDatabase(CrossSectionDatabase):
    """Elam-table cross-sections from the optional ``xraydb`` package."""

    name = "xraydb"
    min_line_energy = 0.1 * u.keV

    def _mu(self, kind, element, energy):
        try:
            import xraydb
        except ImportError:
            raise ImportError(
                "database='xraydb' requires the optional xraydb package: pip install xraydb"
            ) from None
        energy_ev = np.asarray(energy.to_value(u.eV), dtype=float).ravel()
        if not energy_ev.size:
            return u.Quantity(np.empty(energy.shape), "cm2/g")
        # xraydb only warns and extrapolates outside its range; reject instead, like the other databases
        if np.any((energy_ev < 100) | (energy_ev > 800e3)):
            raise ValueError("The 'xraydb' database is only valid from 0.1 keV to 800 keV.")
        result = xraydb.mu_elam(_atomic_number(element), energy_ev, kind=kind)
        return u.Quantity(result, "cm2/g").reshape(energy.shape)

    @u.quantity_input(energy=u.keV)
    def total(self, element, energy):
        return self._mu("total", element, energy)

    @u.quantity_input(energy=u.keV)
    def photoelectric(self, element, energy):
        return self._mu("photo", element, energy)

    @u.quantity_input(energy=u.keV)
    def compton(self, element, energy):
        return self._mu("incoh", element, energy)

    @u.quantity_input(energy=u.keV)
    def rayleigh(self, element, energy):
        return self._mu("coh", element, energy)

    def k_shell(self, element):
        try:
            import xraydb
        except ImportError:
            raise ImportError(
                "database='xraydb' requires the optional xraydb package: pip install xraydb"
            ) from None
        z = _atomic_number(element)
        edge = xraydb.xray_edge(z, "K")
        k_lines = list(xraydb.xray_lines(z, "K").values())
        return (
            u.Quantity(edge.energy, u.eV).to(u.keV),
            edge.fyield,
            u.Quantity([line.energy for line in k_lines], u.eV).to(u.keV),
            np.array([line.intensity for line in k_lines]),
        )

    def _k_jump_ratio(self, element):
        import xraydb  # k_shell, called first by fluorescence, gives the install hint

        return xraydb.xray_edge(_atomic_number(element), "K").jump_ratio


_DATABASES = {
    "nist": NISTDatabase(),
    "mcmaster": McMasterDatabase(),
    "xcom": XCOMDatabase(),
    "xraylib": XrayLibDatabase(),
    "xraydb": XrayDBDatabase(),
}


def get_database(database):
    """Resolve a database name (or an existing `CrossSectionDatabase` instance) to an instance."""
    if isinstance(database, CrossSectionDatabase):
        return database
    try:
        return _DATABASES[database]
    except KeyError:
        raise ValueError(
            f"Unknown cross-section database {database!r}. Available: {list(_DATABASES)}."
        ) from None
