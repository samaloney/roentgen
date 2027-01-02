""" """

import numpy as np
from astropy.units import Quantity
from scipy import interpolate

import astropy.units as u

import roentgen
from roentgen.absorption.cross_section_database import get_database
from roentgen.util import (
    get_atomic_number,
    get_compound_index,
    get_material_density,
    get_material_name,
    get_material_symbol,
    is_an_element,
    is_in_known_compounds,
)

__all__ = ["Material", "MassAttenuationCoefficient", "Stack", "Response"]

_package_directory = roentgen._package_directory
_data_directory = roentgen._data_directory


class Material(object):
    """
    An object which enables the calculation of the x-ray transmission and
    absorption of a material (e.g. an element or a compound/mixture).

    A material may be composed of a single atomic element such as Aluminum ('Al'), or composed of number of elements and/or compounds.

    Parameters
    ----------
    material_str : str or dict
        A string representation of the material which includes an element symbol
        (e.g. Si), an element name (e.g. Silicon), or the name of a compound
        (e.g. cdte, mylar). For supported elements see :download:`elements.csv <../../roentgen/data/elements.csv>` and for compounds see :download:`compounds_mixtures.csv <../../roentgen/data/compounds_mixtures.csv>`.
        Can also be a dictionary of element and compounds with fractional masses (ex. {"Cu":0.70, "Zn":0.30})
    thickness : `astropy.units.Quantity`
        The thickness of the material
    density : `astropy.units.Quantity`, optional
        The density of the material.
        If not provided, uses default values which can be found in :download:`elements.csv <../../roentgen/data/elements.csv>` for elements or
        in :download:`compounds_mixtures.csv <../../roentgen/data/compounds_mixtures.csv>` for compounds.
        If many materials are present, calculates the weighted density.
    database : `str`, optional
        Cross-section source for this material. The default ``"nist"``
        provides total attenuation for elements and named compounds.
        For individual elements and mixtures specified by relative mass,
        ``"mcmaster"``, ``"xcom"``, ``"xraylib"`` and ``"xraydb"``
        also provide component coefficients. See :doc:`/guide/databases`
        for installation, energy ranges and fluorescence data.

    .. warning::
        Elements beyond z = 92 are not supported by this class.

    Attributes
    ----------
    symbols : `list`
        A list of material symbol
    material_names : `list`
        A list of material names
    name : `str`
        A name for the material
    fractional_masses : `np.ndarray`
        A normalized array of fractional masses
    mass_attenuation_coefficients : `list`
        A list of `MassAttenuationCoefficient`

    Examples
    --------
    >>> from roentgen.absorption.material import Material
    >>> import astropy.units as u
    >>> detector = Material('cdte', 500 * u.um)
    >>> thermal_blankets = Material('mylar', 0.5 * u.mm)
    >>> bronze = Material({"Cu": 0.88, "Sn": 0.12}, 1 * u.mm)
    """

    @u.quantity_input
    def __init__(self, material_input, thickness: u.m, density=None, database="nist"):
        self.thickness = thickness
        self._database = get_database(database)
        if isinstance(density, u.Quantity):
            self.density = density
        if isinstance(material_input, str):
            self.list_names = [get_material_name(material_input)]
            self.list_symbols = [get_material_symbol(material_input)]
            self.mass_attenuation_coefficients = [MassAttenuationCoefficient(material_input)]
            self.symbol = self.mass_attenuation_coefficients[0].symbol
            self.name = self.mass_attenuation_coefficients[0].name
            self.fractional_masses = np.ones(1)
            if density is None:
                self.density = get_material_density(material_input)
        elif isinstance(material_input, dict):
            self.list_names = [
                get_material_name(this_str) for this_str in list(material_input.keys())
            ]
            self.list_symbols = [
                get_material_symbol(this_str) for this_str in list(material_input.keys())
            ]
            # normalize the fractional masses
            fractional_masses = np.array(list(material_input.values()))
            self.fractional_masses = fractional_masses / fractional_masses.sum()
            self.name = "".join(f"{this_name}" for this_name in self.list_names)
            self.symbol = "".join(f"{this_symbol}" for this_symbol in self.list_symbols)
            self.mass_attenuation_coefficients = [
                MassAttenuationCoefficient(e) for e in self.list_names
            ]
            if density is None:
                # calculate the average weighted density
                densities = (
                    [
                        get_material_density(this_material).to("kg/m**3").value
                        for this_material in self.list_names
                    ]
                    * u.kg
                    / u.m**3
                )
                self.density = np.average(densities, weights=self.fractional_masses)
        else:
            raise TypeError("Material input must be a string or a dictionary.")

    def __repr__(self):
        """Returns a developer-relevant representation."""
        # at this point, no reason for this to be different than __str__
        return self.__str__()

    def __str__(self):
        """Returns a human-readable user-focused representation."""
        txt = f"Material('{self.name}' thickness={self.thickness} density={self.density.to('kg/m**3'):2.1f})"
        return txt

    def __add__(self, other):
        if isinstance(other, Material):
            return Stack([self, other])
        elif isinstance(other, Stack):
            return Stack([self] + other.materials)
        else:
            raise TypeError(f"Cannot add {self} and {other}")

    @u.quantity_input(energy=u.keV)
    def mass_attenuation_coefficient(self, energy):
        """Return the the total mass attenuation coefficient at the given photon energis.

        XCOM interpolates the tabulated total for transmission and absorption.
        The default XCOM response sums the separately interpolated components
        to keep interaction probabilities consistent between table points.
        """
        if self._database is not get_database("nist"):
            return self._component_mass_attenuation(self._database.total, energy)

        coefficients = [
            attenuation.func(energy) * fraction
            for attenuation, fraction in zip(
                self.mass_attenuation_coefficients, self.fractional_masses
            )
        ]
        return np.sum(np.stack(coefficients), axis=0)

    def _component_mass_attenuation(self, component, energy):
        """Weight each element by mass and preserve the input energy shape."""
        coefficients = [
            component(symbol, energy) * fraction
            for symbol, fraction in zip(self.list_symbols, self.fractional_masses)
        ]
        return np.sum(np.stack(coefficients), axis=0)

    @u.quantity_input(energy=u.keV)
    def photoelectric_mass_attenuation_coefficient(self, energy):
        """The photoelectric-only mass attenuation coefficient.

        Available for elements and mixtures with ``"mcmaster"``, ``"xcom"``,
        ``"xraylib"`` or ``"xraydb"``. See :doc:`/guide/databases` for energy ranges.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV
        """
        return self._component_mass_attenuation(self._database.photoelectric, energy)

    @u.quantity_input(energy=u.keV)
    def compton_mass_attenuation_coefficient(self, energy):
        """The incoherent (Compton) scattering-only mass attenuation coefficient.

        Available for elements and mixtures with ``"mcmaster"``, ``"xcom"``,
        ``"xraylib"`` or ``"xraydb"``. See :doc:`/guide/databases` for energy ranges.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV
        """
        return self._component_mass_attenuation(self._database.compton, energy)

    @u.quantity_input(energy=u.keV)
    def rayleigh_mass_attenuation_coefficient(self, energy):
        """Return the mass attenaution coefficient for coherent (Rayleigh) scattering.

        Available with McMaster, XCOM, xraylib and xraydb.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            Photon energy or array of of energies convertible to keV.

        Returns
        -------
        `astropy.units.Quantity`
            Attenuation coefficient in cm**2/g, with the input energy shape.

        Raises
        ------
        NotImplementedError
            If the selected database lacks this component.
        """
        return self._component_mass_attenuation(self._database.rayleigh, energy)

    @u.quantity_input(energy=u.keV)
    def pair_mass_attenuation_coefficient(self, energy):
        """Return the mass attenuation coefficient for combined nuclear- and electron-field pair production.

        Available with XCOM. The coefficient is zero below threshold.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            Photon energy or array of energies convertible to keV.

        Returns
        -------
        `astropy.units.Quantity`
            Attenuation coefficient in cm**2/g, with the input energy shape.

        Raises
        ------
        NotImplementedError
            If the selected database lacks this component.
        """
        return self._component_mass_attenuation(self._database.pair, energy)

    @u.quantity_input(energy=u.keV)
    def transmission(self, energy):
        """Provide the transmission fraction (0 to 1).

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV

        Raises
        ------
        ValueError
            If energy is outside of the interpolation range of 1 keV to 20 MeV.
        """
        coefficients = self.mass_attenuation_coefficient(energy)
        transmission = np.exp(-coefficients * self.density * self.thickness)
        return transmission.value  # remove the dimensionless unit

    @u.quantity_input(energy=u.keV)
    def absorption(self, energy):
        """Provides the absorption fraction (0 to 1).

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV.

        Raises
        ------
        ValueError
            If energy is outside of the interpolation range of 1 keV to 20 MeV.
        """
        return 1.0 - self.transmission(energy)

    def linear_attenuation_coefficient(self, energy: u.keV):
        """Provides the linear attenuation coefficient as a function of energy.

        linear coeff = mass coeff * density.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV.

        Raises
        ------
        ValueError
            If energy is outside of the interpolation range of 1 keV to 20 MeV.
        """
        return self.mass_attenuation_coefficient(energy) * self.density

    def photoelectric_linear_attenuation_coefficient(self, energy: u.keV):
        """Provides the photoelectric-only linear attenuation coefficient as a
        function of energy. See `photoelectric_mass_attenuation_coefficient`.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV.
        """
        return self.photoelectric_mass_attenuation_coefficient(energy) * self.density

    def compton_linear_attenuation_coefficient(self, energy: u.keV):
        """Provides the incoherent (Compton) scattering-only linear attenuation
        coefficient as a function of energy. See `compton_mass_attenuation_coefficient`.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV.
        """
        return self.compton_mass_attenuation_coefficient(energy) * self.density

    @u.quantity_input(energy=u.keV)
    def rayleigh_linear_attenuation_coefficient(self, energy):
        """Return the linear attenuation coefficient for coherent (Rayleigh) scattering.

        Available with McMaster, XCOM, xraylib and xraydb.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            Photon energy or array of energies convertibel to keV.

        Returns
        -------
        `astropy.units.Quantity`
            Attenuation coefficient in inverse length, with the input energy shape.

        Raises
        ------
        NotImplementedError
            If the selected database lacks this component.
        """
        return self.rayleigh_mass_attenuation_coefficient(energy) * self.density

    @u.quantity_input(energy=u.keV)
    def pair_linear_attenuation_coefficient(self, energy):
        """Return the linear attenuation coefficient for combined nuclear- and electron-field pair production.

        Available with XCOM. The coefficient is zero below threshold.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            Photon energy or array of energies convertible to keV.

        Returns
        -------
        `astropy.units.Quantity`
            Attenuation coefficient in inverse length, with the input energy shape.

        Raises
        ------
        NotImplementedError
            If the selected database lacks this component.
        """
        return self.pair_mass_attenuation_coefficient(energy) * self.density


class Stack(object):
    """
    An object which enables the calculation of the x-ray transmission and
    absorption of a stack of materaials.
    This object is created automatically when `Material` objects are added together.

    Parameters
    ----------
    materials : list
        A list of `Material` objects

    Examples
    --------
    >>> from roentgen.absorption.material import Material, Stack
    >>> import astropy.units as u
    >>> detector = Stack([Material('Pt', 5 * u.um), Material('cdte', 500 * u.um)])
    >>> optical_path = Material('mylar', 50 * u.micron) + Material('Al', 1 * u.mm)
    """

    def __init__(self, materials):
        self.materials = materials

    def __add__(self, other):
        if isinstance(other, Material):
            return Stack(self.materials + [other])
        elif isinstance(other, Stack):
            return Stack(self.materials + other.materials)
        else:
            raise TypeError(f"Cannot add {self} and {other}")

    def __repr__(self) -> str:
        """Returns a developer-relevant representation."""
        # at this point, no reason for this to be different than __str__
        return self.__str__()

    def __str__(self) -> str:
        """Returns a human-readable user-focused representation."""
        txt = "Stack(["
        for this_material in self.materials:
            txt += f"{this_material}, "
        txt = f"{txt[:-2]}])"
        return txt

    def transmission(self, energy):
        """Provides the transmission fraction (0 to 1).

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV

        Raises
        ------
        ValueError
            If energy is outside of the interpolation range of 1 keV to 20 MeV.
        """
        transmission = np.ones(len(energy), dtype=float)
        for material in self.materials:
            this_transmission = material.transmission(energy)
            transmission *= this_transmission
        return transmission

    def absorption(self, energy):
        """Provides the absorption fraction (0 to 1).

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV.

        Raises
        ------
        ValueError
            If energy is outside of the interpolation range of 1 keV to 20 MeV.
        """
        return 1.0 - self.transmission(energy)


class Response(object):
    """
    An object to handle the response of a detector material which includes
    an optical path or filter through which x-rays must first traverse before
    reaching the detector.

    Parameters
    ----------
    optical_path : Stack or Material
        A list of Material objects which make up the optical path.

    detector : Material or None
        A Material which represents the detector material where the x-rays
        are absorbed. If provided with None, than assume a perfectly absorbing
        detector material.

    Examples
    --------
    >>> from roentgen.absorption.material import Material, Response, Stack
    >>> import astropy.units as u
    >>> optical_path = Stack([Material('air', 1 * u.m), Material('Al', 500 * u.mm)])
    >>> resp = Response(optical_path, detector=Material('cdte', 500 * u.um))
    """

    def __init__(self, optical_path, detector):
        # make sure the materials are a list since we iterate over them
        # to calculate the transmission
        if isinstance(optical_path, Stack) or isinstance(optical_path, Material):
            self.optical_path = optical_path
        else:
            raise TypeError("optical_path must be a Stack or Material")

        if isinstance(detector, Material):
            self.detector = detector
        else:
            raise TypeError("detector must be a Material")

    def __repr__(self) -> str:
        """Returns a developer-relevant representation."""
        # at this point, no reason for this to be different than __str__
        return self.__str__()

    def __str__(self) -> str:
        """Returns a human-readable user-focused representation."""
        txt = f"Response(optical_path={self.optical_path} detector={self.detector})"
        return txt

    def response(self, energy):
        """Returns the response as a function of energy which corresponds to the
        transmission through the optical path multiplied by the absorption in
        the detector.

        Parameters
        ----------
        energy : `astropy.units.Quantity`
            An array of energies in keV.

        Raises
        ------
        ValueError
            If energy is outside of the interpolation range of 1 keV to 20 MeV.
        """
        # calculate the transmission
        transmission = np.ones(len(energy), dtype=float)
        detector_absorption = np.ones(len(energy), dtype=float)

        transmission = self.optical_path.transmission(energy)
        detector_absorption = self.detector.absorption(energy)

        return transmission * detector_absorption

    @u.quantity_input
    def response_matrix(
        self,
        edges_in: Quantity[u.keV],
        edges_out: Quantity[u.keV] | None = None,
        fwhm=None,
        theta: Quantity[u.deg] = 0 * u.deg,
        area: Quantity[u.cm**2] = 1 * u.cm**2,
        *,
        scattering_function: bool = False,
        ssw_compatible: bool = False,
    ):
        """Compute the full detector energy-redistribution (response) matrix.

        Port of SSW's ``resp_calc.pro``: for each input photon energy bin,
        the probability of a photon being measured in each output (PHA)
        energy bin, including the photopeak, single Compton-scatter escape,
        K-shell fluorescence escape peaks, and (if ``fwhm`` is given)
        Gaussian resolution broadening.

        The detcetor needs separate photoelectric and Compton coefficients.
        Use ``"mcmaster"``, ``"xcom"``, ``"xraylib"`` or ``"xraydb"``.
        McMaster detectors made of Ge, Si, NaI, CsI, CdTe or SXS use the
        SSW fluorescence constants. Other detectors use the generic model
        described in `roentgen.response.fluorescence`.

        By default, XCOM treats Rayleigh scattering as a loss and includes
        pair production with full-energy and single and double escape peaks.
        The slab model assumes local charged-particle stopping and photoelectric
        capture of annihilation photons, neglecting lateral escape and secondary
        scattering. See :doc:`/examples/tutorial_15` for a 3 MeV example.

        .. warning::
            With ``ssw_compatible=True``, the response omits Rayleigh losses
            and pair production. Sampling the Compton continuum at channel
            centers can give an incorrect total even with full recoil coverage.
            See :ref:`response-model-limits`.

        Parameters
        ----------
        edges_in : `astropy.units.Quantity`
            Input photon energy bin edges, ``n + 1`` values for ``n`` bins.
            Must be a one-dimensional array of at least two finite, strictly increasing values.
        edges_out : `astropy.units.Quantity`, optional
            Output (PHA channel) bin edges, with the same requirements as ``edges_in``.
            Every output edge must match an input edge (relative tolerance ``1e-12``
            after conversion to keV). Defaults to ``edges_in``.
        fwhm : callable, optional
            ``fwhm(energy) -> fwhm``, the detector's energy resolution as a
            function of energy, taking and returning `astropy.units.Quantity`.
            A scalar return value applies the same FWHM to every channel.
            By default, photopeaks and escape peaks use the FWHM at their
            deposited energies, even outside the requested output range.
            The unbroadened matrix bins each peak into its containing channel.
            The broadened matrix integrates each Gaussian over the channel edges.
            If not given, no resolution broadening is applied
            (``pulse_height_matrix`` and ``smatrix`` will be `None`).
        theta : `astropy.units.Quantity`, optional
            Angle of incidence from the detector normal, a scalar from -90 to 90 deg.
            Default 0 deg.
        area : `astropy.units.Quantity`, optional
            Detector geometric area. Default 1 cm2.
        scattering_function : `bool`, keyword-only, optional
            Use the bundled incoherent scattering function to account for
            bound electrons in the Compton continuum. The default (`False`)
            assumes free electrons. See :doc:`/examples/tutorial_14`.
        ssw_compatible : `bool`, keyword-only, optional
            Use the legacy Compton, fluorescence and peak redistribution
            calculations from ``resp_calc.pro``. The default (`False`) uses
            the corrected calculations. See :ref:`response-ssw-compatibility`
            for differences and the limits of IDL agreement.

        Returns
        -------
        `~roentgen.response.response_matrix.ResponseMatrix`
            ``eloss_matrix`` and ``pulse_height_matrix`` are in ct cm2 / ph and
            ``smatrix`` in ct cm2 / (ph keV), so
            ``pulse_height_matrix @ (flux * np.diff(ein) * exposure)`` is counts
            per output bin for a flux density in ph / (keV s cm2).
            ``efficiency`` is the full-energy probability after window transmission,
            before area scaling, channel selection and broadening. For the default
            XCOM model it includes pair events with both annihilation photons
            captured. In this mode, the dimensionless ``pulse_shape`` matrix
            broadens only the binned Compton continuum.
            Use ``pulse_height_matrix`` for the full broadened response.

        Raises
        ------
        ValueError
            If the energy edges are invalid or ``edges_out`` is not a subset of
            ``edges_in``. The subset requirement also applies with ``ssw_compatible=True``.
            Also raised if both ``scattering_function`` and ``ssw_compatible`` are enabled.
            Also raised if ``theta`` is out of range, or if ``fwhm`` is not finite and
            positive at every deposited energy where it is evaluated.
        """
        for name, edges in (("edges_in", edges_in), ("edges_out", edges_out)):
            # The default output grid is the already validated input grid.
            if name == "edges_out" and edges is None:
                continue
            if edges is None or edges.ndim != 1 or edges.size < 2:
                raise ValueError(f"{name} must be a one-dimensional array with at least two edges")
            values = edges.to_value(u.keV)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain only finite energy values")
            if np.any(values[1:] <= values[:-1]):
                raise ValueError(f"{name} energy bin edges must be strictly increasing")

        if edges_out is not None:
            input_values = edges_in.to_value(u.keV)
            output_values = edges_out.to_value(u.keV)
            right = np.clip(np.searchsorted(input_values, output_values), 0, edges_in.size - 1)
            left = np.maximum(right - 1, 0)
            nearest = np.where(
                np.abs(input_values[left] - output_values)
                < np.abs(input_values[right] - output_values),
                left,
                right,
            )
            if not np.all(
                np.isclose(output_values, input_values[nearest], rtol=1e-12, atol=0)
            ) or np.any(np.diff(nearest) <= 0):
                raise ValueError(
                    "edges_out must be a subset of edges_in: every output bin edge "
                    "must coincide with an input bin edge"
                )

        # Negated so that NaN is rejected too.
        if not theta.isscalar or not abs(theta.to_value(u.deg)) <= 90:
            raise ValueError("theta must be a scalar angle between -90 and 90 deg")

        from roentgen.response.response_matrix import _compute_response_matrix

        return _compute_response_matrix(
            self,
            len(edges_in) - 1,
            edges_in[0],
            edges_in[-1],
            fwhm=fwhm,
            edges_in=edges_in,
            edges_out=edges_out,
            theta=theta,
            area=area,
            nosigma=fwhm is None,
            scattering_function=scattering_function,
            ssw_compatible=ssw_compatible,
        )


class MassAttenuationCoefficient(object):
    """
    The mass attenuation coefficient.

    Parameters
    ----------
    material_str : str
        A string representation of the material which includes an element symbol
        (e.g. Si), an element name (e.g. Silicon), or the name of a compound
        (e.g. cdte, mylar).

    Attributes
    ----------
    data : `astropy.units.Quantity` array
        The mass attenuation data values.
    energy : `astropy.units.Quantity`
        The energy values of the mass attenuation values.
    symbol : `str`
        The material symbol
    name : `str`
        The material name
    func : `lambda func`
        A function which returns the interpolated mass attenuation value at
        any given energy. Energies must be given by an `astropy.units.Quantity`.
        The interpolation range is 1 keV to 20 MeV.
        Going outside that range will result in a ValueError.

    Examples
    --------
    >>> from roentgen.absorption.material import MassAttenuationCoefficient
    >>> mass_atten = MassAttenuationCoefficient('air')
    """

    def __init__(self, material):
        """
        Parameters
        ----------
        material : str
            A string representation of the material which includes an element symbol
            (e.g. Si), an element name (e.g. Silicon), or the name of a compound
            (e.g. cdte, mylar).
        """
        if is_an_element(material):
            atomic_number = get_atomic_number(material)
            filename = "z" + str(atomic_number).zfill(2) + ".csv"
            datafile_path = _data_directory / "elements" / filename
            symbol = roentgen.elements[atomic_number - 1]["symbol"]
            name = roentgen.elements[atomic_number - 1]["name"]
        elif is_in_known_compounds(material):
            compound_index = get_compound_index(material)
            symbol = roentgen.compounds[compound_index]["symbol"]
            name = roentgen.compounds[compound_index]["name"]
            filename = symbol.replace(" ", "_") + ".csv"
            datafile_path = _data_directory / "compounds_mixtures" / filename
        else:
            raise ValueError(f"Element or compound {material} not found.")
        data = np.loadtxt(datafile_path, delimiter=",")
        # find the material in our list
        self.symbol = symbol
        self.name = name
        self.energy = u.Quantity(data[:, 0] * 1000, "keV")
        self.data = u.Quantity(data[:, 1], "cm^2/g")

        self._remove_double_vals_from_data()

        data_energy_kev = np.log10(self.energy.value)
        data_attenuation_coeff = np.log10(self.data.value)
        self._f = interpolate.interp1d(
            data_energy_kev,
            data_attenuation_coeff,
            bounds_error=True,
            assume_sorted=True,
        )
        self.func = lambda x: u.Quantity(10 ** self._f(np.log10(x.to("keV").value)), "cm^2/g")

    def __repr__(self) -> str:
        """Returns a developer-relevant representation."""
        # at this point, no reason for this to be different than __str__
        return self.__str__()

    def __str__(self) -> str:
        """Returns a human-readable user-focused representation."""
        txt = f"MassAttenuationCoefficient('{self.name}')"
        return txt

    def _remove_double_vals_from_data(self):
        """Remove double-values energy values. Edges are represented with
        the same energy index and at the bottom and top value of the edge. This
        must be removed to enable correct interpolation."""
        uniq, count = np.unique(self.energy, return_counts=True)
        duplicates = uniq[count > 1]
        for this_dup in duplicates:
            ind = (self.energy == this_dup).nonzero()
            # shift the first instance of the energy, the bottom of the edge
            self.energy[ind[0][0]] -= 1e-3 * u.eV
