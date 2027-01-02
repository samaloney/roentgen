Choosing a cross-section database
=================================

Set ``database`` on each ``Material``. A window and a detector can use
different databases. For transmission through a named compound, start with
the default ``"nist"`` tables. For a detector response, choose a source
that separates photoelectric absorption and Compton scattering.

.. list-table:: Data sources and attenuation ranges
   :header-rows: 1
   :widths: 18 24 58

   * - Database
     - Energy range
     - Data and uses
   * - ``"nist"``
     - 1 keV to 20 MeV
     - Bundled NIST mass attenuation tables for elements and named
       compounds. Total attenuation only.
   * - ``"mcmaster"``
     - 1 to 1000 keV
     - Bundled fits used by SolarSoft. Missing elements and energy
       intervals without a fit raise ``ValueError``.
   * - ``"xcom"``
     - 1 keV to 100 GeV
     - Bundled NIST XCOM tables from SolarSoft. Coverage depends on
       the element. See :ref:`response-model-limits` for the narrower
       scope of the detector model.
   * - ``"xraylib"``
     - About 0.1 to 800 keV
     - Optional xraylib cross-sections and K-shell data. The library
       checks the limits of each cross-section table.
   * - ``"xraydb"``
     - 0.1 to 800 keV
     - Optional xraydb Elam tables and K-shell data. xraydb warns that
       attenuation values below 0.8 keV are unreliable.

Installing optional backends
----------------------------

Ijstall just the extra you intend to use. For example, to use xraylib
with a released version that includes the extra, run

.. code-block:: console

   $ python -m pip install "roentgen[xraylib]"

For xraydb, run

.. code-block:: console

   $ python -m pip install "roentgen[xraydb]"

To try both with the development version, run one of these commands from
the repository root, depending on how you manage the environment.

.. code-block:: console

   $ python -m pip install -e ".[xraylib,xraydb]"

.. code-block:: console

   $ uv sync --extra xraylib --extra xraydb

Using a backend
---------------

This exmaple evaluates the photoelectric and Compton coefficients for
silicon. Change ``"xraylib"`` to to ``"xraydb"`` to run the same calculation
with xraydb, or use ``"xcom"`` with the base installation.

.. code-block:: python

    import astropy.units as u
    from roentgen.absorption import Material, Response

    silicon = Material("Si", 1 * u.mm, database="xraylib")
    energies = [10, 30, 60] * u.keV
    print(silicon.photoelectric_mass_attenuation_coefficient(energies))
    print(silicon.compton_mass_attenuation_coefficient(energies))

For a compound detector, supply relative masses and the bulk density.
Here the Be window uses the default NIST tables. The detector uses xraydb
for both attenuation and K-shell data.

.. code-block:: python

    window = Material("Be", 0.5 * u.mm)
    detector = Material(
        {"Cd": 112.4, "Te": 127.6}, 2 * u.mm,
        density=5.85 * u.g / u.cm**3, database="xraydb",
    )
    response = Response(window, detector)
    edges = [5, 10, 20, 30, 40, 50, 60] * u.keV
    matrix = response.response_matrix(edges, fwhm=lambda energy: 1 * u.keV)
    print(matrix.pulse_height_matrix.shape)  # (6, 6)

Scattering and pair production
------------------------------

Use ``rayleigh_mass_attenuation_coefficient`` for coherent scattering
with any of the four component databases. Only XCOM provides
``pair_mass_attenuation_coefficient``, which combines nuclear- and
electron-field pair production. The corresponding linear coefficients
include the material density.

.. code-block:: python

    import astropy.units as u
    from roentgen.absorption import Material

    ge = Material("Ge", 5 * u.cm, database="xcom")
    energies = [1, 1.5, 3] * u.MeV
    print(ge.rayleigh_linear_attenuation_coefficient(energies).to("1/cm"))
    print(ge.pair_linear_attenuation_coefficient(energies).to("1/cm"))

The pair coefficient is zero at 1 MeV. At 1.5 MeV only the nuclear field
contributes. At 3 MeV both channels contribute.

For transmission and absorption, XCOM interpolates the tabulated total.
The default detector response sums the separately interpolated components
so that their interaction fractions sum to one. Between table points
the two totals can differ. Some bundled SolarSoft coefficients vary
sharply between nearby points, for example the coherent scattering
coefficient of selenium near 12 keV. Check the underlying coefficients
when interpreting features in those regions.

Fluorescence data and line cutoffs
----------------------------------

McMaster uses the SolarSoft line constants for Ge, Si, NaI, CsI, CdTe
and SXS. The generic model uses the selected backend's K-shell data,
falling back to bundled atomic data for McMaster and XCOM.

A line must lie within the attenuation range of the detector material.
The generic model retains lines from 1 keV for McMaster and XCOM and
from 0.1 keV for xraylib and xraydb. For example, carbon's K lines near
0.28 keV contribute only with the optional backends. Filtering a line
leaves the other branching fractions unchanged. If all lines fall below
the cutoff, the model returns no escape peaks. Missing in-range line data
or unavailable attenuation fits can still raise ``ValueError``.

The default calculation uses the same K edge for activation and for the
jump ratio. McMaster uses the boundary between the adjacent photoelectric
fits. XCOM uses the two sides of the tabulated discontinuity. The optional
backends provide their own K edges and jump ratios. The
:ref:`SSW compatibility mode <response-ssw-compatibility>` retains the
legacy thresholds and omits the jump-ratio correction.

See :doc:`/examples/tutorial_13` for response matrices,
:doc:`/examples/tutorial_14` for the bound-electron correction and
:doc:`/examples/tutorial_15` for high-energy XCOM escape peaks.
