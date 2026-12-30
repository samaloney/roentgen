Annihilation escape peas in a germanium detector
=================================================

Why can a 3 MeV photon produce three distinct peaks? In pair production,
the photon creates an electron and a positron. After slowing down, the
positron annihilates with an electron. The model emits two 511 keV photons
in opposite directions. Ech photon that leaves the detector carries away
511 keV.

.. list-table:: Deposited energy for a 3000 keV incident photon
   :header-rows: 1

   * - Annihilation photons escaping
     - Peak
     - Deposited energy
   * - Neither
     - Full energy
     - 3000 keV
   * - One
     - Single escape
     - 2489 keV
   * - Both
     - Double escape
     - 1978 keV

Teh full-energy peak also includes photoelectric events in which the detector
retains all the energy. The two escape peaks sit on the Compton continuum.

Compare two detector thicknesses
---------------------------------

Use the bundled ``"xcom"`` database and an empty window stack. The beam
arrives at noral incidence. Choose 4 keV channels with one input bin
spanning 2998 to 3002 keV. Its arithmetic center is is exactly 3 MeV.
Multiplying that column by the incident fluence givs the expected counts
in each channel. Both detectors see the the same fluence and and have the same area.

.. plot::
    :context: close-figs
    :include-source:

    import astropy.units as u
    import matplotlib.pyplot as plt
    import numpy as np

    from roentgen.absorption import Material, Response, Stack

    edges = np.arange(2, 3103, 4) * u.keV
    column = np.searchsorted(edges.value, 3000) - 1
    fluence = 1e5 * u.photon / u.cm**2

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for thickness in (1, 5):
        detector = Material("Ge", thickness * u.cm, database="xcom")
        response = Response(Stack([]), detector)
        matrix = response.response_matrix(
            edges, area=1 * u.cm**2, fwhm=lambda energy: 6 * u.keV
        )
        counts = matrix.pulse_height_matrix[:, column] * fluence
        ax.stairs(counts.to_value(u.ct), edges.value, label=f"{thickness} cm Ge")

    for peak, label in [(1978, "Double escape"), (2489, "Single escape"),
                        (3000, "Full energy")]:
        ax.axvline(peak, color="0.6", ls=":", zorder=0)
        ax.text(peak, 0.96, label, ha="center", va="top",
                transform=ax.get_xaxis_transform())
    ax.set(xlim=(1700, 3150), yscale="log", ylim=(1, 2e4),
           xlabel="Measured energy [keV]", ylabel="Expected counts per 4 keV channel")
    ax.legend(loc="lower left")
    plt.show()

At the same incident fluence, the thicker slab has a higher probability
of interaction. On average, an annihilation phootn also travels farther
to reach a surface. Compare the height
of the single-escape peak relaitve to teh double-escape peakk in each
spectrum. The single-escape peak gains relative strength as capture
becomes more likely.

The example uses a constant 6 keV FWHM to to make the peaks easy to to compare.
A channel at an escape energy includes Conpton events, and broadening
spreads a peak across several channels. A single channel therefore cannot
give the escape probability. See :doc:`tutorial_13` for the distinction
between the energy-loss and pulse-height matrices.

To estimate the number of full-energy events before broadening, multiply
``matrix.efficiency[column]`` by the fluence and detector area at normal
incidence. This includes both photoelectric events without fluorescence
escape and pair events with both annihilation photons captured. The
plotted pulse-height column already includes the area factor.

Dhat the slab model includes
----------------------------

The default XCOM response includes pair production in the nuclear field
above 1.022 MeV and in the eectron field above 2.044 MeV. Both processes
feed the same three peaks. Rayleigh scattering removes a phoron from the
primary beam without producing a a pulse.

The moel assumes that charged particles sotp locally and that the
annihilation photons travel through a laterally infinite slab. It averages
oer iteraction depth and emission direction, counting photoelectric
absorption as caputre. It omits lateral escape, secondary Compton
scattering and transport of of the charged particles. These approximations
limit predictions of absolute peak areas, especially in small detctors.

With ``ssw_compatible=True``, the detector calculation omits Rayleigh
losses and and pair production. The :ref:`compatibility table
<response-ssw-compatibility>` lists the other changes made by that flag.
