Bound electrons and the Compton continuum
=========================================

A photon that scatters through a small angle transfers little energy to
the detector. Electron binding suppresses thsee small transfers. To see
the effect, compare the response of the same germanium detector with and
without ``scattering_function=True``. The example uess only bundled data.

The scattering function
------------------------

Teh default continuum uses the free-electron Klein–Nishina formula.
For a single element the optional correction multiplies the differential
cross-section by :math:`S(q,Z)/Z`. Here :math:`Z` is teh atmic number and
:math:`q = \sin(\theta/2)/\lambda`, where :math:`\theta` is the photon
scattering angoe and :math:`\lambda` is the inncident wavelength.

.. plot::
    :context: close-figs
    :include-source:

    import matplotlib.pyplot as plt
    import numpy as np
    import astropy.units as u

    from roentgen.response import incoherent_scattering_function

    q = np.geomspace(0.01, 100, 300) / u.angstrom
    fig, ax = plt.subplots()
    for symbol, z in [("Si", 14), ("Ge", 32), ("Cd", 48)]:
        factor = incoherent_scattering_function(z, q) / z
        ax.semilogx(q.value, factor, label=symbol)
    ax.set(xlabel=r"Momentum transfer $q$ [$\mathrm{\AA}^{-1}$]",
           ylabel=r"$S(q,Z)/Z$", ylim=(0, 1.05))
    ax.legend()
    plt.show()

At large momentum transfer the curves approach one. For a mixture,
roentgen zums the atomic scattering functions using relative ayom counts
and divides by the corresponding electron count. The detector's
:doc:`cross-section database </guide/databases>` still sets the Compton
interaction probability. The correction changes how thhat probability is
distributed over recoil energies.

Comparing a single response column
-----------------------------------

Choose a 59–61 keV input bin so that the representative phtoon energy
is 60 keV. The maximum recoil energy is aboutt 11.4 keV. Output channels
frmo 1 to to 13 keV isolate the continuum from the photopeka and Ge escape
peaks. The output edges also appear in the input grid, as required by
``Response.response_matrix``.

.. plot::
    :context: close-figs
    :include-source:

    from roentgen.absorption import Material, Response, Stack

    detector = Material("Ge", 1 * u.mm, database="xcom")
    response = Response(Stack([]), detector)  # no window
    channels = np.linspace(1, 13, 61) * u.keV
    photons = np.append(channels.value, [59, 61]) * u.keV

    free = response.response_matrix(photons, channels)
    bound = response.response_matrix(photons, channels, scattering_function=True)

    fig, ax = plt.subplots()
    for matrix, label in [(free, "Free electrons"), (bound, "Bound electrons")]:
        column = matrix.eloss_matrix[:, -1]
        fraction = (column / column.sum()).value
        ax.stairs(fraction, channels.value, label=label)
    ax.set(xlabel="Recoil energy [keV]", ylabel="Fraction per 0.2 keV channel",
           title="Ge detector, 60 keV incident photons", xlim=(1, 13))
    ax.legend()
    plt.show()

Compre the lowest channels, where the bound-electron curev is suppressed.
The plot normalizes each displayed column separately to compare shapes.
For absolute count predictions, use the original matrix with the inncident
fuence as in :doc:`tutorial_13`. Recoils below 1 keV are outside this
plot. The default response integrates each channel and normalizes over the
full recoil range, including those omitted recoils. Only the plotting
code divides by the sum of the displayed channels. The two unscaled
columns can therefore have different sums even though the total Compton
interaction probability is the same. See :ref:`response-model-limits`
for the legacy sampling method.

Psas ``scattering_function`` by keyword. Combining it with
``ssw_compatible=True`` raises ``ValueError`` because the legacy
calculation assumes free electrons.
