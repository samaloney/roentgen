Detector Response Matrices
===========================
A detector can record less energy than an incident photon carries. For
example, a scattered photon or a fluorescence photon can escape. Detector
resolution also spreads the measured energies around each deposited energy.
``Response.response_matrix()`` models these effects. Each column represents
one incident photon energy bin and each row represents one measured channel.

See :doc:`/guide/databases` for installation and energy ranges.
Use ``database="mcmaster"``, ``"xcom"`` or the optional ``"xraylib"`` or
``"xraydb"`` backends. The default ``"nist"`` tables provide only total
attenuation. McMaster uses SSW fluorescence constants for Ge, Si, NaI,
CsI, CdTe and SXS (Xe, C and O). Other detectors use the generic K-shell
model described in `roentgen.response.fluorescence`.
For mixtures, the values in the material dictionary are relative masses.

Pass bin **edges** to ``response_matrix``. A grid of 513 edges gives 512
bins. The calculation uses one representative photon energy per bin, so
choose a fine grid near absorption edges and narrow spectral features.
Output edges default to the input edges and may be a subset of them.

.. plot::
    :context:
    :include-source:

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    import astropy.units as u
    from astropy.visualization import quantity_support
    quantity_support()

    from roentgen.absorption import Material, Response

    detector = Material({'Cd': 112.4, 'Te': 127.6}, 2 * u.mm, density=5.85 * u.g / u.cm**3, database='mcmaster')
    window = Material('Be', 1 * u.cm, database='mcmaster')
    resp = Response(window, detector)

    # a simple, illustrative energy-resolution model
    fwhm = lambda energy: (0.5 + 0.02 * np.sqrt(energy.to_value(u.keV))) * u.keV

    edges = np.geomspace(4, 150, 513) * u.keV
    area = 3 * u.cm**2
    response_matrix = resp.response_matrix(edges, fwhm=fwhm, area=area)

    fig, ax = plt.subplots()
    smatrix = response_matrix.smatrix.to_value(u.ct * u.cm**2 / (u.photon * u.keV))
    vmax = smatrix.max()
    mesh = ax.pcolormesh(
        response_matrix.ein.to_value(u.keV),
        response_matrix.eout.to_value(u.keV),
        smatrix,
        norm=LogNorm(vmin=vmax * 1e-5, vmax=vmax),
        shading='auto',
    )
    ax.set_xlabel('Photon Energy [keV]')
    ax.set_ylabel('Measured Energy [keV]')
    ax.set_title('CdTe Detector Response Matrix')
    fig.colorbar(mesh, label='Counts / keV per photon cm$^{-2}$')
    plt.show()

The bright diagonal ridge is the photopeak: most photons are fully absorbed
and measured at their true energy. The fainter parallel ridges just below it
are Cd and Te K-shell escape peaks - CdTe has several K-alpha/K-beta lines
close in energy, so they show up as a cluster of ridges rather than one.
Below all of that is the Compton-scatter continuum, bounded above by the
Compton edge -- photons that Compton-scatter in the detector and the
scattered photon escapes, so only part of the energy is measured.

Picking out a single column of this matrix (the response to one input photon
energy) looks like the pulse-height spectrum a real detector would measure
for a monoenergetic source, e.g. a 59.5 keV calibration line (Am-241, a
common choice for CdTe).

.. plot::
    :context: close-figs
    :include-source:

    line_energy = 59.5 * u.keV
    line_index = np.searchsorted(response_matrix.ein.to_value(u.keV), line_energy.to_value(u.keV)) - 1
    eout_center = 0.5 * (response_matrix.eout[:-1] + response_matrix.eout[1:])
    line_cut = response_matrix.smatrix[:, line_index].to_value(u.ct * u.cm**2 / (u.photon * u.keV))

    fig, ax = plt.subplots()
    ax.semilogy(eout_center.to_value(u.keV), line_cut)
    ax.set_xlabel('Measured Energy [keV]')
    ax.set_ylabel('Counts / keV per photon cm$^{-2}$')
    ax.set_title(f'CdTe detector response to a {line_energy} photon')
    ax.set_ylim(1e-4, 3)
    plt.show()

Besides the (resolution-broadened) photopeak at 59.5 keV and the Compton
continuum below it, there's a cluster of escape peaks around 25-38 keV --
59.5 keV minus Cd's and Te's K-shell fluorescence energies - from photons
whose K-shell fluorescence photon escaped the detector instead of being
reabsorbed.

Applying the response to a source
---------------------------------

The response matrix is per unit photon fluence: it includes the detector area
but not the width of the input energy bins, as in SSW's ``resp_calc.pro``. A
photon flux density at the detector multiplied by the input bin widths and
the exposure time is therefore the fluence the matrix expects, and the
result is counts per output bin. The flux density follows from the source
model and its distance (for a point source it falls as :math:`1/r^2`):

.. plot::
    :context: close-figs
    :include-source:

    ein_center = 0.5 * (response_matrix.ein[:-1] + response_matrix.ein[1:])
    distance = 2 * u.au
    flux = 40 * (ein_center / (10 * u.keV)) ** -3 * u.photon / (u.keV * u.s * u.cm**2) * (1 * u.au / distance) ** 2
    exposure = 60 * u.s

    counts = response_matrix.pulse_height_matrix @ (flux * np.diff(response_matrix.ein) * exposure)

    # photons arriving on the detector in each bin, to compare with the counts (the input and
    # output bins are the same here)
    incident = flux * np.diff(response_matrix.ein) * exposure * area

    fig, ax = plt.subplots()
    ax.stairs(incident.to_value(u.photon), response_matrix.ein.to_value(u.keV), label='incident photons')
    ax.stairs(counts.to_value(u.ct), response_matrix.eout.to_value(u.keV), label='detected counts')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Measured Energy [keV]')
    ax.set_ylabel('Photons, counts per bin')
    ax.set_title('CdTe detector counts for a 60 s exposure')
    ax.legend()
    plt.show()

.. _response-model-limits:

Current limits of the response model
------------------------------------

**Compton continuum.** By default, the response integrates the differential
cross-section over the recoil energies in each output channel. It normalizes
the continuum over the full recoil range, from zero to the Compton edge.
With full coverage, the channel probabilities sum to the Compton interaction
probability after window transmission. Cropping the grid removes the
probability outside its boundaries without rescaling the remaining channels.

With ``ssw_compatible=True``, the response samples the recoil spectrum at
channel centers and multiplies by the channel widths. It estimates the
normalization separately on a 100-bin logarithmic grid starting at 0.1 keV.
Even with full coverage, the sum can be too high or too low, especially
on coarse grids.

**K-shell fluorescence.** Only a K-shell vacancy can produce a K line.
Above the edge, the default model approximates the K-shell fraction of
photoabsorption by :math:`1 - 1/J`, where :math:`J` is the ratio of
photoelectric attenuation immediately above and below the edge. This
approximation treats the fraction as constant with incident energy.
See :doc:`/guide/databases` for the sources of the edge and line data.

**High-energy XCOM response.** With ``database="xcom"``, the default
detector model includes Rayleigh scattering as a zero-deposit loss and
pair production with annihilation escape. It assumes local stopping of
charged particles and photoelectric capture of the annihilation photons
in an infinite slab. It omits secondary scattering and lateral escape.
The attenuation tables extend to 100 GeV, but these approximations limit
the accuracy of predicted peak areas. See :doc:`tutorial_15` for an example.

.. _response-ssw-compatibility:

Matching SSW with ``ssw_compatible``
------------------------------------

Use ``ssw_compatible=True`` to compare with historical SolarSoft (SSW)
``resp_calc.pro`` results. The flag selects legacy calculations without
changing the detector or window databases. For the closest comparison, use
``database="mcmaster"`` for both, with the original detector composition.

.. list-table:: How the response modes differ
   :header-rows: 1
   :widths: 23 38 39

   * - Calculation
     - Default
     - ``ssw_compatible=True``
   * - Compton photon energy
     - Arithmetic bin center, consistent with the interaction probability
     - Geometric bin center for the continuum only
   * - Klein–Nishina cross-section
     - Standard scattering formula
     - Extra factor of scattered to incident photon energy from ``klein.pro``
   * - Compton continuum
     - Integrates each channel and normalizes over the full recoil range
     - Samples channel centers and normalizes on a separate logarithmic grid
   * - Last Compton channel
     - Integrates up to the lower of the Compton edge and the upper output edge
     - Width can extend to the maximum recoil energy beyond that edge
   * - Window transmission
     - Applied to all components
     - Omitted from the Compton continuum
   * - Rayleigh scattering in the XCOM detector
     - Removes photons from the beam without a pulse
     - Omitted
   * - Pair production in the XCOM detector
     - Includes nuclear and electron fields, with full-energy and
       single- and double-escape peaks
     - Omitted, including annihilation escape peaks
   * - K-edge threshold
     - Uses the attenuation edge for McMaster and XCOM, or the optional
       backend's K-shell edge
     - Uses the original SSW thresholds for the six McMaster detector
       types and the line-data thresholds for the generic model
   * - K-shell fraction
     - Multiplies the emitting element's photoelectric share by :math:`1 - 1/J`
     - Omits the correction
   * - Fluorescence weighting
     - Detector mass fractions at incident and escape energies
     - Fixed proportions for the six SSW detector types with McMaster only
   * - Fluorescence escape probability
     - Stable logarithm and series expansion near zero
     - Original logarithm, which can lose precision at small attenuation ratios
   * - Unbroadened photopeaks and escape peaks
     - Deposited in the containing channel, omitted outside the grid
     - Split between channel centers, with possible spill into the first
       channel or a neighboring column
   * - Gaussian broadening
     - Integrates each peak at its deposited energy, including tails entering
       from outside the grid
     - Applies the channel-center pulse-spread matrix to the binned response

Both modes check for missing McMaster fits and use the correct attenuation
coefficient for each CdTe escape line. The latter fixes an indexing error in
``fluorescence.pro``, so multi-energy CdTe results can differ from IDL even
in compatibility mode.

When you supply ``fwhm``, use ``pulse_height_matrix`` for the complete
broadened response. In default mode, ``pulse_shape`` acts only on the binned
Compton continuum. Multiplying it by ``eloss_matrix`` cannot generally
recover the original peak positions or tails from outside the grid.
The legacy calculation uses ``pulse_shape @ eloss_matrix`` for all components.

The following example illustrates the effects of window transmission and a
restricted output range. The input grid reaches 150 keV and the output grid
ends near 100 keV. Comparing photon indices of 1.5 and 4 shows how photons
above the output range affect the two calculations.

.. plot::
    :context: close-figs
    :include-source:

    edges_out = edges[edges <= 100 * u.keV]
    rm_fixed = resp.response_matrix(edges, edges_out, fwhm=fwhm, area=area)
    rm_ssw = resp.response_matrix(edges, edges_out, fwhm=fwhm, area=area, ssw_compatible=True)
    eout_center = 0.5 * (edges_out[:-1] + edges_out[1:])

    fig, axes = plt.subplots(2, 2, sharex=True, height_ratios=[3, 1], figsize=(10, 5), layout='constrained')
    for (ax, ax_ratio), index, name in zip(axes.T, [1.5, 4], ['hard (display)', 'solar-like']):
        power_law = lambda energy: 40 * (energy / (10 * u.keV)) ** -index * u.photon / (u.keV * u.s * u.cm**2)
        fluence = power_law(ein_center) * np.diff(edges) * exposure
        counts_fixed = rm_fixed.pulse_height_matrix @ fluence
        counts_ssw = rm_ssw.pulse_height_matrix @ fluence

        # photons arriving on the detector in each output bin (the input grid extends higher)
        incident = power_law(eout_center) * np.diff(edges_out) * exposure * area

        ax.stairs(incident.to_value(u.photon), edges_out.to_value(u.keV), color='gray', ls=':', label='incident photons')
        ax.stairs(counts_fixed.to_value(u.ct), edges_out.to_value(u.keV), label='default')
        ax.stairs(counts_ssw.to_value(u.ct), edges_out.to_value(u.keV), ls='--', label='ssw_compatible=True')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylabel('Photons, counts per bin')
        ax.set_title(f'{name}, index {index}, 60 s exposure')
        ax.legend()

        ratio = counts_ssw.to_value(u.ct) / counts_fixed.to_value(u.ct)
        ax_ratio.stairs(ratio, edges_out.to_value(u.keV), color='k')
        ax_ratio.axhline(1, color='gray', lw=0.5)
        ax_ratio.set_ylabel('SSW / default')
        ax_ratio.set_xlabel('Measured Energy [keV]')
    plt.show()

The differences are most visible near the boundaries. In the lowest channels,
photons above the output range can contribute spurious counts in SSW. This
effect is especially visible for the hard spectrum because the Be window
suppresses the true low-energy counts. Near the upper edge, the default
calculation includes Gaussian tails from peaks on both sides of the boundary.
The size of the difference depends on the energy grid and detector resolution.

The spilled photopeaks are clearer in the response to a single photon above the
output range. The default has no photopeak for a 120 keV photon, only its
Compton continuum (ending at the Compton edge near 38 keV) and the K-shell
escape peaks near 88-97 keV that land in range. SSW adds the
photopeak near the bottom of the output range, around 5 keV, increasing
the total counts in that column.

.. plot::
    :context: close-figs
    :include-source:

    high_index = np.searchsorted(edges.to_value(u.keV), 120) - 1
    unit = u.ct * u.cm**2 / u.photon

    fig, ax = plt.subplots()
    ax.semilogy(eout_center.to_value(u.keV), rm_fixed.eloss_matrix[:, high_index].to_value(unit), label='default')
    ax.semilogy(eout_center.to_value(u.keV), rm_ssw.eloss_matrix[:, high_index].to_value(unit), '--',
                label='ssw_compatible=True')
    ax.set_xlabel('Measured Energy [keV]')
    ax.set_ylabel('Counts per photon cm$^{-2}$')
    ax.set_title('Response to a 120 keV photon, above the output range')
    ax.legend()
    plt.show()
