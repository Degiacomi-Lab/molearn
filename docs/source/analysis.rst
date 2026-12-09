
Analysis
--------

.. autoclass:: molearn.analysis.MolearnAnalysis
   :members:

.. autoclass:: molearn.analysis.MolearnGUI

Paths in the latent space
^^^^^^^^^^^^^^^^^^^^^^^^^

A path connecting two points of a 2D latent space can be obtained in two ways:

* :func:`oversample <molearn.analysis.path.oversample>` samples a straight
  line. Since equal steps in the latent space do not correspond to equal
  structural changes,
  :func:`pullback_oversample <molearn.analysis.path.pullback_oversample>`
  can be used instead to space the samples so that consecutive decoded
  structures are separated by the same dRMSD.
* :func:`get_path <molearn.analysis.path.get_path>` runs an A* search on a
  surface evaluated on a grid (e.g. a DOPE score, see
  :func:`scan_dope <molearn.analysis.MolearnAnalysis.scan_dope>`). The cost
  of a path combines its length with the values of the surface it crosses,
  where ``steepness`` sets their relative weight (with ``steepness=0`` the
  surface is ignored) and ``prefer`` selects whether low or high values are
  favoured.

By default A* measures the length of a path in latent space units. If
``step_lengths`` is provided, the length of a path is instead the sum of the
lengths given for its steps between neighbouring grid cells.
:func:`pullback_step_lengths <molearn.analysis.path.pullback_step_lengths>`
(or :func:`scan_pullback_lengths <molearn.analysis.MolearnAnalysis.scan_pullback_lengths>`
for the grid of a ``MolearnAnalysis`` object) returns the dRMSD between the
structures decoded at neighbouring cells, so that the length of a path is the
structural change accumulated along it. With ``steepness=0`` the path is then
an approximation of a geodesic of the pull-back metric of the decoder, limited
by the resolution of the grid and by the eight directions a step can take.

.. code-block:: python

    step_lengths, xvals, yvals = MA.scan_pullback_lengths()
    path, values = get_path(start_idx, end_idx, surface.T, xvals, yvals,
                            steepness=0, step_lengths=step_lengths)

Surfaces of ``MolearnAnalysis`` are indexed as ``[y, x]``, whereas
``get_path`` indexes its landscape (and ``step_lengths``) as ``[x, y]``,
hence the transposition of the surface.

.. automodule:: molearn.analysis.path
   :members:

.. automodule:: molearn.analysis.plot
   :members: