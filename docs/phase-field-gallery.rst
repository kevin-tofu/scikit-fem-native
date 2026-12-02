Phase-field gallery
===================

These videos were generated with ``kktkit``'s transient drivers. Standalone
versions now live in ``tutorials/phase-field`` and use the same finite-element
assembly with a small SciPy Newton loop, without importing ``kktkit``.

Cahn--Hilliard phase separation
-------------------------------

The conserved phase separates into two preferred concentrations while the
closed-domain total mass stays constant. The animation uses a backward-Euler
time integrator and no-flux boundaries.

.. raw:: html

   <video controls loop muted playsinline preload="metadata" width="100%" poster="_static/images/cahn-hilliard-2d.png">
     <source src="_static/videos/cahn-hilliard-2d.mp4" type="video/mp4">
   </video>

.. image:: _static/images/cahn-hilliard-2d.png
   :alt: Final Cahn--Hilliard phase-separation field
   :width: 60%
   :align: center

The video was generated with a 40-by-40 triangular mesh, 60 time steps, and a
fixed random seed. The standalone tutorial uses the same setup and conserves
phase mass to solver tolerance.

.. code-block:: bash

   PYTHONPATH=python python tutorials/phase-field/cahn_hilliard_native.py \
     --output docs/_static/images/cahn-hilliard-2d.png \
     --animation-output docs/_static/videos/cahn-hilliard-2d.mp4

MP4 generation requires FFmpeg.

The standalone tutorial and its shared Newton/animation helpers are described
in ``tutorials/phase-field/README.md``.

Anisotropic dendrite growth
---------------------------

The solid fraction grows with six-fold interfacial anisotropy. Latent heat
raises the temperature near the interface and slows further growth. The
displayed animation isolates the solid-fraction field from the coupled
phase-and-temperature result.

.. raw:: html

   <video controls loop muted playsinline preload="metadata" width="100%" poster="_static/images/solidification-2d-wide-phase.jpg">
     <source src="_static/videos/solidification-2d-wide-phase.mp4" type="video/mp4">
   </video>

.. image:: _static/images/solidification-2d-wide-phase.jpg
   :alt: Solid fraction in a six-fold dendrite growth simulation
   :width: 60%
   :align: center

The coupled phase-and-temperature model uses six-fold anisotropy and latent
heat. Its standalone driver is ``tutorials/phase-field/solidification_native.py``.

A small damped Newton solver and plotting helpers are shared by both standalone
tutorials in ``tutorials/phase-field/phase_field_tutorials_shared.py``.
