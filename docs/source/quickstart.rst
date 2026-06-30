Quickstart
==========

This section demonstrates a minimal working example of CRAIC.

The goal is to compute gamma-ray and neutrino emission from a
supernova remnant interacting with a molecular cloud.

Minimal example
---------------

First, import the main model:

.. code-block:: python

   from craic.SNR_Cloud_Flux import SNR_Cloud_Flux

Create the model instance:

.. code-block:: python

   model = SNR_Cloud_Flux()

Compute the emission for a representative system:

.. code-block:: python

   Eg, phi_gamma, phi_nu, phi_nue, phi_numu, phi_nutau = model.compute_flux(
    nh2=100 * u.cm**-3,      # cloud density [cm^-3]
    dist=50 * u.pc,      # distance between SNR and cloud [pc]
    age=2e4 * u.yr      # SNR age [yr]
   )

Plot the output:

.. code-block:: python

   plt.loglog(Eg, Eg*Eg*(phi_gamma),label=r'$\gamma$')
   plt.loglog(Eg, Eg*Eg*(phi_nu),label=r'$\nu$')
   plt.loglog(Eg, Eg*Eg*(phi_nue),label=r'$\nu_e$')
   plt.loglog(Eg, Eg*Eg*(phi_numu),label=r'$\nu_\mu$')
   plt.loglog(Eg, Eg*Eg*(phi_nutau),label=r'$\nu_\tau$')
   plt.ylim(1e-14,1e-12)
   plt.xlim(0.001,100.)
   plt.xlabel(r"$E_{\gamma}$ [TeV]")
   plt.ylabel(r"$E^2$dN/dE [TeV cm$^{-2}$ s$^{-1}$]")
   plt.legend()
   plt.tight_layout()

.. image:: /_static/quickstart_tutorial.png


This calculation models:

- cosmic-ray acceleration in a supernova remnant
- escape and diffusion into the interstellar medium
- propagation into a molecular cloud
- hadronic interactions producing gamma rays and neutrinos

using a lightweight class only.

To learn more:

- Explore other tutorials in the Tutorials section
- Browse the API reference for all modules
