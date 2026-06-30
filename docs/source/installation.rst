Installation
============

CRAIC is currently distributed as a development package via GitHub.
It is designed to be installed from source.

Requirements
------------

CRAIC requires Python ≥ 3.8 and the following core dependencies:

- numpy
- scipy
- astropy
- matplotlib

Additional dependencies are required for documentation building:

- sphinx
- nbsphinx
- ipykernel
- sphinx-rtd-theme

Development installation
------------------------

To install CRAIC locally, clone the repository and install in editable mode:

.. code-block:: bash

   git clone https://github.com/cosmicray-craic/craic
   cd craic
   pip install -e .

This allows changes to the source code to be immediately reflected
without reinstalling the package.

Testing the installation
------------------------

To verify that CRAIC is installed correctly:

.. code-block:: bash

   python -c "import craic; print('CRAIC import successful')"

Future installation method
--------------------------

A PyPI release will be provided in a future version:

.. code-block:: bash

   pip install craic