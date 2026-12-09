# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
sys.path.insert(0, os.path.abspath('../../src'))
sys.path.insert(0, os.path.abspath('../../src/molearn'))

# -- Project information -----------------------------------------------------

project = 'molearn'
copyright = '2021, S. C. Musson, M. T. Degiacomi'
author = ' S. C. Musson, M. T. Degiacomi'

# The full version, including alpha/beta/rc tags
release = '2.0.4'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.autodoc',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.viewcode',
    'sphinx.ext.githubpages']

# Packages that are not installed when building the documentation.
# The docstrings are read from the molearn source, so these are only imported, never run.
autodoc_mock_imports = ['torch',
    'openmm',
    'torchexposedintegratorplugin',
    'pdbfixer',
    'modeller',
    'iotbx',
    'mmtbx',
    'scitbx',
    'MDAnalysis',
    'mdtraj',
    'biobox',
    'geomloss',
    'scipy',
    'sklearn',
    'pandas',
    'matplotlib',
    'seaborn',
    'plotly',
    'ipywidgets',
    'IPython',
    'nglview',
    'tkinter',
    'tqdm']

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = 'sphinx'

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinxdoc'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []


# -- Options for HTMLHelp output ------------------------------------------

# Output file base name for HTML help builder.
htmlhelp_basename = 'molearndoc'

# -- Options for Texinfo output -------------------------------------------
add_module_names = False
autoclass_content="both"
