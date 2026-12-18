# Configuration file for the Sphinx documentation builder.

import os
import sys

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(DOCS_DIR, '..', '..'))
sys.path.insert(0, REPO_DIR)

#autodoc imports the package to read the docstrings. If that import fails, autodoc only emits
#warnings and the build "succeeds" with empty API pages, so import it here to fail loudly instead.
import Vaanam


def run_apidoc(_):
    #Write one page per (sub)module of the package into api/. This directory is generated on
    #every build (and git-ignored), so new modules show up without editing any .rst files.
    from sphinx.ext import apidoc

    apidoc.main(['--force', '--separate', '--module-first', '--maxdepth', '6',
                 '-o', os.path.join(DOCS_DIR, 'api'),
                 os.path.join(REPO_DIR, 'Vaanam'),
                 os.path.join(REPO_DIR, 'Vaanam', '_version.py')])


def setup(app):
    app.connect('builder-inited', run_apidoc)

# -- Project information

project = 'Vaanam'
copyright = '2026, Anbajagane'
author = 'Dhayaa Anbajagane'

# -- General configuration

extensions = [
    'sphinx.ext.duration',
    'sphinx.ext.doctest',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',  # optional: for Google-style and NumPy-style docstrings
    'sphinx.ext.viewcode',  # optional: to include links to the source code
]

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'sphinx': ('https://www.sphinx-doc.org/en/master/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'astropy': ('https://docs.astropy.org/en/stable/', None),
    'healpy': ('https://healpy.readthedocs.io/en/latest/', None),
    'joblib': ('https://joblib.readthedocs.io/en/stable/', None),
}
intersphinx_disabled_domains = ['std']

autodoc_member_order = "bysource"

#Render numpy-style "Methods" sections as a plain list. By default napoleon turns each entry into a
#method directive, which duplicates the method autodoc already documents from its own docstring.
napoleon_custom_sections = [('Methods', 'params_style')]

templates_path = ['_templates']

# -- Options for HTML output
html_theme = 'sphinx_rtd_theme'

# -- Options for EPUB output
epub_show_urls = 'footnote'