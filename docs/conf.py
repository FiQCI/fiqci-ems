import os
import sys

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "FiQCI EMS"
copyright = "2026, FiQCI"
author = "FiQCI"
release = "0.2.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
	"sphinx.ext.autodoc",
	"sphinx.ext.coverage",
	"sphinx.ext.napoleon",
	"sphinx.ext.autosummary",
	"myst_nb",
	"sphinx_design",
]

autodoc_default_options = {
	"members": True,
	"member-order": "bysource",
	"special-members": "__init__",
	"undoc-members": False,
	"show-inheritance": True,
	"private-members": False,
}

autosummary_generate = True
autosummary_ignore_patterns = []

templates_path = ["_templates"]
exclude_patterns = [
	"_build",
	"Thumbs.db",
	".DS_Store",
	"jupyter_execute",
	".jupyter_cache",
	"build",
	"test",
	".venv",
	"docs-venv",
]

source_suffix = {".rst": "restructuredtext", ".ipynb": "myst-nb", ".md": "myst-nb"}

myst_enable_extensions = ["amsmath", "dollarmath"]

# Generate implicit anchors for headings up to h4 so the guides' in-page ](#section) links resolve.
myst_heading_anchors = 4

nb_execution_mode = "cache"

add_module_names = False

sys.path.insert(0, os.path.abspath("../src"))

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_theme_options = {"collapse_navigation": True}
html_logo = "_static/images/FiQCI-logo-nobg.png"
html_favicon = "_static/images/FiQCI-logo-nobg.png"
html_title = "FiQCI EMS"
html_baseurl = "https://fiqci.fi/fiqci-ems/docs/"
html_static_path = ["_static"]


def _add_matomo(app):
	"""Load the FiQCI Matomo Tag Manager container when its env vars are set."""
	url = os.environ.get("MATOMO_URL")
	container = os.environ.get("MATOMO_TAG_MANAGER_CONTAINER")
	if not (url and container):
		return
	app.add_js_file(
		None,
		body=(
			"var _mtm = window._mtm = window._mtm || [];"
			"_mtm.push({'mtm.startTime': new Date().getTime(), 'event': 'mtm.Start'});"
			"var d = document, g = d.createElement('script'), "
			"s = d.getElementsByTagName('script')[0];"
			f"g.async = true; g.src = 'https://{url}/js/container_{container}.js';"
			"s.parentNode.insertBefore(g, s);"
		),
	)


def setup(app):
	_add_matomo(app)
