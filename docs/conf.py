"""Build the English manual from the checked-out package and executed recipes."""

from importlib.metadata import version as package_version

project = "fintoolsom"
language = "en"
release = package_version(project)
extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
]
exclude_patterns = ["_build", "**.ipynb_checkpoints", "curve-redesign-plan.md"]
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 90
nb_execution_show_tb = True
autodoc_typehints = "signature"
autodoc_member_order = "bysource"
autodoc_inherit_docstrings = False
add_module_names = False
python_use_unqualified_type_names = True
templates_path = ["_templates"]
html_theme = "furo"
html_title = project
html_static_path = ["_static"]
html_css_files = ["manual.css"]
html_favicon = "_static/mark.svg"
html_baseurl = "https://oliverm91.github.io/fintoolsom/"
html_show_copyright = False
html_show_sourcelink = False
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#006450",
        "color-brand-content": "#006450",
        "color-sidebar-background": "#f3f6f2",
        "color-foreground-primary": "#142f30",
        "color-background-primary": "#fefffc",
        "color-background-secondary": "#eef5f0",
        "font-stack": 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        "font-stack--monospace": '"SFMono-Regular", Consolas, monospace',
    },
    "dark_css_variables": {
        "color-brand-primary": "#7ce6bf",
        "color-brand-content": "#7ce6bf",
        "color-sidebar-background": "#0a2123",
        "color-background-primary": "#0e292b",
        "color-background-secondary": "#183637",
    },
}
