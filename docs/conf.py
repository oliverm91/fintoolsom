"""Build the English manual from the checked-out package and executed recipes."""

import hashlib
import json
import re
from importlib.metadata import version as package_version
from pathlib import Path
from urllib.parse import urljoin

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
exclude_patterns = [
    "_build",
    "README.md",
    "**.ipynb_checkpoints",
]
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
html_css_files = ["manual.css", "search-palette.css"]
html_js_files = ["search-palette.js"]
html_favicon = "_static/mark.svg"
html_baseurl = "https://oliverm91.github.io/fintoolsom/"
html_show_copyright = False
html_show_sourcelink = False
html_copy_source = False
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


def export_examples(app, exception):
    """Publish only notebooks from this manual, with their checked outputs."""
    if exception or app.builder.name != "html" or app.config.nb_execution_mode == "off":
        return
    output = Path(app.outdir) / "_static" / "notebooks"
    output.mkdir(parents=True, exist_ok=True)
    for name in app.env.found_docs:
        if name not in {"start", "methodology/uf"} and not name.startswith("recipes/"):
            continue
        source = Path(app.outdir).parent / "jupyter_execute" / f"{name}.ipynb"
        book = json.loads(source.read_text(encoding="utf-8"))
        book["metadata"].pop("source_map", None)
        # Local guide links must also work when the file leaves the website.
        page = urljoin(app.config.html_baseurl, f"{name}.html")
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                if cell["execution_count"] is None:
                    raise ValueError(f"Unexecuted cell in {name}")
                cell["metadata"].pop("execution", None)
            else:
                cell["source"] = [
                    re.sub(
                        r"\]\(([^()]+)\.(?:md|rst)([#\w-]*)\)",
                        lambda m: f"]({urljoin(page, m[1] + '.html' + m[2])})",
                        line,
                    )
                    for line in cell["source"]
                    if "ft-download" not in line
                ]
        (output / source.name).write_text(json.dumps(book, indent=1), encoding="utf-8")


def setup(app):
    app.connect("build-finished", export_examples)
    app.connect("html-page-context", render_home)


def render_home(app, pagename, templatename, context, doctree):
    if pagename == "index":
        static_dir = Path(app.srcdir) / "_static"
        h = hashlib.sha256()
        for fname in (
            "home.css",
            "home-carousel.js",
            "search-palette.css",
            "search-palette.js",
        ):
            p = static_dir / fname
            if p.is_file():
                h.update(p.read_bytes())
        context["asset_v"] = h.hexdigest()[:8]
        return "home.html"
