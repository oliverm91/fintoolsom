# Maintaining the English manual

The Sphinx site uses Furo, MyST-NB and the repository's Python package.
Run all commands from the repository root. The documentation dependencies
live in the `docs` group and do not ship with the library.

## Preview locally

If the HTML already exists, skip straight to the server command.

```powershell
uv sync --locked --group docs
uv run --no-sync pytest -n 0 -q --doctest-modules src/fintoolsom
uv run --no-sync sphinx-build -d docs/_build/doctrees -E -a -W --keep-going -b html docs docs/_build/html
uv run --no-sync python docs/check_site.py docs/_build/html
uv run --no-sync python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html
```

Open [the local site](http://127.0.0.1:8000/) and stop the server with Ctrl+C.
Opening `docs/_build/html/index.html` directly works for reading. Serve over
HTTP to exercise search and downloads. Equation rendering uses the MathJax CDN.
No GitHub account or tag is needed for the local build.

## Edit and verify

- Add pages to the table of contents in `index.md`. The landing page uses
  `_templates/home.html` and shows the BTP settlement checked in `start.md`.
- Keep runnable Python in `start.md`, `methodology/uf.md` and `recipes/*.md`. Each file starts
  with a fresh kernel and its cells run top to bottom. Include numerical
  assertions. New recipes need a download link pointing to
  `../_static/notebooks/<filename>.ipynb`.
- Keep notebook inputs and market data in the checkout. The USD hedge
  uses `market_checks/main.py` and `market_checks/quotes.json`. If the snapshot changes,
  independently check the quoted levels, numerical tolerances and accompanying text.
- Edit API selection in `api/*.rst` and maintain docstrings in `src/`.
  Maintain release notes separately in the repository's `CHANGELOG.md`.
- Use the full commands above before publishing. The clean build executes
  all examples, treats Sphinx warnings as errors and exports the executed
  notebooks into the HTML artifact. The checker verifies local files, links,
  anchors and download targets. External destinations are skipped.

## Publish on GitHub Pages

In the repository, open **Settings → Pages → Build and deployment** and
select **GitHub Actions** as the source. Check the visibility of the Pages
site before publishing the example market data and outputs.

The [Documentation workflow](../.github/workflows/docs.yml) builds and
checks pull requests with read-only permissions. A push to `main` or a
manual run on `main` also deploys the checked HTML to
[GitHub Pages](https://oliverm91.github.io/fintoolsom/).
The deploy job alone receives Pages write and OIDC permissions.

No release or tag is required. The separate
[PyPI workflow](../.github/workflows/publish.yml) runs its publish job
only for a published GitHub release that is not marked as a prerelease.
Tags affect the package version computed by hatch-vcs.
