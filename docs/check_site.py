"""Check the rendered Pages artifact without contacting external websites."""

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = set()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.ids.add(value)
            if key in {"href", "src", "action"} and value:
                self.links.add(value)


def check(root):
    pages = {path: Page(path) for path in root.rglob("*.html")}
    if root / "index.html" not in pages:
        raise SystemExit(f"No index.html at {root}")
    count = 0
    broken = []
    for source, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            count += 1
            target = (
                (source.parent / unquote(url.path)).resolve() if url.path else source
            )
            if not target.is_relative_to(root) or not target.is_file():
                broken.append((source, link))
            elif (
                url.fragment
                and target in pages
                and unquote(url.fragment) not in pages[target].ids
            ):
                broken.append((source, link))
    for source, link in sorted(broken):
        print(f"{source.relative_to(root)} -> {link}")
    if broken:
        raise SystemExit(f"{len(broken)} broken local references")
    print(f"Verified {count} local references across {len(pages)} pages.")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
