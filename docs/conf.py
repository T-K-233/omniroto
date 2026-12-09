import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

project = "roto"
author = "the roto authors"
release = re.search(r'^__version__ = "(.+)"$', (ROOT / "src/roto/__init__.py").read_text(), re.M).group(1)
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "contents"
exclude_patterns = ["_build"]

myst_heading_anchors = 3

autodoc_typehints = "both"
autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

html_theme = "sphinx_book_theme"
html_title = f"roto {release}"
html_theme_options = {"show_toc_level": 2}
copybutton_exclude = ".linenos, .gp, .go"


def outside_links(app, docname: str, source: list[str]) -> None:
    source[0] = re.sub(r"\[[^\]]+\]\(\.\./([^)]+)\)", r"`\1`", source[0])


def setup(app):
    app.connect("source-read", outside_links)
