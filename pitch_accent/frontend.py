"""Assets for the local server and the portable review pages."""

from pathlib import Path

STATIC = Path(__file__).with_name("static")


def offline_page(filename):
    """Embed the shared controls so reviewers need neither the server nor a network."""
    html = (STATIC / filename).read_text(encoding="utf-8")
    styles = (STATIC / "redline.css").read_text(encoding="utf-8")
    return html.replace("/* REDLINE */", styles)
