"""The web console served by ``tenet serve``: a home page at ``/ui`` and a live task graph at ``/ui/graph``.

- ``/ui`` explains what the harness does (with an animated example of a research graph). Once given the API
  token, it lists the server's agents and recent runs and starts new research runs.
- ``/ui/graph#<run_id>`` follows a run live: the task graph with its dependencies, the planning rounds, the
  activity feed, plan review, and the answer as it streams. ``#<run_id>/<task>`` opens the nested graph of a
  deep task.

Every asset is static and public: none of them holds data. The browser asks for the token, keeps it in
``sessionStorage`` and sends it in the ``Authorization`` header, never in a URL. Run data comes from models
and tools, so the scripts only ever set ``textContent``. The CSP forbids inline scripts and inline styles.
"""

from importlib.resources import files

_ASSETS = files(__package__).joinpath("assets")


def _read(name: str) -> str:
    return _ASSETS.joinpath(name).read_text(encoding="utf-8")


HOME_PAGE = _read("index.html")
GRAPH_PAGE = _read("graph.html")
STYLESHEET = _read("app.css")
COMMON_SCRIPT = _read("common.js")
HOME_SCRIPT = _read("home.js")
GRAPH_SCRIPT = _read("graph.js")

CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)

PAGES = {"/ui": HOME_PAGE, "/ui/graph": GRAPH_PAGE}
"""HTML pages by path; served with ``CONTENT_SECURITY_POLICY``."""

ASSETS = {
    "/ui/app.css": (STYLESHEET, "text/css"),
    "/ui/common.js": (COMMON_SCRIPT, "text/javascript"),
    "/ui/home.js": (HOME_SCRIPT, "text/javascript"),
    "/ui/graph.js": (GRAPH_SCRIPT, "text/javascript"),
}
"""Stylesheet and scripts by path, with their media types."""

__all__ = ["ASSETS", "CONTENT_SECURITY_POLICY", "GRAPH_PAGE", "GRAPH_SCRIPT", "HOME_PAGE", "PAGES"]
