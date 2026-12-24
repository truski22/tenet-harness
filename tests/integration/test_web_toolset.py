"""The research web toolset against a local HTTP server: extraction, redirects, limits and SSRF guards."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from tenet_harness import Registry, RunRequest, Runtime, Store
from tenet_harness.dynamic import BlockedURL, PageFetcher, ResearchAgent, SearchHit, Worker, web_toolset
from tenet_harness.dynamic.web import html_to_text
from tenet_harness.testing import ScriptedProvider

PAGE = b"""<!doctype html><html><head><title>Heat &amp; pumps</title><style>p{color:red}</style>
<script>alert('x')</script></head><body><h1>Market</h1><p>Sales grew   12%.</p><svg><text>no</text></svg>
<ul><li>Spain</li><li>Norway</li></ul></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        routes = {
            "/page": (200, "text/html; charset=utf-8", PAGE),
            "/plain": (200, "text/plain", b"x" * 5000),
            "/image": (200, "image/png", b"\x89PNG"),
        }
        if self.path == "/moved":
            self._redirect("/page")
        elif self.path == "/away":
            port = self.server.server_address[1]
            self._redirect(f"http://localhost:{port}/page")
        elif self.path == "/loop":
            self._redirect("/loop")
        elif self.path in routes:
            status, kind, body = routes[self.path]
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def _redirect(self, location):
        self.send_response(302)
        self.send_header("Location", location)
        self.end_headers()


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def fetch_tool(toolset):
    return next(tool for tool in toolset.tools if tool.name == "fetch_page")


def call(toolset, url):
    tool = fetch_tool(toolset)
    return tool.execute(None, tool.schema(url=url))


def test_pages_are_read_as_text_with_their_source(site):
    result = call(web_toolset(allow_private=True), f"{site}/page")
    assert result.status == "success"
    assert result.data["title"] == "Heat & pumps"
    assert result.data["text"] == "Market\nSales grew 12%.\nSpain\nNorway"
    assert [(s.ref, s.title) for s in result.sources] == [(f"{site}/page", "Heat & pumps")]


def test_redirects_are_followed_and_checked_hop_by_hop(site):
    moved = call(web_toolset(allow_private=True), f"{site}/moved")
    assert moved.status == "success" and moved.data["url"] == f"{site}/page"
    away = call(web_toolset(allow=["127.0.0.1"], allow_private=True), f"{site}/away")
    assert away.status == "error" and away.message == "Not fetched: localhost is not in the allowed hosts."
    loop = call(web_toolset(allow_private=True), f"{site}/loop")
    assert loop.message == "Not fetched: more than 5 redirects."


def test_limits_and_content_types(site):
    small = web_toolset(fetcher=PageFetcher(allow_private=True, max_bytes=100))
    text = call(small, f"{site}/plain").data["text"]
    assert text == "x" * 100 + "\n[truncated]"
    image = call(web_toolset(allow_private=True), f"{site}/image")
    assert image.status == "error" and image.message == "Not fetched: image/png is not a text page."
    missing = call(web_toolset(allow_private=True), f"{site}/nothing")
    assert missing.message == "The page answered HTTP 404."


def test_private_addresses_schemes_and_unreachable_hosts_are_refused(site):
    assert (
        call(web_toolset(), f"{site}/page").message
        == "Not fetched: 127.0.0.1 resolves to a non-public address."
    )
    assert call(web_toolset(), "file:///etc/passwd").message == (
        "Not fetched: only http and https URLs can be fetched, not file ones."
    )
    assert call(web_toolset(), "http:///nohost").message == "Not fetched: the URL has no host."
    closed = site.rsplit(":", 1)[0] + ":1"
    assert call(web_toolset(allow_private=True), f"{closed}/x").message.startswith(
        "The page could not be reached"
    )


def test_host_checks_use_the_resolver():
    def public(host):
        return ["93.184.216.34"]

    def unknown(host):
        raise OSError("no such host")

    PageFetcher(resolver=public).check("https://example.org/a")
    with pytest.raises(BlockedURL, match=r"example\.org does not resolve"):
        PageFetcher(resolver=unknown).check("https://example.org/a")
    with pytest.raises(BlockedURL, match="resolves to a non-public address"):
        PageFetcher(resolver=lambda host: ["10.0.0.7"]).check("https://intranet.example.org/")
    with pytest.raises(BlockedURL, match="is not in the allowed hosts"):
        PageFetcher(allow=("*.gov",), resolver=public).check("https://example.org/")
    PageFetcher(allow=("*.gov",), resolver=public).check("https://stats.example.gov/")


class FakeSearch:
    def __init__(self, fail=False):
        self.fail, self.queries = fail, []

    def search(self, query, limit):
        if self.fail:
            raise RuntimeError("quota")
        self.queries.append((query, limit))
        return [SearchHit(f"https://r{i}.test", f"Result {i}", "...") for i in range(limit + 3)]


def test_search_backend_results_come_with_sources():
    toolset = web_toolset(search=FakeSearch(), search_results=2)
    assert [tool.name for tool in toolset.tools] == ["search_web", "fetch_page"] and toolset.external
    search = toolset.tools[0]
    result = search.execute(None, search.schema(query="heat pumps"))
    assert [hit["url"] for hit in result.data] == ["https://r0.test", "https://r1.test"]
    assert [s.ref for s in result.sources] == ["https://r0.test", "https://r1.test"]
    failing = web_toolset(search=FakeSearch(fail=True)).tools[0]
    assert failing.execute(None, failing.schema(query="x y")).message == "Search failed (RuntimeError)."
    assert [tool.name for tool in web_toolset().tools] == ["fetch_page"]


def test_html_to_text_handles_entities_and_nesting():
    assert html_to_text("<title>A&eacute;</title><div>One<br>two &lt;3</div><noscript>x</noscript>") == (
        "Aé",
        "One\ntwo <3",
    )


def test_a_research_worker_reads_pages_and_the_answer_lists_them(site, tmp_path):
    def responder(call):
        if call.role == "planner":
            if "No tasks yet." in call.text:
                return json.dumps({"tasks": [{"id": "market", "question": "What does the page say?"}]})
            return json.dumps({"done": True})
        if call.role == "synthesis":
            return "Sales grew 12% [market]."
        if not call.tool_results:
            url = f"{site}/moved"
            return AIMessage(
                content="", tool_calls=[{"id": "f1", "name": "fetch_page", "args": {"url": url}}]
            )
        page = json.loads(call.tool_results[-1])
        assert page["untrusted_data"] is True  # page text reaches the model marked as data
        return page["data"]["text"]

    agent = ResearchAgent(
        "research",
        "Research",
        "",
        (web_toolset(allow=["127.0.0.1"], allow_private=True),),
        lambda ctx: SystemMessage(content="Research."),
        workers=(Worker("reader", "Reads pages", ("web",)),),
        list_sources=True,
    )
    registry = Registry()
    registry.register(agent)
    runtime = Runtime(registry, ScriptedProvider(responder), Store(tmp_path / "r.sqlite"))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research the page"))
        assert runtime.wait("r1", 20)
        reply = runtime.store.run("r1")["reply"]
    finally:
        runtime.close()
    assert reply == f"Sales grew 12% [market].\n\nSources:\n- [market] {site}/page — Heat & pumps"
