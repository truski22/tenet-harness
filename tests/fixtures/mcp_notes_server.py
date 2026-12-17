"""A tiny MCP server used by the tests: in-process, over stdio (``python mcp_notes_server.py``) or HTTP."""

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent
from pydantic import BaseModel


class Note(BaseModel):
    id: int
    text: str


def build() -> FastMCP:
    server = FastMCP("notes")
    notes: list[Note] = []

    @server.tool(description="Store a note and return it.")
    def add_note(text: str, tags: list[str] | None = None) -> Note:
        note = Note(id=len(notes) + 1, text=text)
        notes.append(note)
        return note

    @server.tool(description="Every stored note.")
    def list_notes() -> list[Note]:
        return list(notes)

    @server.tool(name="search.notes", description="Notes containing a word.")
    def search(word: str, limit: int = 10) -> str:
        found = [n.text for n in notes if word in n.text][:limit]
        return "\n".join(found) or "nothing found"

    @server.tool(description="Always fails.")
    def explode() -> str:
        raise ValueError("the notes service is down")

    @server.tool(description="Returns mixed content.")
    def snapshot() -> list[TextContent | ImageContent]:
        return [
            TextContent(type="text", text="two items"),
            ImageContent(type="image", data="aGk=", mimeType="image/png"),
        ]

    @server.tool(description="Sleeps longer than any test timeout.")
    async def slow(seconds: float) -> str:
        import anyio

        await anyio.sleep(seconds)
        return "done"

    return server


if __name__ == "__main__":
    build().run("stdio")
