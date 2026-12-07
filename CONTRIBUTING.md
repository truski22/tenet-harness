# Contributing

```bash
uv sync --extra integrations --extra openai --extra anthropic
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg   # optional
scripts/check.sh                                                          # every CI gate, locally
```

Branch naming, commit conventions, the pull request flow and the list of CI gates are described in
[AGENTS.md](AGENTS.md); they apply to people and to coding agents alike.
