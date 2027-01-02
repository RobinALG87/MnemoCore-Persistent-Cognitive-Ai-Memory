# OpenAI Codex — Project-Scoped Assisted Memory Review

This guide configures an **opt-in, explicit, proposal-only** memory review subagent for OpenAI Codex inside a single project repository using `mnemocore-mcp --memory-review assisted`.

## Host Tool Inheritance & Isolation Warning

Per [Codex subagents documentation](https://developers.openai.com/codex/subagents/), a `.codex/agents/<name>.toml` file defines role metadata and `developer_instructions`, **not** an isolated MCP firewall. A Codex subagent may inherit MCP servers and built-in shell/edit tools from its parent session.

To keep assisted memory review strictly bounded:

1. **Use a dedicated review-only parent config** (`.codex/config.toml`) when running reviews so only `[mcp_servers.mnemocore_review]` is enabled (without `--allow-write` and without `--allow-export`).
2. **Keep `mnemocore-mcp` defaults intact**: `--memory-review` defaults to `off`, meaning zero review tools exist unless explicitly enabled.
3. **If host tool isolation cannot be guaranteed** in a shared coding session, inspect a prefiltered batch in an isolated session rather than attaching general write tools alongside `mnemocore_review`.

## Host Credentials and Token Usage

- Assisted review runs inside your host Codex session using **your existing host credentials and token budget**.
- MnemoCore itself performs zero LLM or network calls.

## Enable (Project-Scoped Only)

1. Copy [`memory-reviewer.toml`](memory-reviewer.toml) into your repository at:

   ```text
   .codex/agents/memory-reviewer.toml
   ```

2. Populate `.mnemocore/review-approved-ids.txt` out-of-band with the memory IDs approved for review (newline-delimited or JSON array; without `--review-approved-file` or `--review-approved-ids`, zero notes are eligible because ordinary note metadata cannot self-approve), and add the dedicated read-only review server to your project `.codex/config.toml` (without `--allow-write` or `--allow-export`):

   Set `--workspace` to the one the notes were written in. Scopes are exact: a note saved without a workspace, or with other `--user` or `--agent` values than the server's, is not found. The server reads the database of the command line unless you add `--db`.

   ```toml
   [mcp_servers.mnemocore_review]
   command = "mnemocore-mcp"
   args = [
     "--workspace", "my-repo",
     "--memory-review", "assisted",
     "--review-approved-file", ".mnemocore/review-approved-ids.txt",
   ]
   env_vars = ["MNEMOCORE_DB"]  # passed on if you set it
   ```

3. Explicitly ask Codex to spawn the reviewer on demand (keep automatic delegation disabled):

   ```text
   Spawn memory-reviewer to run a proposal-only review of approved project memory notes using mnemocore_review.
   ```

## When Host Delegation Is Unavailable

- **No silent provider fallback:** MnemoCore never falls back to external LLM APIs or background network calls when subagent delegation is unavailable or disabled.
- Report delegation as unavailable clearly to the user and fall back to manual inspection via `mnemocore --db <path> --workspace <project> stats` / `recall`, or an explicit local `memory_review_next` batch review in your active session.

## Disable

1. Set `--memory-review off` (or remove the `[mcp_servers.mnemocore_review]` block from `.codex/config.toml`).
2. Optionally remove `.codex/agents/memory-reviewer.toml`.
3. Start a new Codex session so the review MCP endpoint is no longer loaded.

## Automatic Recall

[`recall-hook.example.json`](recall-hook.example.json) makes Codex search the memory for each prompt and give the matches to the model before it starts. It is separate from the review above, **experimental**, and off until you add it. The [plugin](../../docs/AGENT_MEMORY_INTEGRATIONS.md#2-plugins) has it already; use the example if you installed MnemoCore with `pip`, and not both.

1. Install MnemoCore 9.0.0 or later so that `mnemocore` is on `PATH`. Windows can refuse to start that program, because it is not signed. Then write `python -I -m mnemocore` in its place, if `python` on `PATH` is the one that you installed it in.
2. Merge the example into `.codex/hooks.json` in a trusted project, or into `~/.codex/hooks.json` for all projects.
3. Keep the command as it is, with `; exit 0` at the end. **A hook that ends with exit code 2 makes Codex reject the prompt**, and MnemoCore before 8.0.0, which does not know the command, ends that way. Codex ignores `args` in a hook.
4. Start Codex, review the new hook with `/hooks` and trust it. Codex skips new and changed hooks until you do.

`timeout` is in seconds. Codex replaces hook output above about 2,500 tokens with a preview; the default `--max-chars` of `2500` characters is well below that.

- **It reads the memory of your MCP server and the command line.** If you give one of them `--db`, `--tenant`, `--user`, `--agent` or `--workspace`, give it to all, or nothing is found. A relative path is read from the directory the hook runs in.
- **It costs tokens:** about 600 to 700 tokens of English for each prompt, up to about 900 of code, and the text stays in the conversation. That pays only where it replaces searches that the agent would have made. `--max-chars` and `--limit` lower it.
- **Stored text enters the conversation without the agent asking for it.** It is marked as untrusted data, but do not use the hook with a scope that untrusted sources write to.
- **It never stops a prompt.** If something fails, the prompt is sent without memories.
- **The memory tools still work.** The hook shows what matches the prompt; the agent can search for more.

To turn it off, remove the `UserPromptSubmit` entry from `hooks.json`. All options are in the [CLI reference](../../docs/CLI.md#recall-hook).
