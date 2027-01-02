# Claude Code — Project-Scoped Assisted Memory Review

This guide configures an **opt-in, explicit, proposal-only** memory review subagent inside a single project repository using `mnemocore-mcp --memory-review assisted`.

> **Config note:** [`integrations/claude_code/mcp_config.json`](mcp_config.json) is the standard read-only `mnemocore-mcp` config. For assisted review, add [`mcp.review.example.json`](mcp.review.example.json) as a separate server entry. Do **not** use global `~/.claude/` hooks for assisted memory review. The optional hook under [Automatic Recall](#automatic-recall) only reads and has nothing to do with the review.

## What Assisted Review Does

- Runs **only when you explicitly ask** Claude Code to invoke `@memory-reviewer`.
- Exposes **only three review tools** on a dedicated `mnemocore_review` stdio MCP connection:
  - `memory_maintenance_status`
  - `memory_review_next`
  - `memory_review_submit`
- Inspects **only explicitly out-of-band approved project notes** (`--review-approved-file` or `--review-approved-ids`) inside the configured `--tenant`, `--user`, `--agent`, and `--workspace` scope. Ordinary note writes cannot self-approve via metadata.
- Returns **evidence-backed suggestions only** (`possible_conflict`, `stale_note`, `duplicate_note`, `clarification_needed`). Source memories, utility counters, and retirement state are never modified automatically.

## Host Credentials, Token Usage, and Isolation

- Assisted review runs inside your host Claude Code session using **your existing host credentials and token budget**. MnemoCore itself makes zero LLM or network calls.
- Keep `mcp.review.example.json` free of `--allow-write` and `--allow-export` so the review MCP server cannot expose general write or export tools.
- Verify Claude Code subagent tool isolation in your environment (see [Claude Code subagents documentation](https://code.claude.com/docs/en/sub-agents)); do not expose general memory-writing MCP servers inside a review-only workflow unless you intentionally allow parent access.

## Enable (Project-Scoped Only)

1. Ensure `mnemocore-mcp` is installed in your project environment (or invoke `python -m mnemocore.mcp.v3_stdio` with `PYTHONPATH=src`).
2. Copy [`memory-reviewer.md`](memory-reviewer.md) into your repository at:

   ```text
   .claude/agents/memory-reviewer.md
   ```

3. Merge [`mcp.review.example.json`](mcp.review.example.json) into your **project-root `.mcp.json`**, populate `.mnemocore/review-approved-ids.txt` out-of-band with the memory IDs approved for review (newline-delimited or JSON array; omit it to default to zero approved notes), and set `--workspace` to the one the notes were written in. Scopes are exact: a note saved without a workspace, or with other `--user` or `--agent` values than the server's, is not found. The server reads the database of the command line unless you add `--db`.

   Example:

   ```json
   {
     "mcpServers": {
       "mnemocore_review": {
         "command": "mnemocore-mcp",
         "args": [
           "--workspace", "my-repo",
           "--memory-review", "assisted",
           "--review-approved-file", ".mnemocore/review-approved-ids.txt"
         ]
       }
     }
   }
   ```

4. Explicitly invoke a review in Claude Code when desired:

   ```text
   Use the @memory-reviewer subagent to review approved project memory notes and summarize any suggested cleanups.
   ```

## When Host Delegation Is Unavailable

- **No silent provider fallback:** MnemoCore never falls back to external LLM APIs or background network calls when subagent delegation is unavailable or disabled.
- Report delegation as unavailable clearly to the user and fall back to manual inspection via `mnemocore --db <path> --workspace <project> stats` / `recall`, or an explicit local `memory_review_next` batch review in your active session.

## Disable

1. Set `--memory-review off` (or remove `--memory-review`) or delete the `mnemocore_review` entry from the project `.mcp.json`.
2. Optionally remove `.claude/agents/memory-reviewer.md`.
3. Restart Claude Code so MCP servers reload without the review tools.

## Automatic Recall

[`recall-hook.example.json`](recall-hook.example.json) makes Claude Code search the memory for each prompt and give the matches to the model before it starts. It is separate from the review above, **experimental**, and off until you add it. The [plugin](../../docs/AGENT_MEMORY_INTEGRATIONS.md#2-plugins) has it already; use the example if you installed MnemoCore with `pip`, and not both.

1. Install MnemoCore 9.0.0 or later so that `mnemocore` is on `PATH`. Windows can refuse to start that program, because it is not signed. Then write `python -I -m mnemocore` in its place, if `python` on `PATH` is the one that you installed it in.
2. Merge the example into `.claude/settings.json` in your project, or `.claude/settings.local.json` to keep it to yourself.
3. Keep the command as it is: one line that ends with `; exit 0`, and no `args`. With `args`, Claude Code starts the program without a shell, and then nothing runs the `exit 0`. **A hook that ends with exit code 2 makes Claude Code reject the prompt**, and MnemoCore before 8.0.0, which does not know the command, ends that way.

[`session-brief-hook.example.json`](session-brief-hook.example.json) does the same once, at the start of a session, with your pinned blocks and standing rules. It prints nothing if there are none.

`timeout` is in seconds. If the search takes longer, the prompt is sent without memories. Claude Code shows the model at most 10,000 characters from a hook and replaces longer output with a preview; `--max-chars` cannot be set above that.

- **It reads the memory of your MCP server and the command line.** If you give one of them `--db`, `--tenant`, `--user`, `--agent` or `--workspace`, give it to all, or nothing is found. A relative path is read from the directory Claude Code is in at the moment.
- **It costs tokens:** about 600 to 700 tokens of English for each prompt, up to about 900 of code, and the text stays in the conversation. That pays only where it replaces searches that the agent would have made. A memory is printed once in a session and then only named (`--no-session-filter` turns that off). Claude Code also runs it for turns it starts itself, such as `/loop`, scheduled tasks and reports from background agents. `--max-chars` and `--limit` lower the cost.
- **Stored text enters the conversation without the agent asking for it.** It is marked as untrusted data, but do not use the hook with a scope that untrusted sources write to.
- **It never stops a prompt.** If something fails, the prompt is sent without memories.
- **The memory tools still work.** The hook shows what matches the prompt; the agent can search for more.

To turn it off, remove the `UserPromptSubmit` entry from the settings file. All options are in the [CLI reference](../../docs/CLI.md#recall-hook).
