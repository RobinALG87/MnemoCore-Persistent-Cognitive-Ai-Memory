"""MnemoCore stores, finds and answers without touching the network."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Runs in its own process: an audit hook cannot be taken away again. It sees every
# socket that Python code opens and every name it looks up, whichever library asks.
_BLOCK_NETWORK = """
import io, json, socket, sys

attempts = []
event_loop_pipe = False


def refuse_network(event, args):
    if event.startswith("socket.") and not event_loop_pipe:
        attempts.append(event)
        raise RuntimeError("blocked: " + event)


def socketpair(*args, **kwargs):
    # asyncio wakes its own event loop through a pair of connected sockets.
    global event_loop_pipe
    event_loop_pipe = True
    try:
        return real_socketpair(*args, **kwargs)
    finally:
        event_loop_pipe = False


real_socketpair, socket.socketpair = socket.socketpair, socketpair
sys.addaudithook(refuse_network)
"""

_USE_MEMORY = """
from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.cli.v3_cli import main as command
from mnemocore.hybrid import SyncHybridMemoryRuntime
from mnemocore.mcp.v3_stdio import main as mcp_server

db = sys.argv[1]
scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
question = "Which port does the staging server use?"
with SyncAgentMemory.open(db, scope=scope) as memory:
    saved = memory.remember("The staging server uses port 8080.", kind=MemoryKind.FACT)
with SyncHybridMemoryRuntime.open(db, scope=scope) as runtime:
    recalled = [hit.memory.id for hit in runtime.recall(scope, question)]

hook = io.StringIO()
event = {"hook_event_name": "UserPromptSubmit", "prompt": question}
hook_code = command(
    ["--db", db, "recall-hook"],
    stdout=hook,
    stderr=sys.stderr,
    stdin=io.BytesIO(json.dumps(event).encode()),
)

requests = [
    {
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    },
    {
        "method": "tools/call",
        "params": {"name": "memory_search", "arguments": {"query": question}},
    },
]
lines = [json.dumps({"jsonrpc": "2.0", "id": i, **r}) for i, r in enumerate(requests)]
answers = io.BytesIO()
mcp_code = mcp_server(
    ["--db", db], stdin=io.BytesIO("\\n".join([*lines, ""]).encode()), stdout=answers
)
print(json.dumps({
    "attempts": attempts,
    "saved": saved.id,
    "recalled": recalled,
    "hook": [hook_code, hook.getvalue()],
    "mcp": [mcp_code, answers.getvalue().decode()],
}))
"""


def _run(script: str, *args: str) -> dict[str, object]:
    source = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run(
        [sys.executable, "-c", _BLOCK_NETWORK + script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        env={**os.environ, "PYTHONPATH": str(source), "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "call",
    [
        "socket.socket()",
        "socket.create_connection(('127.0.0.1', 9), timeout=1)",
        "socket.getaddrinfo('localhost', 80)",
        "__import__('urllib.request').request.urlopen('http://127.0.0.1:9', timeout=1)",
    ],
)
def test_the_block_notices_network_use(call: str) -> None:
    script = f"""
try:
    {call}
except Exception:
    pass
print(json.dumps({{"attempts": attempts}}))
"""
    assert _run(script)["attempts"]


def test_memory_works_without_touching_the_network(tmp_path: Path) -> None:
    seen = _run(_USE_MEMORY, str(tmp_path / "memory.db"))
    assert seen["attempts"] == []
    assert seen["recalled"] == [seen["saved"]]
    for code, answer in (seen["hook"], seen["mcp"]):  # type: ignore[misc]
        assert code == 0
        assert "The staging server uses port 8080." in answer
