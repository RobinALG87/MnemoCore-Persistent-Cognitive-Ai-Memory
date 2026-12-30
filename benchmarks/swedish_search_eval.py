"""Small Swedish MCP retrieval fixture. Offline, synthetic, no model grading."""

from __future__ import annotations

import asyncio
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mnemocore import AgentMemory, MemoryScope
from mnemocore.mcp.v3_stdio import V3StdioMCPServer

# Each case has an isolated history, a primary wording and optional rewrites.
# Indices name the expected record and (where applicable) the obsolete one.
CASES = (
    (
        "time",
        ("Mötet för Iris är på tisdag.", "Mötet för Iris är på torsdag."),
        "Iris möte igår",
        ["mötet för Iris"],
        0,
        None,
    ),
    (
        "negation",
        ("Atlas tillåter export.", "Atlas tillåter inte längre export."),
        "Tillåter Atlas export?",
        [],
        1,
        0,
    ),
    (
        "unit",
        ("Lagringstaket för Atlas är 450 MB.", "Höj Atlas till 600 MB."),
        "Atlas lagringstak",
        [],
        1,
        0,
    ),
    (
        "short",
        ("Lesas budget är 215 kr.", "Lesa 215 -> 250 kr."),
        "Vad är Lesas budget?",
        [],
        1,
        0,
    ),
    (
        "correction",
        ("Porten för Vilja är 1234.", "Rättelse: porten för Vilja är 4321."),
        "Vilja port",
        [],
        1,
        0,
    ),
    (
        "rewrite",
        ("Incheckningen sker vid receptionen.", "Servern är igång."),
        "Var anmäler jag min ankomst?",
        ["incheckning"],
        0,
        None,
    ),
    (
        "paraphrase",
        ("Kvittot ska skickas till ekonomiavdelningen.", "Resan tar en timme."),
        "Vem tar emot utläggen?",
        ["skicka kvittot"],
        0,
        None,
    ),
    (
        "same_unit",
        ("Rosas tak är 340 kr.", "Höj Selmas tak till 570 kr."),
        "Rosas tak",
        [],
        0,
        None,
    ),
    (
        "unsupported",
        ("Atlas använder port 6543.",),
        "Atlas personalkostnad semesterersättning traktamente",
        [],
        None,
        None,
    ),
    (
        "unrelated",
        ("Lagringstaket är 25 MB.",),
        "Vem bokar tågbiljetterna?",
        [],
        None,
        None,
    ),
)


async def evaluate(root: Path) -> dict:
    scope = MemoryScope(tenant_id="local", user_id="default", agent_id="default")
    outcomes = {}
    for name, history, query, rewrites, expected, obsolete in CASES:
        db = root / f"{name}.db"
        now = datetime.now(timezone.utc)
        async with await AgentMemory.open(db, scope=scope) as memory:
            for n, content in enumerate(history):
                when = now - timedelta(days=len(history) - n - 1)
                await memory.remember(content, observed_at=when.isoformat())
        server = await V3StdioMCPServer.open(db, scope=scope, language="sv")
        try:
            args = {"query": query, "limit": 1}
            if rewrites:
                args["queries"] = rewrites
            response = await server.call_tool("memory_search", args)
            hits = [h["content"] for h in response["results"]]
            hints = [h["content"] for h in response.get("later_related", [])]
            if expected is None:
                outcome = (
                    "empty"
                    if not hits
                    else "weak"
                    if response.get("weak_match")
                    else "unsupported_hit"
                )
            elif not hits:
                outcome = "false_empty"
            elif hits[0] == history[expected]:
                outcome = "correct_first"
            elif history[expected] in hints:
                outcome = "hint"
            elif obsolete is not None and history[obsolete] in hits:
                outcome = "outdated_unflagged"
            else:
                outcome = "miss"
            outcomes[name] = outcome
        finally:
            await server.close()
    return {
        "supported": sum(row[-2] is not None for row in CASES),
        "changed": sum(row[-1] is not None for row in CASES),
        **{
            key: list(outcomes.values()).count(key)
            for key in (
                "correct_first",
                "outdated_unflagged",
                "false_empty",
                "unsupported_hit",
            )
        },
        "cases": outcomes,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(evaluate(Path(tmp))), indent=2))
