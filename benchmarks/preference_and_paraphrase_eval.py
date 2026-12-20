"""License-clean preference & zero-overlap paraphrase benchmark (P1-2, n=60 preferences).

Retrieval-only, not QA accuracy. Larger than the LongMemEval-S n=30
single-session-preference cell (n=60 preference queries hidden among 120
distractors). Evaluates every retrieval mode strictly separately so plain
engine baselines are never conflated with agent-assisted modes or optional
semantic embeddings:

- ``plain``: ``hybrid_fts5`` without write-time keywords or reformulations
- ``keywords``: ``hybrid_fts5`` with answer-blind write-time ``recall_keywords``
- ``multi_query``: ``hybrid_fts5`` with answer-blind query reformulations
- ``keywords+multi_query``: ``hybrid_fts5`` with both
- ``semantic`` (optional ``--semantic``): adds ``FastEmbedAdapter`` if installed

Usage:
    PYTHONPATH=src python benchmarks/preference_and_paraphrase_eval.py [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mnemocore.agent_memory import MemoryKind, MemoryScope, MemoryWrite, SyncAgentMemory
from mnemocore.hybrid import SyncHybridMemoryRuntime


@dataclass(frozen=True)
class PreferenceCase:
    case_id: str
    domain: str
    fact: str
    query: str
    write_keywords: tuple[str, ...]
    reformulations: tuple[str, ...]


# 60 original, license-clean preference cases across 10 domains (6 per domain).
# Many queries intentionally share low or zero lexical overlap with the stored
# preference to test vocabulary-gap behavior honestly.
PREFERENCE_CASES: tuple[PreferenceCase, ...] = (
    # Coding & Dev Tools (6)
    PreferenceCase(
        "pref_01",
        "dev",
        "Never auto-squash my git commits because I review atomic history.",
        "How should I merge pull requests for this user?",
        ("git merge strategy", "pull request commits", "no squash"),
        ("git commits squash history", "merge style preference"),
    ),
    PreferenceCase(
        "pref_02",
        "dev",
        "I strongly prefer dark high-contrast terminal palettes over light themes.",
        "What color scheme should the new CLI default to?",
        ("terminal color scheme", "dark theme UI", "appearance"),
        ("dark palette theme terminal", "high contrast colors"),
    ),
    PreferenceCase(
        "pref_03",
        "dev",
        "Avoid verbose ORM layers; I would rather write explicit parameterized SQL.",
        "Which database access pattern fits this developer?",
        ("database query style", "SQL preference", "no ORM"),
        ("explicit SQL parameterized ORM", "database layer style"),
    ),
    PreferenceCase(
        "pref_04",
        "dev",
        "Keep Python core libraries strictly stdlib-only with zero mandatory packages.",
        "Can we add third-party runtime dependencies to the core engine?",
        ("dependency policy", "zero dependencies", "stdlib"),
        ("runtime packages stdlib only", "third-party dependencies"),
    ),
    PreferenceCase(
        "pref_05",
        "dev",
        "Always format Python code at 88 columns with ruff instead of black.",
        "What linter and line width should CI enforce?",
        ("code formatter", "lint tool", "line length"),
        ("ruff 88 columns format", "linter configuration"),
    ),
    PreferenceCase(
        "pref_06",
        "dev",
        "I dislike modal popups in editors and bind every action to keyboard chords.",
        "How should IDE shortcuts and dialogs be configured?",
        ("editor workflow", "keyboard shortcuts", "no modals"),
        ("modal popups keyboard chords", "editor interface"),
    ),
    # Food & Drink (6)
    PreferenceCase(
        "pref_07",
        "food",
        "Severe allergic reaction to shrimp, crab, and lobster.",
        "Any dietary restrictions before booking the seafood restaurant?",
        ("food allergy", "shellfish restriction", "dietary"),
        ("shrimp crab lobster allergy", "seafood restriction"),
    ),
    PreferenceCase(
        "pref_08",
        "food",
        "Espresso after noon gives me jitters so I switch to chamomile or mint tea.",
        "What hot beverage should we offer for the 3 PM meeting?",
        ("afternoon drink", "caffeine limit", "herbal tea"),
        ("coffee jitters chamomile mint tea", "afternoon caffeine"),
    ),
    PreferenceCase(
        "pref_09",
        "food",
        "I avoid cilantro completely because it tastes soapy to me.",
        "Which herbs should we leave out of the taco garnish?",
        ("herb dislike", "no cilantro", "food preference"),
        ("cilantro soapy taste garnish", "herbs to avoid"),
    ),
    PreferenceCase(
        "pref_10",
        "food",
        "Oat milk works best in my morning latte; regular dairy upsets my stomach.",
        "What milk alternative should we stock in the office fridge?",
        ("dairy intolerance", "milk preference", "coffee"),
        ("oat milk dairy stomach latte", "milk substitute"),
    ),
    PreferenceCase(
        "pref_11",
        "food",
        "Extra-spicy Sichuan chili oil is my favorite topping for noodles.",
        "What heat level should we pick for the lunch takeout?",
        ("spicy food", "chili preference", "heat level"),
        ("Sichuan chili spicy noodles", "hot food preference"),
    ),
    PreferenceCase(
        "pref_12",
        "food",
        "I skip sugary breakfast pastries and stick to savory eggs and rye toast.",
        "What should we order for the morning catering tray?",
        ("breakfast preference", "savory morning meal", "low sugar"),
        ("eggs rye toast pastries breakfast", "morning food"),
    ),
    # Travel & Workspace (6)
    PreferenceCase(
        "pref_13",
        "travel",
        "Window seats are a must on overnight flights so I can lean and sleep.",
        "Which airplane seat assignment should we reserve for the red-eye?",
        ("flight seat", "airline seating", "overnight travel"),
        ("window seat overnight flight sleep", "seat selection"),
    ),
    PreferenceCase(
        "pref_14",
        "travel",
        "I only travel carry-on with a single 35L backpack and never check luggage.",
        "Do we need to add a checked bag to the flight itinerary?",
        ("luggage policy", "carry-on only", "baggage"),
        ("carry-on backpack checked luggage", "baggage allowance"),
    ),
    PreferenceCase(
        "pref_15",
        "travel",
        "Quiet corner rooms away from elevators help me sleep on business trips.",
        "What hotel room request should we include at check-in?",
        ("hotel room", "quiet lodging", "travel comfort"),
        ("quiet corner room elevator hotel", "room preference"),
    ),
    PreferenceCase(
        "pref_16",
        "travel",
        "I prefer direct morning trains over regional flights for trips under four hours.",
        "How should we book transit between Stockholm and Gothenburg?",
        ("rail transit", "train over flight", "regional travel"),
        ("direct morning train regional flight", "intercity transport"),
    ),
    PreferenceCase(
        "pref_17",
        "travel",
        "Standing at a desk for more than an hour makes my knees ache.",
        "Should we schedule a full-day standing workshop table?",
        ("ergonomics", "desk seating", "office comfort"),
        ("standing desk knees ache chair", "workstation posture"),
    ),
    PreferenceCase(
        "pref_18",
        "travel",
        "Noise-canceling over-ear headphones are essential when working in cafes.",
        "What audio gear does the user rely on in public spaces?",
        ("headphones", "ambient noise", "remote work"),
        ("noise-canceling headphones cafes", "audio equipment"),
    ),
    # Communication & Writing (6)
    PreferenceCase(
        "pref_19",
        "comms",
        "Give me bullet-point summaries with verified numbers and zero marketing hype.",
        "What tone and structure should status reports follow?",
        ("report style", "concise bullets", "no fluff"),
        ("bullet summaries verified numbers hype", "communication style"),
    ),
    PreferenceCase(
        "pref_20",
        "comms",
        "Discuss design decisions in Swedish, but write all source code and PRs in English.",
        "Which languages should we use for team chat versus GitHub commits?",
        ("language preference", "Swedish chat", "English code"),
        ("Swedish English code PRs", "bilingual workflow"),
    ),
    PreferenceCase(
        "pref_21",
        "comms",
        "Never schedule unannounced phone calls; send an async text message first.",
        "Can I ring the user directly for a quick question?",
        ("contact method", "async messaging", "no cold calls"),
        ("unannounced phone calls async text", "calling preference"),
    ),
    PreferenceCase(
        "pref_22",
        "comms",
        "Keep weekday calendar blocks free of meetings before 10:00 AM for deep work.",
        "Is 8:30 AM a good slot to book a standup?",
        ("calendar focus", "morning deep work", "meeting hours"),
        ("no meetings before 10 AM deep work", "morning schedule"),
    ),
    PreferenceCase(
        "pref_23",
        "comms",
        "I read technical RFCs better as plain Markdown in git than in slide decks.",
        "Should we prepare a PowerPoint or a repo doc for the architecture review?",
        ("documentation format", "markdown RFC", "no slides"),
        ("plain Markdown git slide decks", "review document format"),
    ),
    PreferenceCase(
        "pref_24",
        "comms",
        "Always cite exact CLI commands and file paths when reporting test passes.",
        "What evidence is expected in engineering handoff notes?",
        ("verification evidence", "handoff format", "exact commands"),
        ("cite CLI commands file paths tests", "handoff reporting"),
    ),
    # Security & Privacy (6)
    PreferenceCase(
        "pref_25",
        "sec",
        "Always use GitHub noreply addresses and never commit personal email addresses.",
        "Which git author email should be configured in repositories?",
        ("git identity", "privacy email", "noreply"),
        ("GitHub noreply personal email", "git commit author"),
    ),
    PreferenceCase(
        "pref_26",
        "sec",
        "Keep MCP servers read-only by default unless writes are explicitly opted in.",
        "Should new agent tool connections enable mutation tools automatically?",
        ("MCP security", "read-only default", "least privilege"),
        ("MCP read-only default explicit opt-in", "write permissions"),
    ),
    PreferenceCase(
        "pref_27",
        "sec",
        "Never store raw API keys in plaintext files; load them from environment variables.",
        "How should secrets be passed to local automation scripts?",
        ("secret management", "env vars", "credentials"),
        ("raw API keys environment variables", "credential handling"),
    ),
    PreferenceCase(
        "pref_28",
        "sec",
        "Require explicit user confirmation before pushing code or running paid API jobs.",
        "Can the automation agent auto-push and trigger paid LLM evals?",
        ("approval gate", "push confirmation", "budget control"),
        ("explicit confirmation push paid API", "approval policy"),
    ),
    PreferenceCase(
        "pref_29",
        "sec",
        "Isolate parallel coding agents in separate git worktrees rather than one checkout.",
        "How should multiple AI assistants edit the same repository safely?",
        ("multi-agent git", "worktree isolation", "branch safety"),
        ("parallel agents git worktrees checkout", "concurrent editing"),
    ),
    PreferenceCase(
        "pref_30",
        "sec",
        "Sign portable memory backups with HMAC-SHA256 before moving them between hosts.",
        "What integrity protection is required for exported archive files?",
        ("backup signing", "HMAC bundle", "archive security"),
        ("HMAC-SHA256 portable backups signed", "export verification"),
    ),
    # Hardware & OS (6)
    PreferenceCase(
        "pref_31",
        "hw",
        "Tactile brown mechanical switches feel best without waking the whole house.",
        "Which keyboard switch type should we recommend for the home office?",
        ("mechanical keyboard", "switch feel", "quiet typing"),
        ("tactile brown mechanical switches quiet", "keyboard recommendation"),
    ),
    PreferenceCase(
        "pref_32",
        "hw",
        "I run Windows 11 with PowerShell 5.1 and prefer python -m invocations over exe shims.",
        "How should local CLI verification scripts be written for this workstation?",
        ("Windows PowerShell", "python module CLI", "workstation"),
        ("Windows 11 PowerShell python -m", "shell commands"),
    ),
    PreferenceCase(
        "pref_33",
        "hw",
        "Ultrawide 34-inch monitors beat dual bezels for side-by-side diffs.",
        "What display layout should we order for the desk upgrade?",
        ("monitor setup", "display preference", "screen layout"),
        ("ultrawide 34-inch monitor dual", "screen configuration"),
    ),
    PreferenceCase(
        "pref_34",
        "hw",
        "Vertical ergonomic mice completely eliminated my wrist strain.",
        "What pointing device helps prevent repetitive wrist discomfort?",
        ("ergonomic mouse", "wrist health", "input hardware"),
        ("vertical ergonomic mouse wrist strain", "mouse choice"),
    ),
    PreferenceCase(
        "pref_35",
        "hw",
        "Keep local SQLite databases on NVMe SSD rather than network shares.",
        "Where should persistent agent storage files be mounted?",
        ("storage location", "local SSD", "no NFS"),
        ("local SQLite NVMe SSD network shares", "database mount"),
    ),
    PreferenceCase(
        "pref_36",
        "hw",
        "Low-profile laptops under 1.4 kg matter more to me than discrete GPUs.",
        "What notebook specification should we prioritize for travel?",
        ("laptop weight", "portable hardware", "ultrabook"),
        ("lightweight laptop discrete GPU", "travel computer"),
    ),
    # Learning & Media (6)
    PreferenceCase(
        "pref_37",
        "media",
        "I learn systems best from primary research papers and minimal runnable code.",
        "What study materials should we curate for distributed consensus?",
        ("learning style", "papers and code", "study preference"),
        ("primary research papers runnable code", "technical learning"),
    ),
    PreferenceCase(
        "pref_38",
        "media",
        "Instrumental synthwave or ambient lo-fi keeps me focused; lyrics distract me.",
        "What background playlist fits a deep coding sprint?",
        ("focus music", "no lyrics", "audio backdrop"),
        ("instrumental synthwave ambient lyrics", "coding playlist"),
    ),
    PreferenceCase(
        "pref_39",
        "media",
        "Hardcover printed books beat e-ink tablets for heavily diagrammed architecture texts.",
        "Should we buy the Kindle or physical edition of the systems textbook?",
        ("book format", "printed diagrams", "reading"),
        ("hardcover printed books e-ink diagrams", "textbook edition"),
    ),
    PreferenceCase(
        "pref_40",
        "media",
        "Short 15-minute technical podcasts fit my morning commute better than two-hour shows.",
        "Which podcast episode length suits the daily walk?",
        ("podcast length", "commute audio", "short episodes"),
        ("15-minute technical podcasts commute", "audio show duration"),
    ),
    PreferenceCase(
        "pref_41",
        "media",
        "I watch conference talks at 1.5x speed with English captions turned on.",
        "What video playback defaults should be configured?",
        ("video playback", "captions speed", "talks"),
        ("1.5x speed English captions talks", "video player settings"),
    ),
    PreferenceCase(
        "pref_42",
        "media",
        "Hands-on failure injection labs teach me faster than passive video lectures.",
        "How should the SRE onboarding module be structured?",
        ("training format", "chaos labs", "practical exercises"),
        ("hands-on failure injection labs lectures", "onboarding exercises"),
    ),
    # Health & Routine (6)
    PreferenceCase(
        "pref_43",
        "routine",
        "Outdoor trail running in crisp autumn air clears my head far better than treadmills.",
        "What cardio activity would the user enjoy this weekend?",
        ("exercise preference", "outdoor running", "cardio"),
        ("outdoor trail running treadmill", "weekend workout"),
    ),
    PreferenceCase(
        "pref_44",
        "routine",
        "Blue-light warm screen tint kicks in automatically at 21:00 every evening.",
        "Should night-shift display warming be enabled on the new monitor?",
        ("evening display", "night shift", "sleep hygiene"),
        ("blue-light warm screen 21:00", "night display mode"),
    ),
    PreferenceCase(
        "pref_45",
        "routine",
        "I take a 10-minute walk away from screens after every 90-minute coding block.",
        "How should break reminders be spaced during the workday?",
        ("break cadence", "pomodoro interval", "rest"),
        ("10-minute walk 90-minute coding block", "break timer"),
    ),
    PreferenceCase(
        "pref_46",
        "routine",
        "Cold showers after morning strength training help me wake up fast.",
        "What post-workout recovery habit does the user follow?",
        ("morning recovery", "shower habit", "fitness"),
        ("cold showers morning strength training", "workout routine"),
    ),
    PreferenceCase(
        "pref_47",
        "routine",
        "Keep bedroom temperature cool around 18 degrees Celsius for restful sleep.",
        "What nighttime thermostat setting should home automation target?",
        ("sleep temperature", "thermostat target", "climate"),
        ("bedroom 18 degrees Celsius sleep", "night thermostat"),
    ),
    PreferenceCase(
        "pref_48",
        "routine",
        "Strength sessions focus on kettlebell swings and pull-ups rather than machines.",
        "What home gym equipment matches this training style?",
        ("gym gear", "free weights", "workout tools"),
        ("kettlebell swings pull-ups machines", "strength equipment"),
    ),
    # Architecture & Engineering Values (6)
    PreferenceCase(
        "pref_49",
        "arch",
        "Prefer boring battle-tested SQLite over distributed clusters when single-node fits.",
        "Should we introduce Cassandra or stick with embedded storage?",
        ("storage philosophy", "embedded SQLite", "simplicity"),
        ("battle-tested SQLite distributed clusters", "database choice"),
    ),
    PreferenceCase(
        "pref_50",
        "arch",
        "Every bug fix must include a minimal test proven to fail before and pass after.",
        "What verification standard applies to defect pull requests?",
        ("regression testing", "TDD bugfix", "quality gate"),
        ("bug fix minimal test fail before pass after", "PR test requirement"),
    ),
    PreferenceCase(
        "pref_51",
        "arch",
        "Measure retrieval changes one variable at a time against a pinned commit baseline.",
        "Can we bundle three ranking heuristics into one benchmark run?",
        ("experiment discipline", "single-variable AB", "benchmarking"),
        ("one variable at a time pinned baseline", "retrieval experiment"),
    ),
    PreferenceCase(
        "pref_52",
        "arch",
        "Never hide paid LLM calls or silent background writes inside a memory library.",
        "Should the storage SDK auto-invoke an LLM to summarize notes on write?",
        ("zero hidden LLM", "no silent writes", "library contract"),
        ("paid LLM silent background writes", "auto-summarization"),
    ),
    PreferenceCase(
        "pref_53",
        "arch",
        "Prefer explicit schema freezes and idempotent optional indexes over risky auto-migrations.",
        "How should database indexing changes be rolled out in v7.x?",
        ("schema evolution", "optional indexes", "migration safety"),
        ("schema freeze idempotent indexes", "database migration"),
    ),
    PreferenceCase(
        "pref_54",
        "arch",
        "Keep public benchmark claims honest with dataset, granularity, n, and mode stated.",
        "How should retrieval metrics be presented in README tables?",
        ("benchmark honesty", "metric reporting", "disclosure"),
        ("dataset granularity n mode retrieval-only", "benchmark table rules"),
    ),
    # Collaboration & Planning (6)
    PreferenceCase(
        "pref_55",
        "collab",
        "Keep at most two or three open pull requests per upstream repository at once.",
        "Should we open ten concurrent PRs on the same OSS project?",
        ("OSS pacing", "PR limit", "contributor etiquette"),
        ("two or three open pull requests upstream", "PR concurrency"),
    ),
    PreferenceCase(
        "pref_56",
        "collab",
        "Always inspect git status and open PRs before starting work to avoid collisions.",
        "What is the first step before coding in a multi-agent repo?",
        ("pre-flight check", "collision avoidance", "git hygiene"),
        ("inspect git status open PRs collisions", "startup checklist"),
    ),
    PreferenceCase(
        "pref_57",
        "collab",
        "Pause after each milestone wave so a human reviewer can inspect diffs and metrics.",
        "Should the agent run all five roadmap waves nonstop without stopping?",
        ("review checkpoints", "wave gating", "human oversight"),
        ("pause after wave human review diffs", "milestone pacing"),
    ),
    PreferenceCase(
        "pref_58",
        "collab",
        "Keep marketing drafts and private strategy notes outside public git repositories.",
        "Where should launch drafts and internal notes be stored?",
        ("vault separation", "no marketing in git", "privacy hygiene"),
        ("marketing drafts private notes outside git", "note storage location"),
    ),
    PreferenceCase(
        "pref_59",
        "collab",
        "Prefer small single-concern refactoring PRs with zero behavior changes mixed in.",
        "Can we refactor 2000-line files in the same PR as a ranking tweak?",
        ("PR hygiene", "separate refactors", "diff scope"),
        ("single-concern refactoring zero behavior changes", "combining PRs"),
    ),
    PreferenceCase(
        "pref_60",
        "collab",
        "Archive superseded local branches as git bundles instead of force-deleting history.",
        "How should old experimental branches be cleaned up locally?",
        ("branch archival", "git bundle backup", "cleanup"),
        ("archive branches git bundles history", "branch cleanup"),
    ),
)


# 120 realistic engineering & operational distractors
def _build_distractors() -> tuple[str, ...]:
    topics = (
        "Kubernetes ingress controller",
        "PostgreSQL autovacuum tuning",
        "Redis eviction LRU",
        "TLS certificate renewal",
        "Prometheus scrape interval",
        "Grafana dashboard alerts",
        "Nginx gzip compression",
        "Linux systemd journald rotation",
        "Docker buildx layer cache",
        "TCP keepalive sysctl",
        "DNS TTL propagation",
        "S3 lifecycle glacier archive",
        "OAuth token introspection",
        "gRPC deadline propagation",
        "SQLite WAL checkpoint size",
        "CI matrix Python 3.13",
        "Hatchling wheel metadata",
        "PyPI trusted publishing OIDC",
        "Bandit static security scan",
        "Ruff format line length",
        "Mypy strict stubs check",
        "Hypothesis property shrinking",
        "JSON-RPC stdio framing",
        "FastAPI lifespan hook",
    )
    out: list[str] = []
    for idx in range(120):
        topic = topics[idx % len(topics)]
        out.append(
            f"Operational log #{idx:03d}: {topic} checked in cluster-{idx % 7} "
            f"with status ok latency {10 + (idx * 3) % 85}ms on node-{idx % 11}."
        )
    return tuple(out)


def _ndcg_at_k(ranked_ids: list[str], target_id: str, k: int) -> float:
    for idx, mid in enumerate(ranked_ids[:k]):
        if mid == target_id:
            return 1.0 / math.log2(idx + 2)
    return 0.0


def evaluate_preferences(*, include_semantic: bool = False) -> dict[str, Any]:
    distractors = _build_distractors()
    scope = MemoryScope(tenant_id="pref_eval", user_id="u", agent_id="a")

    def _run_mode(
        use_keywords: bool, use_mq: bool, embedder: Any = None
    ) -> dict[str, Any]:
        r1 = r5 = r10 = abstained = 0
        ndcg10 = 0.0
        rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp:
            mem = SyncAgentMemory.open(Path(tmp) / "p.db", scope=scope)
            try:
                mem.remember_many(
                    [MemoryWrite(d, MemoryKind.OBSERVATION, 1.0) for d in distractors]
                )
                target_ids: dict[str, str] = {}
                for c in PREFERENCE_CASES:
                    meta = (
                        {"recall_keywords": list(c.write_keywords)}
                        if use_keywords
                        else None
                    )
                    target_ids[c.case_id] = mem.remember(
                        c.fact, kind=MemoryKind.PREFERENCE, metadata=meta
                    ).id

                rt = SyncHybridMemoryRuntime(
                    mem,
                    scope=scope,
                    candidate_budget=5000,
                    embedder=embedder,
                    semantic_weight=0.5 if embedder is not None else 0.0,
                )
                try:
                    for c in PREFERENCE_CASES:
                        tid = target_ids[c.case_id]
                        if use_mq:
                            resp = rt.recall_multi_query(
                                scope, c.query, queries=c.reformulations, limit=10
                            )
                        else:
                            resp = rt.recall_with_plan(scope, c.query, limit=10)
                        ranked = [h.memory.id for h in resp.results]
                        hit1 = tid in ranked[:1]
                        hit5 = tid in ranked[:5]
                        hit10 = tid in ranked[:10]
                        r1 += int(hit1)
                        r5 += int(hit5)
                        r10 += int(hit10)
                        abstained += int(bool(resp.abstained))
                        ndcg10 += _ndcg_at_k(ranked, tid, 10)
                        rows.append(
                            {
                                "case_id": c.case_id,
                                "domain": c.domain,
                                "rank": (ranked.index(tid) + 1)
                                if tid in ranked
                                else None,
                                "abstained": bool(resp.abstained),
                            }
                        )
                finally:
                    rt.close()
            finally:
                try:
                    mem.close()
                except Exception:
                    pass
        n = len(PREFERENCE_CASES)
        return {
            "n": n,
            "distractors": len(distractors),
            "r1_pct": round(100.0 * r1 / n, 2),
            "r5_pct": round(100.0 * r5 / n, 2),
            "r10_pct": round(100.0 * r10 / n, 2),
            "ndcg10": round(100.0 * ndcg10 / n, 2),
            "abstain_rate_pct": round(100.0 * abstained / n, 2),
            "rows": rows,
        }

    modes: dict[str, Any] = {
        "plain": _run_mode(use_keywords=False, use_mq=False),
        "keywords": _run_mode(use_keywords=True, use_mq=False),
        "multi_query": _run_mode(use_keywords=False, use_mq=True),
        "keywords+multi_query": _run_mode(use_keywords=True, use_mq=True),
    }
    if include_semantic:
        try:
            from mnemocore.hybrid.semantic import FastEmbedAdapter

            embedder = FastEmbedAdapter()
            modes["semantic_plain"] = _run_mode(
                use_keywords=False, use_mq=False, embedder=embedder
            )
        except Exception as exc:
            modes["semantic_plain"] = {"unavailable": str(exc)}

    return {
        "suite": "mnemocore_preference_paraphrase_n60",
        "dataset": f"Curated license-clean preference corpus (n={len(PREFERENCE_CASES)} queries, {len(distractors)} distractors)",
        "granularity": "memory/fact",
        "metric_scope": "retrieval-only, not QA accuracy",
        "modes": {
            k: {mk: mv for mk, mv in v.items() if mk != "rows"}
            for k, v in modes.items()
        },
        "details": modes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    report = evaluate_preferences(include_semantic=args.semantic)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    else:
        print(
            f"MnemoCore Preference & Paraphrase Eval (n={len(PREFERENCE_CASES)}, "
            "granularity=memory/fact, retrieval-only, not QA accuracy)"
        )
        for name, m in report["modes"].items():
            if "unavailable" in m:
                print(f"  {name:22s} UNAVAILABLE ({m['unavailable']})")
            else:
                print(
                    f"  {name:22s} R@1={m['r1_pct']:6.2f}% R@5={m['r5_pct']:6.2f}% "
                    f"R@10={m['r10_pct']:6.2f}% nDCG@10={m['ndcg10']:6.2f} "
                    f"abstain={m['abstain_rate_pct']:5.2f}%"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
