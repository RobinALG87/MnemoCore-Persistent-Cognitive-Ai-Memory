"""Deterministic Swedish and Norwegian tokenization, diacritic, and abstention eval (P1-3).

Retrieval-only, not QA accuracy. Evaluates both SQLite FTS5 and pure-Python BM25
fallback across:
1. Diacritic minimal-pair discrimination & false-collision abstention (n=20: 10 SV + 10 NO)
2. Swedish & Norwegian inflected / stopword-heavy retrieval (n=20: 10 SV + 10 NO)
3. Swedish & Norwegian unanswerable abstention controls (n=10: 5 SV + 5 NO)

Usage:
    PYTHONPATH=src python benchmarks/nordic_tokenization_eval.py [--json]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mnemocore.agent_memory import MemoryKind, MemoryScope, SyncAgentMemory
from mnemocore.hybrid import HybridRetriever, RetrievalRequest, ScopedFTSIndex


@dataclass(frozen=True)
class NordicMetrics:
    backend: str
    language_profile: str
    minimal_pair_r1_pct: float
    diacritic_false_collision_pct: float
    inflection_r1_pct: float
    inflection_r5_pct: float
    pure_morphology_r1_pct: float
    abstention_acc_pct: float
    n_minimal_pairs: int
    n_inflection: int
    n_pure_morphology: int
    n_unanswerable: int


# (diacritic_term, ascii_counterpart, diacritic_fact, ascii_fact, lang)
MINIMAL_PAIRS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "får",
        "far",
        "Bonden håller trettio får på betesmarken.",
        "Min far bor i Uppsala.",
        "sv",
    ),
    (
        "lån",
        "lan",
        "Företaget tecknade ett nytt lån hos banken.",
        "Kontorets interna lan kör gigabit.",
        "sv",
    ),
    (
        "öl",
        "ol",
        "Bryggeriet tappar hantverksmässig öl på fat.",
        "Sverige deltar i nästa ol.",
        "sv",
    ),
    (
        "råd",
        "rad",
        "Säkerhetsteamet gav tydliga råd inför driftsättningen.",
        "Felmeddelandet pekade på rad fyrtiotvå.",
        "sv",
    ),
    (
        "tåg",
        "tag",
        "Nattåget är ett bekvämt tåg till Kiruna.",
        "Vi satte en ny git tag för releasen.",
        "sv",
    ),
    (
        "båt",
        "bat",
        "Skärgården trafikeras av en eldriven båt.",
        "Byggskriptet heter deploy dot bat.",
        "sv",
    ),
    (
        "röd",
        "rod",
        "Varningslampan lyser med röd färg vid larm.",
        "Fiskaren köpte en ny carbon rod.",
        "sv",
    ),
    (
        "lök",
        "lok",
        "Receptet kräver gul lök och vitlök.",
        "Museet renoverar ett gammalt lok.",
        "sv",
    ),
    (
        "år",
        "ar",
        "Avtalet löper under tre år utan förlängning.",
        "Prototypen använder ar glasögon.",
        "sv",
    ),
    (
        "hög",
        "hog",
        "Kvaliteten på testerna måste vara hög.",
        "Processen blev en riktig cpu hog.",
        "sv",
    ),
    (
        "møte",
        "mote",
        "Ukentlig møte med arkitekturteamet er på tirsdag.",
        "Artikkelen handler om nordisk mote.",
        "no",
    ),
    (
        "bær",
        "bar",
        "Skogen er full av friske bær om høsten.",
        "Hotellet har en stille bar i lobbyen.",
        "no",
    ),
    (
        "skål",
        "skal",
        "Vi løftet en festlig skål etter lanseringen.",
        "Systemet skal alltid logge feil.",
        "no",
    ),
    (
        "blå",
        "bla",
        "Statusindikatoren viser blå farge ved synkronisering.",
        "Du kan bla gjennom loggene i konsollen.",
        "no",
    ),
    (
        "høy",
        "hoy",
        "Prioriteten for sikkerhetsfeil er alltid høy.",
        "Båten passerte en liten hoy i fjorden.",
        "no",
    ),
    (
        "dør",
        "dor",
        "Serverrommets dør har elektronisk adgangskort.",
        "Verktøyet bruker en mekanisk dor i stål.",
        "no",
    ),
    (
        "lær",
        "lar",
        "Vesken er laget av slitesterkt lær.",
        "Systemet lar brukere eksportere data.",
        "no",
    ),
    (
        "sønn",
        "sonn",
        "Sjefens sønn studerer informatikk i Trondheim.",
        "Rapporten ble levert sonn cirka klokka fem.",
        "no",
    ),
    (
        "fører",
        "forer",
        "Manglende indeks fører til trege spørringer.",
        "Skredderen forer jakken med ull.",
        "no",
    ),
    (
        "kjøp",
        "kjop",
        "Alle kjøp over ti tusen krever godkjenning.",
        "Kodenavnet på testmiljøet er kjop.",
        "no",
    ),
)

# (fact_content, query, lang)
INFLECTION_CASES: tuple[tuple[str, str, str], ...] = (
    (
        "Databasen använder PostgreSQL sexton på port 5432.",
        "Vilken port har databas i produktion?",
        "sv",
    ),
    (
        "Lösenorden roteras automatiskt varje måndag klockan sex.",
        "När roteras lösenord för systemet?",
        "sv",
    ),
    (
        "Inställningarna för säkerhetskopiering sparas i mappen backups.",
        "Var ligger inställning för säkerhetskopiering?",
        "sv",
    ),
    (
        "Fakturorna skickas digitalt till ekonomisystemet vid månadsskiftet.",
        "Hur skickas faktura till ekonomisystemet?",
        "sv",
    ),
    (
        "Kunderna får återbetalning inom fjorton arbetsdagar.",
        "Hur snabbt får kund återbetalning?",
        "sv",
    ),
    (
        "Certifikaten förnyas automatiskt innan utgångsdatumet.",
        "Hur förnyas certifikat före utgångsdatum?",
        "sv",
    ),
    (
        "Loggarna komprimeras och arkiveras efter trettio dagar.",
        "När arkiveras logg efter trettio dagar?",
        "sv",
    ),
    (
        "Behörigheterna granskas av säkerhetsansvarig varje kvartal.",
        "Hur ofta granskas behörighet av säkerhetsansvarig?",
        "sv",
    ),
    (
        "Användarna loggar in med hårdvarunyckel och passkey.",
        "Hur loggar användare in med passkey?",
        "sv",
    ),
    (
        "Rapporterna exporteras i deterministiskt json format.",
        "I vilket format exporteras rapport?",
        "sv",
    ),
    (
        "Brukerne med administratortilgang må aktivere tofaktor.",
        "Hva må bruker med administratortilgang aktivere?",
        "no",
    ),
    (
        "Møtene med sikkerhetsteamet starter klokken ni på onsdager.",
        "Når starter møte med sikkerhetsteamet?",
        "no",
    ),
    (
        "Sertifikatene fornyes automatisk hver trettiende dag.",
        "Hvor ofte fornyes sertifikat automatisk?",
        "no",
    ),
    (
        "Bestillingene lagres kryptert i lokal SQLite fil.",
        "Hvor lagres bestilling i lokal fil?",
        "no",
    ),
    (
        "Varslingene sendes umiddelbart til vakttelefonen ved avbrudd.",
        "Hvor sendes varsling ved avbrudd?",
        "no",
    ),
    (
        "Tilgangene revideres kvartalsvis av driftsgruppen.",
        "Hvor ofte revideres tilgang av driftsgruppen?",
        "no",
    ),
    (
        "Tjenestene kjører bak en lokal reversproxy på loopback.",
        "Hvordan kjører tjeneste bak reversproxy?",
        "no",
    ),
    (
        "Dokumentene signeres med kryptografisk kontrollsum før eksport.",
        "Hvordan signeres dokument før eksport?",
        "no",
    ),
    (
        "Reglene for lagringstid følger personvernforordningen.",
        "Hvilke krav følger regel for lagringstid?",
        "no",
    ),
    (
        "Sikkerhetskopiene verifiseres med sjekksum etter hver gjenoppretting.",
        "Hvordan verifiseres sikkerhetskopi etter gjenoppretting?",
        "no",
    ),
)

# Pure morphological cases where the ONLY shared semantic stem is inflected (no exact shared words)
PURE_MORPHOLOGY_CASES: tuple[tuple[str, str, str], ...] = (
    ("Katter sover ofta på soffan under vintern.", "katt", "sv"),
    ("Lösenorden byts ut automatiskt varje vecka.", "lösenord", "sv"),
    ("Inställningarna sparades lokalt på disken.", "inställning", "sv"),
    ("Fakturorna förfaller sista dagen varje månad.", "faktura", "sv"),
    ("Behörigheterna uppdateras inför revisionen.", "behörighet", "sv"),
    ("Databaserna replikeras nattligen till reservnoden.", "databas", "sv"),
    ("Brukerne varsles når kvoten nærmer seg grensen.", "bruker", "no"),
    ("Sertifikatene utløper før neste lansering.", "sertifikat", "no"),
    ("Bestillingene behandles kronologisk i køen.", "bestilling", "no"),
    ("Sikkerhetskopiene verifiseres etter overføring.", "sikkerhetskopi", "no"),
    ("Tilgangene stenges ved gjentatte feilforsøk.", "tilgang", "no"),
    ("Møtene avholdes digitalt hver tirsdag.", "møte", "no"),
)

UNANSWERABLE_QUERIES: tuple[tuple[str, str], ...] = (
    ("Vilken temperatur har ytan på planeten Venus i dag?", "sv"),
    ("Vem vann världsmästerskapet i ishockey år 1962?", "sv"),
    ("Hur odlar man avokadoträd i växthus på vintern?", "sv"),
    ("Vilket recept passar bäst för surdegsbröd med kummin?", "sv"),
    ("Hur många öar finns det i Stilla havets korallrev?", "sv"),
    ("Hva er hovedstaden i Paraguay og hvor stor er elven?", "no"),
    ("Hvilken fjelltopp i Himalaya er vanskeligst å bestige?", "no"),
    ("Hvordan lager man tradisjonell italiensk risotto med safran?", "no"),
    ("Når ble den første ubåten bygget i antikken?", "no"),
    ("Hvilken orkesterdirigent fremførte symfonien i Wien?", "no"),
)


def evaluate_nordic(
    *,
    use_fts5: bool = True,
    language_profile: str = "default",
) -> NordicMetrics:
    scope = MemoryScope(tenant_id="nordic", user_id="u", agent_id="a")

    # 1. Diacritic minimal-pair discrimination + false-collision check
    mp_hits = 0
    false_collisions = 0
    for dia_term, _ascii_term, dia_fact, ascii_fact, _lang in MINIMAL_PAIRS:
        # 1a. Both facts present: querying diacritic term must rank diacritic fact #1
        with tempfile.TemporaryDirectory() as tmp:
            with SyncAgentMemory.open(Path(tmp) / "mp.db", scope=scope) as mem:
                r_dia = mem.remember(dia_fact, kind=MemoryKind.FACT)
                mem.remember(ascii_fact, kind=MemoryKind.FACT)
                records = mem.list(limit=100)
            fts = _build_fts(
                scope, use_fts5=use_fts5, language_profile=language_profile
            )
            try:
                fts.rebuild(records)
                retriever = HybridRetriever(fusion_mode="convex")
                resp = retriever.retrieve_with_abstention(
                    RetrievalRequest(scope=scope, query=dia_term, limit=5),
                    records,
                    fts_index=fts,
                )
                if (
                    not resp.abstained
                    and resp.results
                    and resp.results[0].memory.id == r_dia.id
                ):
                    mp_hits += 1
            finally:
                fts.close()

        # 1b. Only ASCII counterpart stored: querying diacritic term MUST NOT match!
        with tempfile.TemporaryDirectory() as tmp:
            with SyncAgentMemory.open(Path(tmp) / "fc.db", scope=scope) as mem:
                mem.remember(ascii_fact, kind=MemoryKind.FACT)
                records = mem.list(limit=100)
            fts = _build_fts(
                scope, use_fts5=use_fts5, language_profile=language_profile
            )
            try:
                fts.rebuild(records)
                matches = fts.search(scope, dia_term, limit=5)
                if matches:
                    false_collisions += 1
            finally:
                fts.close()

    # 2. Inflection & stopword-heavy retrieval + unanswerable abstention
    inf_r1 = 0
    inf_r5 = 0
    abs_correct = 0
    with tempfile.TemporaryDirectory() as tmp:
        with SyncAgentMemory.open(Path(tmp) / "inf.db", scope=scope) as mem:
            ids = [
                mem.remember(fact, kind=MemoryKind.FACT).id
                for fact, _, _ in INFLECTION_CASES
            ]
            records = mem.list(limit=100)
        fts = _build_fts(scope, use_fts5=use_fts5, language_profile=language_profile)
        try:
            fts.rebuild(records)
            retriever = HybridRetriever(fusion_mode="convex")
            for target_id, (_fact, query, _lang) in zip(ids, INFLECTION_CASES):
                resp = retriever.retrieve_with_abstention(
                    RetrievalRequest(scope=scope, query=query, limit=5),
                    records,
                    fts_index=fts,
                )
                ranked_ids = [h.memory.id for h in resp.results]
                if not resp.abstained and ranked_ids:
                    if ranked_ids[0] == target_id:
                        inf_r1 += 1
                    if target_id in ranked_ids[:5]:
                        inf_r5 += 1
            for query, _lang in UNANSWERABLE_QUERIES:
                resp = retriever.retrieve_with_abstention(
                    RetrievalRequest(scope=scope, query=query, limit=5),
                    records,
                    fts_index=fts,
                )
                if resp.abstained:
                    abs_correct += 1
        finally:
            fts.close()

    # 3. Pure morphological queries (no exact shared word; tests Nordic stemming)
    morph_r1 = 0
    with tempfile.TemporaryDirectory() as tmp:
        with SyncAgentMemory.open(Path(tmp) / "morph.db", scope=scope) as mem:
            m_ids = [
                mem.remember(fact, kind=MemoryKind.FACT).id
                for fact, _, _ in PURE_MORPHOLOGY_CASES
            ]
            m_records = mem.list(limit=100)
        fts = _build_fts(scope, use_fts5=use_fts5, language_profile=language_profile)
        try:
            fts.rebuild(m_records)
            retriever = HybridRetriever(fusion_mode="convex")
            for target_id, (_fact, query, _lang) in zip(m_ids, PURE_MORPHOLOGY_CASES):
                resp = retriever.retrieve_with_abstention(
                    RetrievalRequest(scope=scope, query=query, limit=5),
                    m_records,
                    fts_index=fts,
                )
                if (
                    not resp.abstained
                    and resp.results
                    and resp.results[0].memory.id == target_id
                ):
                    morph_r1 += 1
        finally:
            fts.close()

    n_mp = len(MINIMAL_PAIRS)
    n_inf = len(INFLECTION_CASES)
    n_morph = len(PURE_MORPHOLOGY_CASES)
    n_un = len(UNANSWERABLE_QUERIES)
    return NordicMetrics(
        backend="fts5" if use_fts5 else "python_bm25",
        language_profile=language_profile,
        minimal_pair_r1_pct=round(100.0 * mp_hits / n_mp, 2),
        diacritic_false_collision_pct=round(100.0 * false_collisions / n_mp, 2),
        inflection_r1_pct=round(100.0 * inf_r1 / n_inf, 2),
        inflection_r5_pct=round(100.0 * inf_r5 / n_inf, 2),
        pure_morphology_r1_pct=round(100.0 * morph_r1 / n_morph, 2),
        abstention_acc_pct=round(100.0 * abs_correct / n_un, 2),
        n_minimal_pairs=n_mp,
        n_inflection=n_inf,
        n_pure_morphology=n_morph,
        n_unanswerable=n_un,
    )


def _build_fts(
    scope: MemoryScope, *, use_fts5: bool, language_profile: str
) -> ScopedFTSIndex:
    if language_profile == "default":
        return ScopedFTSIndex(scope, use_fts5=use_fts5)
    # Forward-compatible hook for P1-3 language profile parameter once implemented.
    return ScopedFTSIndex(scope, use_fts5=use_fts5, language=language_profile)  # type: ignore[call-arg]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["default"],
        help="Language profiles to evaluate (e.g. default nordic)",
    )
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for prof in args.profiles:
        for use_fts5 in (True, False):
            m = evaluate_nordic(use_fts5=use_fts5, language_profile=prof)
            rows.append(asdict(m))

    payload = {
        "suite": "mnemocore_nordic_tokenization_eval",
        "metric_scope": "retrieval-only, not QA accuracy",
        "results": rows,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            "MnemoCore Swedish & Norwegian Tokenization Eval (retrieval-only, not QA accuracy)"
        )
        for r in rows:
            print(
                f"  profile={r['language_profile']:8s} backend={r['backend']:11s} "
                f"minimal_pair_R@1={r['minimal_pair_r1_pct']:6.2f}% "
                f"diacritic_false_collision={r['diacritic_false_collision_pct']:6.2f}% "
                f"inflection_R@1={r['inflection_r1_pct']:6.2f}% "
                f"pure_morph_R@1={r['pure_morphology_r1_pct']:6.2f}% "
                f"abstention={r['abstention_acc_pct']:6.2f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
