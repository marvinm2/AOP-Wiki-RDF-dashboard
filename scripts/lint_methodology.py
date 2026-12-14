#!/usr/bin/env python3
"""Methodology JSON lint for the AOP-Wiki RDF dashboard.

Validates every entry in `static/data/methodology_notes.json` against the live
SPARQL endpoint and against simple static rules.

LINT codes
----------
LINT-01  SPARQL syntax/semantic error (endpoint returns HTTP 4xx for the
         entry's query after wrap-then-classify).
LINT-02  Empty-result drift against the latest snapshot (endpoint returns 200
         with zero bindings, OR a single binding whose numeric aggregate
         columns are all zero, AND the entry has not opted out via
         ``may_be_empty: true``).
LINT-03  ``latest_*`` entry lacks a latest-snapshot constraint: it has neither
         the ``__GRAPH_URI__`` substitution marker nor the combination of
         ``ORDER BY DESC(?graph)``, ``LIMIT 1`` and ``STRSTARTS(STR(?graph)``.
LINT-04  Plot function issues more SPARQL calls than the methodology entry
         discloses (``queries``/``sparql`` plus ``additional_queries``).
         Detected purely via AST scan of ``plots/*.py`` — the file is never
         imported. Calls made through other plots functions are followed; an
         overrun only visible through them is a warning, a direct one fails.
LINT-05  Endpoint-call budget guard: refuse to start when the methodology JSON
         has more entries than the configured budget (default 100). An entry
         whose every query repeats an earlier entry's costs no call (each
         distinct query is sent once per run) and does not count.
LINT-06  Deterministic PR-comment / JSON-report formatting (no severity; this
         is a presentation contract, not a check that emits findings).

Exit codes
----------
0  No findings (or only ``warn``-severity findings).
1  At least one ``fail``-severity finding.
2  Infrastructure error (DNS failure, connection refused, timeout, 5xx).
3  Pre-flight refusal (LINT-05 budget guard tripped).

Design constraints
------------------
- Pure stdlib + ``requests``. Do NOT import from ``plots.*`` (Pitfall P2).
- Do NOT use rdflib for LINT-01 (Pitfall P1: rdflib does not catch SP031).
- One endpoint round-trip per entry (LINT-05 budget).
- TLS validation enabled (default ``verify=True``); 30s per-call timeout.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys
from typing import Optional

import requests

DEFAULT_ENDPOINT = "https://aopwiki-multirdf.vhp4safety.nl/sparql"
DEFAULT_TIMEOUT = 30
# LINT-01/02 queries in flight at once (the endpoint is shared production).
DEFAULT_WORKERS = 4
INFRA_EXIT = 2
LINT_FAIL_EXIT = 1
PASS_EXIT = 0
BUDGET_EXIT = 3

# LINT-04: AST-scan helper-name set. The two canonical SPARQL helpers exported
# by ``plots/shared.py``. Centralised so future renames are a one-line change.
SPARQL_HELPER_NAMES = frozenset({"run_sparql_query", "run_sparql_query_with_retry"})

# LINT-04 is a HARD fail since the multi-query disclosure schema migration
# (issue #40) landed in 2026-05-24. Each entry's queries[] list must enumerate
# every SPARQL call the production plot function makes; missing disclosures
# now block PRs. Keep this constant centralised so future relaxations remain
# a one-line change.
LINT_04_SEVERITY = "fail"

# LINT-05: methodology JSON must not exceed this many entries per run.
# As of 2026-05 the real file has 56 entries; the production ceiling is
# "well under the 2-minute LINT-05 runtime target". The test-side canary
# (test_lint05_real_methodology_under_budget) sits at 80 — a tighter
# tripwire so we revisit batching well before this production budget bites.
# Since 2026-10-20 the queries go out DEFAULT_WORKERS at a time (12.9 s for
# the full live run at 61 entries, against 34.7 s one at a time).
DEFAULT_CALL_BUDGET = 100


class InfraError(RuntimeError):
    """Raised when the endpoint is unreachable or returns 5xx.

    Distinguished from lint failures so the CI runner can exit 2 (infra) vs.
    1 (lint) and avoid masking transient network issues as code defects.
    """


class BudgetExceeded(RuntimeError):
    """Raised by ``enforce_call_budget`` when entry count exceeds the budget.

    Caught in ``main`` and surfaced as exit code 3 (distinct from 0/1/2) so
    callers can distinguish ``lint cannot run`` from ``lint ran and infra
    broke``. See LINT-05 in 11-CONTEXT.md.
    """


# ---------------------------------------------------------------------------
# Static checks (no network)
# ---------------------------------------------------------------------------


def _iter_queries(entry: dict):
    """Yield ``(index, caption, query_str)`` for every disclosed query in entry.

    Supports both schemas (issue #40):
    - ``entry["queries"]`` is a list of ``{caption, query}`` dicts → yields one
      tuple per item with its caption.
    - ``entry["sparql"]`` is a string → yields exactly one tuple with caption
      ``"View SPARQL Query"`` (or ``entry["sparql_label"]`` if set).
    - ``entry["sparql"]`` is a list (legacy alt) → yields one per string with
      caption ``"Query N"``.

    Legacy ``entry["additional_queries"]`` (``{label, query}`` dicts, the
    organ-coverage family) are rendered with Run/Copy buttons too, so they are
    yielded after the main queries and linted like them (#285).
    """
    i = -1
    if isinstance(entry.get("queries"), list):
        for i, q in enumerate(entry["queries"]):
            if isinstance(q, dict):
                yield i, q.get("caption", f"Query {i+1}"), q.get("query", "")
    else:
        disclosed = entry.get("sparql")
        if isinstance(disclosed, str):
            i = 0
            yield 0, entry.get("sparql_label", "View SPARQL Query"), disclosed
        elif isinstance(disclosed, list):
            for i, q in enumerate(disclosed):
                yield i, f"Query {i+1}", q if isinstance(q, str) else ""
    extra = entry.get("additional_queries")
    if isinstance(extra, list):
        for q in extra:
            if isinstance(q, dict):
                i += 1
                yield i, q.get("label", f"Query {i+1}"), q.get("query", "")


def _finding_name(name: str, caption: str, total: int) -> str:
    """Compose the finding name. For single-query entries, plain entry name;
    for multi-query, append ``#caption`` so the report disambiguates which
    sub-query tripped the check."""
    if total <= 1:
        return name
    return f"{name}#{caption}"


def check_lint_03(name: str, entry: dict) -> list[dict]:
    """Static check: a ``latest_*`` entry must constrain to the latest graph.

    Returns a list of findings (empty on pass). Every query disclosed in the
    entry must independently satisfy the constraint — production version-
    discovery queries naturally pass (they use ORDER BY DESC + LIMIT 1 +
    STRSTARTS) and main data queries should use __GRAPH_URI__ substitution.
    """
    if not name.startswith("latest_"):
        return []
    findings: list[dict] = []
    queries = list(_iter_queries(entry))
    total = len(queries)
    for _, caption, query in queries:
        if "__GRAPH_URI__" in query:
            continue
        has_order = "ORDER BY DESC(?graph)" in query
        has_limit1 = "LIMIT 1" in query
        has_strstarts = "STRSTARTS(STR(?graph)" in query
        if has_order and has_limit1 and has_strstarts:
            continue
        findings.append({
            "name": _finding_name(name, caption, total),
            "check": "LINT-03",
            "severity": "fail",
            "message": (
                "latest_* entry lacks a latest-snapshot constraint: needs either "
                "the __GRAPH_URI__ substitution marker or the ORDER BY "
                "DESC(?graph) LIMIT 1 + STRSTARTS(STR(?graph) trio."
            ),
        })
    return findings


# ---------------------------------------------------------------------------
# Live endpoint checks (LINT-01 + LINT-02 combined)
# ---------------------------------------------------------------------------


_NUMERIC_TYPES = {
    "http://www.w3.org/2001/XMLSchema#integer",
    "http://www.w3.org/2001/XMLSchema#int",
    "http://www.w3.org/2001/XMLSchema#long",
    "http://www.w3.org/2001/XMLSchema#decimal",
    "http://www.w3.org/2001/XMLSchema#double",
    "http://www.w3.org/2001/XMLSchema#float",
    "http://www.w3.org/2001/XMLSchema#nonNegativeInteger",
    "http://www.w3.org/2001/XMLSchema#positiveInteger",
}


def _bindings_drift_empty(bindings: list) -> bool:
    """True when a result set is empty or a single all-zero aggregate row.

    A GROUP BY query over OPTIONAL patterns (the shape of the
    ``latest_ke_components`` anchor) always returns at least one row with
    aggregate columns even when the inner predicates are bogus — in that
    case the COUNT/SUM values are all 0. Treat that as drift so LINT-02
    catches the H1-class anchor verbatim from the methodology JSON.

    Heuristic: examine the single row; ignore non-numeric columns
    (group keys like ``?graph`` URIs); if at least one numeric column is
    present and EVERY numeric column has a literal value of 0, treat as
    drift.
    """
    if not bindings:
        return True
    if len(bindings) != 1:
        return False
    row = bindings[0]
    if not row:
        return True
    numeric_values_seen = False
    for binding in row.values():
        if not isinstance(binding, dict):
            continue
        dtype = binding.get("datatype")
        if dtype not in _NUMERIC_TYPES:
            continue  # group-key or non-numeric column; doesn't count
        numeric_values_seen = True
        value = binding.get("value", "")
        try:
            if float(value) != 0.0:
                return False
        except (TypeError, ValueError):
            return False
    return numeric_values_seen


def _classify(name: str, endpoint: str, http, wrapped: str, timeout: int) -> tuple[int, str, bool]:
    """POST one wrapped query: (status, first line of an error body, no usable rows).

    Raises ``InfraError`` for an unreachable endpoint, a 5xx or a non-JSON 200.
    """
    try:
        response = http.post(
            endpoint,
            data={"query": wrapped},
            headers={"Accept": "application/sparql-results+json"},
            timeout=timeout,
        )
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise InfraError(f"{name}: endpoint unreachable: {exc}") from exc

    if response.status_code >= 500:
        raise InfraError(
            f"{name}: endpoint returned {response.status_code}: "
            f"{(response.text or '').splitlines()[:1]}"
        )
    if response.status_code >= 400:
        first_line = response.text.splitlines()[0] if response.text else ""
        return response.status_code, first_line, False
    try:
        payload = response.json()
    except ValueError as exc:
        raise InfraError(f"{name}: non-JSON 200 response: {exc}") from exc
    bindings = payload.get("results", {}).get("bindings", [])
    return response.status_code, "", _bindings_drift_empty(bindings)


def _wrap(query: str, latest_graph_uri: str) -> str:
    """The query as LINT-01/02 send it: on the latest graph, one row."""
    substituted = query.replace("__GRAPH_URI__", f"<{latest_graph_uri}>")
    return "SELECT * WHERE { { " + substituted + " } } LIMIT 1"


def prefetch_queries(work: list, latest_graph_uri: str, *, endpoint: str = DEFAULT_ENDPOINT,
                     timeout: int = DEFAULT_TIMEOUT, workers: int = DEFAULT_WORKERS,
                     cache: Optional[dict] = None) -> dict:
    """Send the distinct queries of ``work`` ((name, entry) pairs) ``workers``
    at a time and fill ``cache`` with their outcomes, so check_lint_01_02 only
    reads it. An ``InfraError`` from any query is raised, as when sent one by one.
    """
    from concurrent.futures import ThreadPoolExecutor

    cache = {} if cache is None else cache
    todo: dict = {}
    for name, entry in work:
        for _, _, query in _iter_queries(entry):
            wrapped = _wrap(query, latest_graph_uri)
            if wrapped not in cache:
                todo.setdefault(wrapped, name)
    if not todo:
        return cache

    def send(item):
        wrapped, name = item
        # One session per call: requests sessions are not thread-safe.
        with requests.Session() as http:
            return wrapped, _classify(name, endpoint, http, wrapped, timeout)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for wrapped, outcome in pool.map(send, todo.items()):
            cache[wrapped] = outcome
    return cache


def check_lint_01_02(
    name: str,
    entry: dict,
    latest_graph_uri: str,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    session: Optional[requests.Session] = None,
    timeout: int = DEFAULT_TIMEOUT,
    cache: Optional[dict] = None,
) -> list[dict]:
    """Wrap-then-classify endpoint round-trip covering LINT-01 + LINT-02.

    Iterates every disclosed query in the entry (supports multi-query schema
    from issue #40). For each, substitutes ``__GRAPH_URI__`` with the resolved
    latest graph URI in angle brackets, wraps as
    ``SELECT * WHERE { { <inner> } } LIMIT 1`` (preserves projection-list
    semantics so SP031-class errors still fire), POSTs, classifies.

    ``cache`` (shared across a run) maps a wrapped query to its classified
    outcome, so a query several notes disclose is sent once; each note still
    gets its own findings.

    Returns a list of findings (empty when every query passes).
    """
    http = session or requests
    cache = {} if cache is None else cache
    findings: list[dict] = []
    queries = list(_iter_queries(entry))
    total = len(queries)
    for _, caption, query in queries:
        wrapped = _wrap(query, latest_graph_uri)
        if wrapped not in cache:
            cache[wrapped] = _classify(name, endpoint, http, wrapped, timeout)
        status, first_line, empty = cache[wrapped]

        finding_name = _finding_name(name, caption, total)
        if status >= 400:
            findings.append({
                "name": finding_name,
                "check": "LINT-01",
                "severity": "fail",
                "message": f"{status}: {first_line}",
            })
            continue
        if empty:
            if entry.get("may_be_empty") is True:
                continue
            findings.append({
                "name": finding_name,
                "check": "LINT-02",
                "severity": "fail",
                "message": "0 rows against latest graph",
            })
    return findings


# ---------------------------------------------------------------------------
# Latest-graph URI discovery (one call per run)
# ---------------------------------------------------------------------------


def resolve_latest_graph_uri(
    endpoint: str = DEFAULT_ENDPOINT,
    *,
    session: Optional[requests.Session] = None,
    timeout: int = 15,
) -> str:
    """Resolve the latest ``http://aopwiki.org/graph/YYYY-MM-DD`` URI.

    Mirrors ``plots.shared.get_latest_version`` behaviourally without
    importing it (Pitfall P2). Raises ``InfraError`` so the orchestrator can
    exit 2 cleanly on transient endpoint failures.
    """
    query = "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } } LIMIT 100"
    http = session or requests
    try:
        response = http.post(
            endpoint,
            data={"query": query},
            headers={"Accept": "application/sparql-results+json"},
            timeout=timeout,
        )
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise InfraError(f"latest-graph resolution failed: {exc}") from exc
    if response.status_code >= 400:
        raise InfraError(
            f"latest-graph resolution returned {response.status_code}: "
            f"{(response.text or '').splitlines()[:1]}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise InfraError(f"latest-graph: non-JSON response: {exc}") from exc
    graphs = [
        b["g"]["value"]
        for b in payload.get("results", {}).get("bindings", [])
        if "aopwiki.org/graph" in b.get("g", {}).get("value", "")
    ]
    if not graphs:
        raise InfraError("latest-graph resolution returned no aopwiki graphs")
    return sorted(graphs, reverse=True)[0]


# ---------------------------------------------------------------------------
# LINT-04: AST scan of plots/*.py (no execution, no import — Pitfall P2)
# ---------------------------------------------------------------------------


def _called_name(call: ast.Call) -> Optional[str]:
    """``helper`` for both ``helper()`` and ``obj.helper()``."""
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _scan_file(path: pathlib.Path) -> dict[str, tuple[int, list[str]]]:
    """``{function: (direct helper calls, [names of other functions called])}``.

    Parses the file with ``ast.parse`` (Pitfall P2: NEVER import it) and walks
    each ``FunctionDef`` / ``AsyncFunctionDef``. A call counts as a SPARQL
    call when its name is in ``SPARQL_HELPER_NAMES``; every other called name
    is kept (one entry per call site) so ``scan_plots_dir`` can follow it.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return {}

    graph: dict[str, tuple[int, list[str]]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        n, callees = 0, []
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            name = _called_name(child)
            if not name:
                continue
            if name in SPARQL_HELPER_NAMES:
                n += 1
            elif name != node.name:
                callees.append(name)
        prev_n, prev_callees = graph.get(node.name, (0, []))
        graph[node.name] = (prev_n + n, prev_callees + callees)
    return graph


def count_sparql_calls_per_function(path: pathlib.Path) -> dict[str, int]:
    """Count SPARQL helper calls made directly in each function of one file.

    Returns ``{function_name: count}`` only for functions with at least one
    direct helper call. ``scan_plots_dir`` adds the calls made through helper
    functions.
    """
    return {fn: n for fn, (n, _) in _scan_file(path).items() if n > 0}


def scan_plots_dir(plots_dir: pathlib.Path, follow_helpers: bool = True) -> dict[str, int]:
    """Per-function SPARQL call counts over ``plots_dir/*.py``, helpers followed.

    One level deep — the dashboard's ``plots/`` package is flat. Skips
    ``__pycache__`` and any hidden directory. Builds a call graph by function
    name across all files (if two files define the same name, their direct
    counts and callees are merged) and counts, for each function, its own
    helper calls plus those of every plots function it calls, once per call
    site (#285: producers that delegate to a ``_fetch_*`` helper used to count
    as 0). Calls to the SPARQL helpers themselves are leaves, so the retry
    wrapper's internal call is not counted twice. Recursion counts once.
    With ``follow_helpers=False`` only the direct calls are counted.
    """
    graph: dict[str, tuple[int, list[str]]] = {}
    if not plots_dir.exists() or not plots_dir.is_dir():
        return {}
    for py in sorted(plots_dir.glob("*.py")):
        if py.name.startswith("."):
            continue
        for fn, (n, callees) in _scan_file(py).items():
            prev_n, prev_callees = graph.get(fn, (0, []))
            graph[fn] = (prev_n + n, prev_callees + callees)

    if not follow_helpers:
        return {fn: n for fn, (n, _) in graph.items() if n > 0 and fn not in SPARQL_HELPER_NAMES}

    memo: dict[str, int] = {}

    def total(fn: str, stack: frozenset) -> int:
        if fn in memo:
            return memo[fn]
        n, callees = graph[fn]
        for callee in callees:
            if callee in graph and callee not in stack and callee not in SPARQL_HELPER_NAMES:
                n += total(callee, stack | {callee})
        if not stack - {fn}:
            memo[fn] = n
        return n

    merged = {fn: total(fn, frozenset({fn})) for fn in graph if fn not in SPARQL_HELPER_NAMES}
    return {fn: n for fn, n in merged.items() if n > 0}


def load_note_producers(plots_dir: pathlib.Path) -> dict[str, list[str]]:
    """Methodology-note key -> the plot functions behind it, from the plot registry.

    ``plots/registry.py`` (#178) is pure data, so it is loaded by path; the
    ``plots`` package itself is never imported (Pitfall P2). Returns ``{}``
    when there is no registry, and LINT-04 falls back to ``plot_<key>``.
    """
    path = plots_dir / "registry.py"
    if not path.is_file():
        return {}
    import importlib.util
    spec = importlib.util.spec_from_file_location("_plot_registry", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve the module by name
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    producers: dict[str, list[str]] = {}
    for plot in module.SPECS:
        if plot.note and plot.producer not in producers.setdefault(plot.note, []):
            producers[plot.note].append(plot.producer)
    return producers


def check_lint_04(
    name: str,
    entry: dict,
    plot_call_counts: dict[str, int],
    producers: Optional[list[str]] = None,
    direct_call_counts: Optional[dict[str, int]] = None,
) -> Optional[dict]:
    """Soft-warn when a plot function issues more calls than the entry discloses.

    ``producers`` are the plot functions behind the entry, from the plot
    registry (``load_note_producers``); each is checked on its own. Without
    them, methodology key ``foo`` maps to function ``plot_foo`` (e.g.
    ``latest_ke_components`` -> ``plot_latest_ke_components``). Disclosed
    query count comes from whichever schema the entry uses:

    - ``entry["queries"]`` is a list of ``{caption, query}`` dicts (new
      multi-query schema from issue #40): disclosed_count = len(queries).
    - ``entry["sparql"]`` is a string (single-query legacy schema):
      disclosed_count = 1.
    - ``entry["sparql"]`` is a list (older alternative — kept for
      backward-compat with any pre-#40 staging): disclosed_count = len.

    Returns ``None`` when no warning applies. Per D2 in 11-CONTEXT.md the
    severity is ``LINT_04_SEVERITY`` (``"warn"`` this phase). The future
    schema-migration phase flips that constant to ``"fail"``.
    """
    counted = [(plot_call_counts.get(f, 0), f) for f in (producers or [f"plot_{name}"])]
    count, func_name = max(counted)
    if not count:
        return None
    disclosed_count = len(list(_iter_queries(entry)))
    if not disclosed_count:
        return None
    if count <= disclosed_count:
        return None
    # Overruns that only show up once helper functions are followed (#285)
    # are a warning: the static count includes alternative branches and
    # version/label lookups that a note may reasonably leave out. Direct
    # overruns stay a hard failure.
    via_helpers = (
        direct_call_counts is not None
        and direct_call_counts.get(func_name, 0) <= disclosed_count
    )
    return {
        "name": name,
        "check": "LINT-04",
        "severity": "warn" if via_helpers else LINT_04_SEVERITY,
        "message": (
            f"Plot function {func_name} issues {count} SPARQL calls"
            + (" (counting the plots helpers it calls)" if via_helpers else "")
            + f" but methodology entry discloses only {disclosed_count} "
            "query string(s)."
        ),
    }


# ---------------------------------------------------------------------------
# LINT-05: endpoint-call-budget guard
# ---------------------------------------------------------------------------


def billable_entries(entries: dict) -> int:
    """Entries that need at least one endpoint call of their own.

    An entry with no disclosed query still counts (as before); one whose every
    query an earlier entry already disclosed does not.
    """
    seen: set = set()
    count = 0
    for entry in entries.values():
        queries = [q for _, _, q in _iter_queries(entry)] if isinstance(entry, dict) else []
        if not queries or not all(q in seen for q in queries):
            count += 1
        seen.update(queries)
    return count


def enforce_call_budget(
    entries: dict,
    *,
    budget: int = DEFAULT_CALL_BUDGET,
    no_network: bool = False,
) -> None:
    """Refuse to start when the entry count exceeds the endpoint-call budget.

    Each entry costs one wrapped round-trip for LINT-01/02, plus one shared
    latest-graph resolution call per run. Entries whose every disclosed query
    repeats an earlier entry's cost nothing (run_lint sends each distinct
    query once) and are not counted. With ``budget=80`` (canary value)
    and the queries sent ``DEFAULT_WORKERS`` at a time (61 billable entries
    ran in 12.9 s on 2026-10-20), total run-time stays well under the
    LINT-05 "<2 minutes" target.

    The guard is a no-op when ``no_network=True`` because the static-only
    path issues zero endpoint calls. Raises ``BudgetExceeded`` otherwise.
    """
    if no_network:
        return
    count = billable_entries(entries)
    if count > budget:
        raise BudgetExceeded(
            f"methodology JSON has {count} entries needing endpoint calls but the endpoint-call "
            f"budget is {budget} (LINT-05). Either batch the per-entry "
            "round-trip, raise the budget with --call-budget, or split the "
            "methodology file."
        )


# ---------------------------------------------------------------------------
# LINT-06: deterministic PR-comment + JSON-report formatters
# ---------------------------------------------------------------------------


# Per-check actionable fix hints surfaced in the markdown PR comment.
FIX_HINTS = {
    "LINT-01": (
        "Test the wrapped query against the live endpoint; the SP031-class "
        "error names a specific projection/aggregate mismatch - usually a "
        "variable in the SELECT that is missing from GROUP BY."
    ),
    "LINT-02": (
        "Verify the predicate URIs exist in the latest graph. The May 2026 "
        "audit found 12 entries using the bogus `aopo:has_biological_process` "
        "form instead of `aopo:hasBiologicalEvent -> hasProcess`. Run the "
        "query directly at the SPARQL endpoint to inspect the result shape."
    ),
    "LINT-03": (
        "Add `__GRAPH_URI__` to the query OR add both "
        "`ORDER BY DESC(?graph) LIMIT 1` and "
        "`FILTER(STRSTARTS(STR(?graph), \"http://aopwiki.org/graph/\"))` so "
        "the lint can confirm a latest-snapshot constraint."
    ),
}

# Stable bot-comment marker so future idempotency work can edit-in-place.
PR_COMMENT_MARKER = "<!-- methodology-lint -->"


def _sorted_findings(findings: list[dict]) -> list[dict]:
    """Deterministic sort by ``(name, check)`` so output is byte-stable."""
    return sorted(
        findings,
        key=lambda f: (f.get("name", ""), f.get("check", "")),
    )


def format_pr_comment(
    findings: list[dict],
    *,
    methodology_path: str,
    total_entries: int,
    budget: int = DEFAULT_CALL_BUDGET,
    no_network: bool = False,
) -> str:
    """Render a deterministic markdown PR comment for the lint findings.

    Determinism: findings are sorted by ``(name, check)`` before rendering,
    so the same finding list always produces the same byte sequence. The
    header carries a ``<!-- methodology-lint -->`` HTML-comment marker so
    future idempotency work can locate and replace the prior bot comment.
    """
    findings = _sorted_findings(findings)
    fails = [f for f in findings if f.get("severity") == "fail"]
    warns = [f for f in findings if f.get("severity") == "warn"]

    lines = [
        PR_COMMENT_MARKER,
        (
            f"## Methodology lint: {total_entries} entries checked, "
            f"{len(fails)} failures, {len(warns)} warnings"
        ),
        "",
        f"Source: `{methodology_path}`",
        "",
    ]

    if fails:
        lines.append("### Failures")
        lines.append("")
        for f in fails:
            msg = f.get("message", "").replace("\n", " ")
            lines.append(
                f"- **{f['name']}** - `{f['check']}` - {msg}"
            )
            hint = FIX_HINTS.get(f["check"])
            if hint:
                lines.append(f"  > Fix hint: {hint}")
        lines.append("")

    if warns:
        lines.append("### Warnings (soft)")
        lines.append("")
        for f in warns:
            msg = f.get("message", "").replace("\n", " ")
            lines.append(
                f"- **{f['name']}** - `{f['check']}` - {msg}"
            )
        lines.append("")

    if not fails and not warns:
        lines.append("All checks passed.")
        lines.append("")

    lines.append(
        f"_Lint config: budget={budget}, no_network={str(bool(no_network))}_"
    )
    return "\n".join(lines) + "\n"


def format_json_report(
    findings: list[dict],
    *,
    methodology_path: str,
    total_entries: int,
) -> str:
    """Render a deterministic, machine-readable JSON report.

    Findings are sorted by ``(name, check)`` so byte-for-byte output is
    stable. ``indent=2`` for human-readable artifact diffs.
    """
    findings = _sorted_findings(findings)
    fails = sum(1 for f in findings if f.get("severity") == "fail")
    warns = sum(1 for f in findings if f.get("severity") == "warn")
    payload = {
        "methodology_path": methodology_path,
        "total_entries": total_entries,
        "findings": findings,
        "summary": {"fail": fails, "warn": warns},
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_lint(
    json_path: pathlib.Path,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    plots_dir: Optional[pathlib.Path] = None,
    no_network: bool = False,
    budget: int = DEFAULT_CALL_BUDGET,
    workers: int = DEFAULT_WORKERS,
) -> list[dict]:
    """Run all enabled checks and return the merged findings list.

    Per D2 in 11-CONTEXT.md, LINT-04 emits ``severity="warn"`` findings that
    do NOT change the lint's overall exit code; the future-phase schema
    migration (issue #40) flips that to ``"fail"`` via the
    ``LINT_04_SEVERITY`` constant.

    Order of work:
      1. Load JSON.
      2. LINT-05 budget guard - refuse early if oversize.
      3. AST scan of ``plots_dir`` (amortised across all entries).
      4. Per-entry static checks (LINT-03, LINT-04 AST), noting which entries
         go to the endpoint.
      5. Their distinct queries, ``workers`` at a time (``prefetch_queries``).
      6. LINT-01/02 findings from those outcomes, in entry order.
    """
    with open(json_path) as fh:
        notes = json.load(fh)

    enforce_call_budget(notes, budget=budget, no_network=no_network)

    plot_call_counts: dict[str, int] = {}
    direct_call_counts: dict[str, int] = {}
    note_producers: dict[str, list[str]] = {}
    if plots_dir is not None:
        plot_call_counts = scan_plots_dir(plots_dir)
        direct_call_counts = scan_plots_dir(plots_dir, follow_helpers=False)
        note_producers = load_note_producers(plots_dir)

    query_cache: dict = {}  # wrapped query -> outcome: a query several notes share is sent once
    session: Optional[requests.Session] = None
    latest_graph_uri: Optional[str] = None
    if not no_network:
        session = requests.Session()
        latest_graph_uri = resolve_latest_graph_uri(endpoint, session=session)

    # Pass 1: the static checks, and which entries go to the endpoint.
    per_entry: list = []  # (name, entry, static findings, needs the endpoint)
    for name, entry in notes.items():
        if not isinstance(entry, dict):
            continue
        static = check_lint_03(name, entry)
        lint03_failed = bool(static)
        lint04 = check_lint_04(name, entry, plot_call_counts, note_producers.get(name),
                               direct_call_counts)
        if lint04 is not None:
            static = static + [lint04]
        per_entry.append((name, entry, static, not no_network and _needs_endpoint(entry, lint03_failed)))

    # The endpoint queries go out ``workers`` at a time; pass 2 reads the cache.
    if not no_network:
        prefetch_queries([(n, e) for n, e, _, needed in per_entry if needed], latest_graph_uri,
                         endpoint=endpoint, workers=workers, cache=query_cache)

    findings: list[dict] = []
    for name, entry, static, needed in per_entry:
        findings.extend(static)
        if not needed:
            continue
        assert latest_graph_uri is not None  # for type-checkers
        findings.extend(
            check_lint_01_02(
                name,
                entry,
                latest_graph_uri,
                endpoint=endpoint,
                session=session,
                cache=query_cache,
            )
        )
    return findings


def _needs_endpoint(entry: dict, lint03_failed: bool) -> bool:
    """Whether LINT-01/02 send this entry's queries.

    Skip the endpoint round-trip only for an entry that failed LINT-03 and
    whose every disclosed query is truly unconstrained (no __GRAPH_URI__ and
    no ORDER BY DESC(?graph)). A partial-constraint latest_* query (ORDER BY +
    LIMIT 1 but no STRSTARTS) would still bind on the endpoint and produce
    SP030 etc., so it stays in the LINT-01/02 path.
    """
    if not lint03_failed:
        return True
    return any("__GRAPH_URI__" in q or "ORDER BY DESC(?graph)" in q
               for _, _, q in _iter_queries(entry))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", required=True, type=pathlib.Path,
                        help="Path to methodology_notes.json to lint")
    parser.add_argument("--plots-dir", default=pathlib.Path("plots"),
                        type=pathlib.Path,
                        help="Directory to AST-scan for LINT-04 (default: plots/)")
    parser.add_argument("--report", default=pathlib.Path("lint-report.md"),
                        type=pathlib.Path,
                        help="Markdown report destination")
    parser.add_argument("--json-report", default=pathlib.Path("lint-report.json"),
                        type=pathlib.Path,
                        help="Machine-readable JSON report destination")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT,
                        help="SPARQL endpoint URL")
    parser.add_argument("--no-network", action="store_true",
                        help="Skip endpoint calls; run static + AST checks only")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"LINT-01/02 queries sent at once (default {DEFAULT_WORKERS})")
    parser.add_argument("--call-budget", type=int, default=DEFAULT_CALL_BUDGET,
                        help=(
                            "LINT-05 entry-count ceiling. The lint refuses to "
                            "start when the methodology JSON has more than "
                            "this many entries (default: %(default)s)."
                        ))
    args = parser.parse_args(argv)

    try:
        findings = run_lint(
            args.json,
            endpoint=args.endpoint,
            plots_dir=args.plots_dir,
            no_network=args.no_network,
            budget=args.call_budget,
            workers=args.workers,
        )
    except BudgetExceeded as exc:
        sys.stderr.write(f"call-budget refusal: {exc}\n")
        return BUDGET_EXIT
    except InfraError as exc:
        sys.stderr.write(f"infrastructure error: {exc}\n")
        return INFRA_EXIT

    # Total entry count for the report header - re-read for accuracy.
    try:
        with open(args.json) as fh:
            total_entries = sum(1 for v in json.load(fh).values()
                                if isinstance(v, dict))
    except (OSError, ValueError):
        total_entries = len(findings)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.json_report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        format_pr_comment(
            findings,
            methodology_path=str(args.json),
            total_entries=total_entries,
            budget=args.call_budget,
            no_network=args.no_network,
        )
    )
    args.json_report.write_text(
        format_json_report(
            findings,
            methodology_path=str(args.json),
            total_entries=total_entries,
        )
    )

    has_fail = any(f.get("severity") == "fail" for f in findings)
    if findings:
        sys.stderr.write(
            f"methodology-lint: {len(findings)} finding(s); see "
            f"{args.report} and {args.json_report}\n"
        )
    return LINT_FAIL_EXIT if has_fail else PASS_EXIT


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
