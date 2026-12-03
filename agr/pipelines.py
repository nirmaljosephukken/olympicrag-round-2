"""
Three pipelines over the same TigerGraph instance and the same LLM:

  rag       vector search over all chunks -> answer                               (1 LLM call)
  graphrag  entity linking -> fixed graph retrieval + 1-hop expansion
            + graph-scoped vector search -> answer                                (1 LLM call)
  agentic   orchestrator LLM picks the next specialised agent from the evidence so far, loops,
            an evidence evaluator checks grounding before it is allowed to stop   (2-8 LLM calls)

Every run returns a Result with answer, citations, token accounting and a step-by-step trace.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any

from agr.config import SETTINGS
from agr.llm import generate, approx_tokens
from agr.parse import norm
from agr import grounding
from agr.tg import take_transports, take_calls
from agr.tools import Toolbox, Observation, Evidence, TOOL_SPECS, as_of_date, mentioned_dates


# ----------------------------------------------------------------------------- harness
@dataclass
class Step:
    n: int
    agent: str
    action: str
    args: dict
    observation: str
    found: bool
    ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    context_tokens: int = 0
    reasoning: str = ""
    via: str = ""               # transport that served the graph queries of this step (rest / mcp)


@dataclass
class Result:
    qid: str
    pipeline: str
    question: str
    answer: str
    citations: list[dict]
    confidence: str = ""
    steps: list[Step] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    context_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    latency_ms: float = 0.0
    chunks_retrieved: int = 0
    strategy_changes: int = 0
    stop_reason: str = ""
    grounded: bool = False      # every name / number of the answer stated in cited evidence (agr/grounding.py)
    grounding: str = ""         # reason / problem from the grounding check
    notes: list[str] = field(default_factory=list)   # code-written notes (e.g. ambiguity), never LLM text
    reasoning_chain: list[str] = field(default_factory=list)  # multi-hop path built by code from tool results
    trace: list[dict] = field(default_factory=list)
    status: str = ""            # answered | partial | not_in_corpus (decided by the agent, checked in code)
    missing: list[str] = field(default_factory=list)   # requested parts the corpus does not contain (partial)
    explanation: str = ""       # the agent's short account of how it reached the answer   # Round 2 trace: one entry per TigerGraph call / LLM call / step

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        return d


def chain_entry(obs: Observation, args: dict) -> str:
    """One link of the multi-hop reasoning chain, written by code from what the tool actually returned."""
    d, t = obs.data, obs.tool
    titles = lambda xs: "; ".join(x.get("title", "")[:70] for x in xs[:3])
    if not obs.found:
        return f"{t}({json.dumps(args, ensure_ascii=False)[:80]}) -> nothing found"
    if t == "entity_linker" and isinstance(d, dict):
        parts = [f"{k}={v}" for k, v in d.items() if v and k != "exact_event_titles"]
        return "linked: " + ", ".join(parts)[:160]
    if t in ("graph_search", "venue_events", "edition_hop", "athlete_medals") and isinstance(d, list):
        head = {"venue_events": f"venue '{args.get('venue', '')}' + date '{args.get('date', '')}'",
                "edition_hop": f"{args.get('direction', 'prev')} edition of {args.get('event_id', '')}",
                "graph_search": "graph search", "athlete_medals": f"athlete '{args.get('name', '')}'"}[t]
        return f"{head} -> {len(d)} event(s): {titles(d)}"
    if t == "event_profile" and isinstance(d, dict):
        return f"event profile -> {d.get('title', '')[:80]}"
    if t == "aggregate" and isinstance(d, dict):
        return (f"aggregate {args.get('sport', '')} {args.get('year', '')} {args.get('season', '')}: "
                f"{d.get('over_threshold')} of {d.get('events_found')} events over {args.get('threshold')}")
    if t == "multi_hop" and isinstance(d, dict):
        if d.get("ties"):
            return f"multi-hop start ambiguous: {len(d['ties'])} candidate events, no hop taken"
        steps = " -> ".join(c["title"][:70] for c in d.get("chain", []))
        return f"multi-hop ({d.get('how', '')}; path {'>'.join(d.get('path', [])) or 'none'}): {steps}" + \
            (f" [{d['stopped']}]" if d.get("stopped") else "")
    if t == "fact_history" and isinstance(d, dict):
        return (f"versions of {d.get('title', '')[:70]}: {len(d.get('conflicts', []))} conflict(s), "
                f"{len(d.get('changes', []))} result change(s)")
    if t == "find_documents" and isinstance(d, list):
        return f"documents -> {titles(d)}"
    if t in ("read_document", "similarity_search", "scoped_similarity"):
        return f"{t} -> {len(obs.evidence)} passage(s) from {', '.join(sorted({e.title[:60] for e in obs.evidence})[:2])}"
    return ""


class Harness:
    """State for one investigation: evidence ledger, token/time accounting, trace."""

    def __init__(self, qid: str, pipeline: str, question: str):
        self.res = Result(qid, pipeline, question, "", [])
        self.ledger: dict[str, Evidence] = {}
        self.ties: list[list[dict]] = []   # groups of events that match the question equally well
        self.versions: dict[str, dict] = {}  # event id -> fact_history data (conflicts, changes)
        self.required: dict[str, tuple[str, list[str]]] = {}  # evidence id -> (what, items a full answer names)
        self.t0 = time.time()
        take_calls()  # drop calls made before this question started (e.g. catalogue warm-up)

    def _trace(self, **kw) -> None:
        self.res.trace.append({"step": len(self.res.trace) + 1, **kw})

    def observe(self, agent: str, action: str, args: dict, obs: Observation, reasoning: str = "", llm=None):
        for e in obs.evidence:
            self.ledger[e.id] = e
        if obs.evidence and obs.tool == "participation_by_edition" and isinstance(obs.data, dict):
            self.required[obs.evidence[0].id] = ("editions", [str(r["year"]) for r in obs.data.get("rows", [])])
        if obs.evidence and obs.tool == "repeat_winners" and isinstance(obs.data, list) and len(obs.data) <= 30:
            self.required[obs.evidence[0].id] = ("athletes", [g["athlete"] for g in obs.data])
        if obs.tool == "fact_history" and isinstance(obs.data, dict):
            self.versions[obs.data["event"]] = obs.data
        if obs.tool == "event_profile" and isinstance(obs.data, dict) and \
                (obs.data.get("n_conflicts") or obs.data.get("n_changes")):
            self.versions.setdefault(obs.data.get("id", ""), {"flag": obs.data, "title": obs.data.get("title", "")})
        link = chain_entry(obs, args)
        if link:
            self.res.reasoning_chain.append(link)
        if obs.tool == "venue_events" and isinstance(obs.data, list) and len(obs.data) > 1:
            self.ties.append([{"id": e["id"], "title": e["title"], "date": e.get("date", "")} for e in obs.data])
        if obs.tool == "multi_hop" and isinstance(obs.data, dict) and len(obs.data.get("ties", [])) > 1:
            self.ties.append(obs.data["ties"])
        if obs.tool in ("similarity_search", "scoped_similarity", "read_document", "graph_rag_search"):
            self.res.chunks_retrieved += len(obs.evidence)
        self.res.tool_calls += 1
        ctx = obs.context_tokens or approx_tokens(obs.summary)
        self.res.context_tokens += ctx
        vias = take_transports()
        calls = take_calls()
        for c in calls:   # one trace step per TigerGraph call, as logged in logs/tigergraph_queries.jsonl
            self._trace(tool=action, tigergraph=True, query=c["query"], params=c["params"], rows=c["rows"],
                        ms=c["ms"], ts=c["ts"], via=c["via"], **({"error": c["error"]} if c.get("error") else {}))
        local_ms = round(obs.ms - sum(c["ms"] for c in calls), 1)
        if not calls or local_ms > 50:   # work done in code (entity linking, title matching, embedding ...)
            self._trace(tool=action if not calls else f"{action}:local", tigergraph=False, ms=max(0.0, local_ms))
        self.res.steps.append(Step(len(self.res.steps) + 1, agent, action, args, obs.summary[:1500], obs.found,
                                   round(obs.ms, 1), getattr(llm, "input_tokens", 0),
                                   getattr(llm, "output_tokens", 0), ctx, reasoning, ",".join(sorted(set(vias)))))

    def llm(self, agent: str, prompt: str, system: str | None = None, json_mode: bool = False, max_out: int = 1024):
        r = generate(prompt, system=system, json_mode=json_mode, max_output_tokens=max_out)
        self.res.input_tokens += r.input_tokens
        self.res.output_tokens += r.output_tokens
        self.res.llm_calls += 1
        return r

    def log_llm_step(self, agent: str, action: str, r, reasoning: str = "", args: dict | None = None):
        self._trace(tool="llm_" + agent, tigergraph=False, decision=action, input_tokens=r.input_tokens,
                    output_tokens=r.output_tokens, ms=round(getattr(r, "total_ms", 0) or r.ms, 1),
                    llm_ms=round(r.ms, 1), llm_key=getattr(r, "key", 0), attempts=getattr(r, "attempts", 1))
        self.res.steps.append(Step(len(self.res.steps) + 1, agent, action, args or {}, r.text[:600], True,
                                   round(r.ms, 1), r.input_tokens, r.output_tokens, 0, reasoning))

    def cite(self, ids: list[str]) -> list[dict]:
        out = []
        for i in ids:
            e = self.ledger.get(str(i).strip("[]"))
            if e:
                out.append({"evidence": e.id, "doc_id": self.cited_docs(e), "title": e.title, "url": e.url,
                            "kind": e.kind, "text": e.text[:1500]})
        return out

    def cited_docs(self, e) -> str:
        """An aggregate over many documents (a medal table, every edition of an event) is cited by the documents of
        the rows the answer uses: a row is used when the answer names one of its keys (nation code, medallist,
        year). Without keys, or when no row matches, every document of the aggregate is kept."""
        keys = getattr(e, "keys", None) or {}
        docs = [d for d in str(e.doc_id).split(",") if d]
        if not keys or not self.res.answer or len(docs) < 2:
            return e.doc_id
        used = [d for d in docs if any(k and grounding._contains(self.res.answer, k) for k in keys.get(d, []))]
        return ",".join(used) if used else e.doc_id

    def ground(self, answer: str, ids: list) -> "grounding.Grounding":
        """Run the code grounding check on the cited evidence; add a code-written ambiguity note if the answer's
        event was one of several that matched the question equally (so the ambiguity is reported, not merged)."""
        g = grounding.check(answer, [self.ledger[str(i).strip("[]")] for i in ids if str(i).strip("[]") in self.ledger],
                            self.res.question)
        self.res.grounded, self.res.grounding = g.ok, (g.problem + ": " if g.problem else "") + g.reason
        if g.ok:
            used = next((self.ledger[str(i).strip("[]")] for i in ids if str(i).strip("[]") in self.ledger), None)
            if used:
                self.res.reasoning_chain.append(f"answer '{answer[:80]}' <- {used.id} ({used.title})")
            for eid in g.events:
                v = self.versions.get(eid)
                if not v:
                    continue
                if v.get("conflicts"):
                    self.res.notes.append(f"Conflicting versions in the corpus for {v['title']}: the official record "
                                          f"({v['conflicts'][0]['official']}) and the article text "
                                          f"('{v['conflicts'][0]['text']}') disagree. The answer uses the official record.")
                elif v.get("flag", {}).get("conflict_claims"):
                    c = v["flag"]["conflict_claims"][0]
                    self.res.notes.append(f"Conflicting versions in the corpus for {v['title']}: the official record "
                                          f"(competitors/nations {c['official']}) and the article text "
                                          f"('{c['text']}', i.e. {c['text_value']}) disagree. "
                                          f"The answer uses the official record.")
                if v.get("changes") or v.get("flag", {}).get("change_claims"):
                    v = {**v, "changes": v.get("changes") or v["flag"]["change_claims"]}
                    self.res.notes.append(f"The result of {v['title']} changed after the event "
                                          f"({len(v['changes'])} statement(s), e.g. '{v['changes'][0]['text'][:160]}'). "
                                          f"The official record reflects the current result.")
            for group in self.ties:
                if any(e["id"] in g.events for e in group):
                    chosen = next(e["title"] for e in group if e["id"] in g.events)
                    note = (f"Ambiguous in the corpus: {len(group)} events match this venue and date equally "
                            f"({'; '.join(e['title'] for e in group)}). This answer is for: {chosen}.")
                    if note not in self.res.notes:
                        self.res.notes.append(note)
        return g

    def finish(self) -> Result:
        self.res.latency_ms = round((time.time() - self.t0) * 1000, 1)
        return self.res


ANSWER_RULES = """Answer rules:
- Use ONLY the evidence. Every name and number in the answer must be stated in an evidence item you cite (several
  items may be combined). Evidence ids (E3) go in "citations", never in the answer text. Write names as the
  evidence writes them (a nation given as a code such as JPN stays JPN, not a country name you supply).
- Answer what is asked, completely: a list holds every item the evidence supports and nothing else, each labelled
  (year, event, medal, winner; when listing medals or titles, state the medal type on every item: a title is gold); a count gives the number
  and what was counted; write numbers as digits (8, not eight);
  a "why" question gives the reason the evidence states.
- When sources disagree, or the question asks whether one source supersedes or establishes something, name the
  sources involved with their key facts (what each says, its source type, its date or effective time) and say which
  one holds and why (e.g. a later post repeating an earlier provisional display does not override a signed decision).
  If the fact you give comes from a provisional, draft or unverified source, say so in the answer itself. For a
  question about what the absence of a record shows, say what it does and does not establish and the status of any
  competing claims.
- asked_parts: split the question into the facts it asks for and mark each one: "stated": true only if the
  evidence gives that fact itself (a name, number, time, place, reason, list). A fact the evidence only calls unknown,
  anonymous, unverified, unconfirmed, provisional or not recorded is NOT stated (false). When the question asks
  whether something is established, proven or superseded, that judgement is the fact: true when you can give it.
  When the question asks what IS confirmed, verified or official (a confirmed value, an official duration or time)
  and the evidence says none was confirmed or recorded, list that as its own part with "stated": false (status
  partial; "nothing was confirmed" is a missing fact, not an answer to it), and still report every unconfirmed claim
  with its source.
- status: "answered" when the evidence answers every part; "partial" when some parts are present and others are not in
  the corpus (answer the present parts, list the absent ones in "missing"); "not_in_corpus" when the specific fact
  asked for is absent. If the evidence only shows that the asked fact is unknown, anonymous, unverified or not
  recorded, that fact is not in the corpus: not_in_corpus, or partial when other asked parts are present. A question
  ASKING whether something is established or proven (e.g. "does X prove Y?") is answered directly: say what the
  evidence does and does not establish.
Evidence policy (sources can disagree or change over time):
- The most authoritative evidence for the time asked wins: tier 1 (signed or official decisions, juries,
  certificates, registers) > tier 2 (scoreboards, schedules, feeds, logs) > tier 3 (news, newsletters) > tier 4
  (blogs, fan posts, volunteer or spectator notes, tourism sites, automated emails).
- A later publication does not override a signed decision; a record that repeats older data does not supersede it.
  For "as of" questions use what was effective at that time; state the effective time when the evidence gives one.
- Registrations or entries are not starters or competitors. When the evidence gives only a closely related figure
  (qualified, registered or entered instead of competed), give that figure, say exactly what it counts, and mark the
  asked figure not stated (status partial), never not_in_corpus.
- Missing evidence is not a negative fact: no record means not established, not that it did not happen.
- State what was provisional, superseded, disputed or never confirmed, and by which source."""


def _answer_json(h: Harness, agent: str, question: str, context: str) -> dict:
    prompt = (f"{ANSWER_RULES}\n\nEvidence (each item has an id in brackets):\n{context}\n\n"
              f"Question: {question}\n\nReturn JSON: {{\"answer\": str, "
              f"\"asked_parts\": [{{\"part\": str, \"stated\": bool}}], "
              f"\"status\": \"answered|partial|not_in_corpus\", "
              f"\"missing\": [str], \"explanation\": str, \"citations\": [evidence ids], "
              f"\"confidence\": \"high|medium|low\"}}")
    r = h.llm(agent, prompt, json_mode=True, max_out=900)
    j = r.json()
    h.log_llm_step(agent, "generate_answer", r)
    return j


def baseline_answer(h: Harness, j: dict) -> None:
    """One-pass baselines: the answer, status and citations as the model gave them (status by the same code rules
    as the agent); the grounding check is recorded, not enforced, so the baseline is measured as it is."""
    ans, cites, status, missing = answer_fields(j)
    h.res.status, h.res.missing = status, missing
    h.res.answer = "" if status == "not_in_corpus" else ans
    h.res.confidence, h.res.explanation = j.get("confidence", ""), str(j.get("explanation") or "")
    h.res.citations = h.cite(cites)
    if status != "not_in_corpus":
        h.ground(ans, cites)


# ----------------------------------------------------------------------------- 1. RAG
def run_rag(tb: Toolbox, qid: str, question: str, k: int | None = None) -> Result:
    h = Harness(qid, "rag", question)
    obs = tb.similarity_search(question, k=k or SETTINGS.rag_k)
    h.observe("similarity_search", "chunk_search", {"k": k or SETTINGS.rag_k}, obs)
    j = _answer_json(h, "answer_generator", question, obs.summary)
    baseline_answer(h, j)
    h.res.stop_reason = "single_pass"
    return h.finish()


# ----------------------------------------------------------------------------- 2. GraphRAG
def run_graphrag(tb: Toolbox, qid: str, question: str) -> Result:
    """Fixed retrieval sequence: link -> graph retrieval (+1-hop expansion) -> scoped chunks -> answer."""
    h = Harness(qid, "graphrag", question)
    link = tb.entity_linker(question)
    h.observe("entity_linker", "link", {}, link)
    L = link.data
    year = L["years"][0] if L["years"] else -1
    sport = L["sports"][0] if L["sports"] else ""
    obs_list = []
    if L["exact_event_titles"]:
        for t in L["exact_event_titles"][:2]:
            obs_list.append(("event_profile", {"event_id": t["event_id"]}, tb.event_profile(t["event_id"])))
    elif L["venues"]:
        obs_list.append(("venue_events", {"venue": L["venues"][0], "date": L["date_phrase"], "year": year},
                         tb.venue_events(L["venues"][0], L["date_phrase"], year)))
    elif sport or year > 0:
        o = tb.graph_search(sport=sport, year=year, season=L["season"], limit=40)
        obs_list.append(("graph_search", {"sport": sport, "year": year, "season": L["season"]}, o))
    for name, args, o in obs_list:
        h.observe("graph_retriever", name, args, o)
    # 1-hop expansion: neighbourhood of the (few) retrieved events, as a standard GraphRAG context
    events = [e for _, _, o in obs_list for e in (o.data if isinstance(o.data, list) else [o.data] if o.data else [])]
    if 0 < len(events) <= 3:
        for e in events:
            if "previous_edition" not in e:
                p = tb.event_profile(e["id"])
                h.observe("graph_retriever", "event_profile(1-hop)", {"event_id": e["id"]}, p)
    doc_ids = list({e["id"] for e in events})[:30]
    if doc_ids:
        sc = tb.scoped_similarity(question, doc_ids, k=3)
        h.observe("scoped_similarity", "chunk_search_in_docs", {"docs": len(doc_ids)}, sc)
    else:
        sc = tb.similarity_search(question, k=6)
        h.observe("similarity_search", "chunk_search(fallback)", {"k": 6}, sc)
    context = "\n".join(f"[{e.id}] ({e.title}) {e.text}" for e in h.ledger.values())
    j = _answer_json(h, "answer_generator", question, context)
    baseline_answer(h, j)
    h.res.stop_reason = "single_pass"
    return h.finish()


# ----------------------------------------------------------------------------- 3. Agentic GraphRAG
ORCH_SYSTEM = """You orchestrate tools over a TigerGraph graph built from a corpus: Wikipedia articles (Olympic events
1988-2026, films, people), fictional LA 2028 event articles, and LA 2028 source records that state their source and
publication time (some are provisional, out of date or wrong).
Graph: Event -IN_GAMES-> Games; -OF_SPORT-> Sport; -AT_VENUE-> Venue; -WON_MEDAL-> Athlete; -NEXT/PREV_EDITION-> Event;
Doc -HAS_CHUNK-> Chunk(text, vector); SourceRecord -ABOUT_EVENT-> Event; Film -FILM_CREDIT-> Person -HELD-> OfficeTerm.

Tools (one per turn):
{tools}

On your FIRST turn, also return "plan": the hops from the question to the answer as graph steps, in order (e.g.
["venue + date -> event", "event -> previous edition", "that edition -> gold medallist"], or ["blog record -> its
event", "event -> official records", "compare by tier and time"], or ["as of <date>: records published by then",
"latest tier-1 record -> value"]). Follow the plan; change it only when a hop returns nothing.
Choose the most useful next action. If the entity linker lists events, start from those event ids
(event_profile, source_records) before any text search. Use the tool that computes what is asked; never count, rank or do arithmetic
yourself: repeat_winners (same event won at several Games), participation_by_edition (one event across Games),
rank_events (events of one Games by nations/competitors), medal_table (medals per nation, with winners),
athlete_medals (one athlete's medals), athlete_leaders (who won the most / N or more golds at one Games),
film_facts (films; ratio filters), office_succession (politicians; term lengths computed).
Chains ("held immediately before/after", "two Games earlier"): multi_hop. Changed results: fact_history.
LA 2028 results, incidents, times, venues, entries: source_records(event_id) gives the event article plus every
source record about it, in time order with tiers; use it before answering. When the question names a record or a claim (a blog,
newsletter, bulletin, headline, claim, log, screen, directory ...) but no event, source_records() without event_id or graph_rag_search(query,
scope='la2028') finds the record and walks to its event and every other record about it. For "as of <date>" use the
record effective at that date (flag: published by / AFTER the 'as of' date). Reasons ("why"): read_document /
text_search / graph_rag_search. A name not found by a graph tool may be mentioned inside another article: text_search.
If a call returns nothing, change tool or filter. Before not_in_corpus, try graph_rag_search and a document search
(find_documents or text_search).
Stop when the evidence answers the question: action "final_answer".

{rules}

Reply with JSON only:
{{"plan": ["<hop>", "..."], "reasoning": "<short>", "action": "<tool or final_answer>", "args": {{...}},
  "answer": "<final_answer only>", "asked_parts": [{{"part": "<fact asked>", "stated": true}}],
  "status": "answered|partial|not_in_corpus",
  "missing": ["<part>"],
  "explanation": "<one sentence>", "citations": ["E3"], "confidence": "high|medium|low"}}"""

TOOL_FAMILY = {"entity_linker": "link", "graph_search": "graph", "venue_events": "graph", "event_profile": "graph",
               "edition_hop": "graph", "aggregate": "graph", "athlete_medals": "graph",
               "similarity_search": "vector", "scoped_similarity": "vector", "read_document": "document",
               "graph_rag_search": "vector", "athlete_leaders": "graph",
               "find_documents": "document", "fact_history": "graph", "multi_hop": "graph", "source_records": "source",
               "repeat_winners": "graph", "participation_by_edition": "graph", "medal_table": "graph",
               "film_facts": "graph", "office_succession": "graph", "rank_events": "graph", "text_search": "document"}


FEEDBACK = {
    "unsupported": "Part of the answer is not in the cited evidence. Cite every item that states it, write names and "
                   "numbers exactly as the evidence does (e.g. a nation code such as JPN, not a country name), "
                   "or gather it first. If no evidence states it, remove it from the answer and list that part "
                   "as not stated in asked_parts (the status becomes partial); never keep an unstated name.",
    "uncited": "Cite the evidence ids that state the answer.",
    "wrong_role": "A medallist is paired with the wrong medal. Use the medal each name has in the cited evidence.",
    "unknown": "Keep investigating with a different tool or filter before giving up.",
    "ids": "You wrote evidence ids (like E7) inside the answer text. Ids belong only in \"citations\"; write the names, "
           "values and years themselves in the answer.",
}
TEXT_TOOLS = {"find_documents", "text_search", "read_document"}
KEEP_FULL = 2          # the last N tool observations are shown in full; older ones are shortened
OLD_OBS_CHARS = 700
OBS_CHARS = 3500
OBS_CHARS_TOOL = {"source_records": 6500, "graph_rag_search": 6500, "film_facts": 5000, "text_search": 5000}   # records lists: every record with its flags


def render_history(history: list[tuple[str, bool]]) -> str:
    """Investigation log for the orchestrator: recent observations in full, older ones shortened (token budget)."""
    obs_idx = [i for i, (_, is_obs) in enumerate(history) if is_obs]
    recent = set(obs_idx[-KEEP_FULL:])
    out = []
    for i, (text, is_obs) in enumerate(history):
        if is_obs and i not in recent and len(text) > OLD_OBS_CHARS:
            text = text[:OLD_OBS_CHARS] + " ...[shortened]"
        out.append(text)
    return "\n".join(out)


ID_ARGS = ("event_id", "doc_id")


def resolve_evidence_ids(args: dict, ledger: dict) -> dict:
    """The agent sometimes passes an evidence id ('E73') where a document or event id is expected; it is replaced by
    the document that evidence item came from (the first one for an aggregate)."""
    if not isinstance(args, dict):
        return args
    out = dict(args)
    for k in ID_ARGS:
        v = str(out.get(k, "")).strip("[] ")
        if re.fullmatch(r"E\d+", v) and v in ledger and ledger[v].doc_id:
            out[k] = str(ledger[v].doc_id).split(",")[0]
    return out


def ground_args(action: str, args: dict, linked: dict) -> dict:
    """Argument grounding: keep tool arguments faithful to the question text.
    If the orchestrator shortened the question's date phrase, restore the verbatim phrase the linker found
    (exact date-text matching in venue_events depends on it)."""
    if not isinstance(args, dict):
        return {}
    phrase = (linked or {}).get("date_phrase", "")
    if action in ("venue_events", "graph_search", "multi_hop") and phrase and args.get("date"):
        if norm(args["date"]) and norm(args["date"]) in norm(phrase) and norm(args["date"]) != norm(phrase):
            args = {**args, "date": phrase}
    return args


def run_agentic(tb: Toolbox, qid: str, question: str, max_steps: int | None = None) -> Result:
    max_steps = max_steps or SETTINGS.max_agent_steps
    h = Harness(qid, "agentic", question)
    system = ORCH_SYSTEM.format(tools="\n".join(f"- {k}{v}" for k, v in TOOL_SPECS.items()), rules=ANSWER_RULES)
    # the entity linker always runs first: it is cheap (no LLM) and grounds every later decision
    link = tb.entity_linker(question)
    h.observe("entity_linker", "link", {"question": question}, link)
    history: list[tuple[str, bool]] = [(f"step 1 entity_linker -> {link.summary}", False)]
    as_of = as_of_date(question)
    tb.on_dates = tuple(d for _, d in mentioned_dates(question, 2028))   # records published on a date it names
    if as_of:
        history.append((f"time cutoff read from the question: as of {as_of} (pass as_of to source_records)", False))
    plan_given = False
    calls_done: dict[str, int] = {}
    # a question that names one event and several Games: every edition of that event, read once in code, so no
    # Games named in the question is missed by year-by-year searches
    ev_link = (link.data or {}).get("events") or []
    if len((link.data or {}).get("years") or []) >= 2 and ev_link:
        title = str(ev_link[0].get("title", ""))
        info = tb.event_index().get(ev_link[0].get("event_id", ""), {})
        if " – " in title and info:
            kw = {"event": title.split(" – ")[-1], "sport": info.get("sport", ""),
                  "season": "Winter" if " Winter " in title else "Summer"}
            obs = tb.participation_by_edition(**kw)
            if obs.found:
                h.observe("auto_search", "participation_by_edition", kw, obs, "every edition of the named event")
                calls_done["participation_by_edition" + json.dumps(kw, sort_keys=True, ensure_ascii=False)] = 2
                history.append((f"step 2 participation_by_edition({json.dumps(kw, ensure_ascii=False)}) [automatic: "
                                f"every edition of the event the question names] -> {obs.summary[:OBS_CHARS]}", True))
    used: set[str] = set()
    last_family, last_found, rejections, nic_pushbacks, auto_searched = "link", True, 0, 0, False
    writer_used = False
    status_pushed = False
    max_rejections = 2
    for step in range(max_steps):
        remaining = max_steps - step
        prompt = (f"Question: {question}\n\nInvestigation so far:\n" + render_history(history) +
                  ("\n(Plan already given above: do not repeat it.)" if plan_given else "") +
                  f"\n\nSteps remaining: {remaining}. "
                  + ("You MUST give final_answer now." if remaining == 1 else "Choose the next action."))
        r = h.llm("orchestrator", prompt, system=system, json_mode=True, max_out=1000)
        d = r.json()
        if not d.get("action") and remaining > 1:
            # a reply cut off or not valid JSON is not a decision (and never a not_in_corpus): ask again, shorter
            h.log_llm_step("orchestrator", "decide:unreadable", r)
            history.append((f"step {len(history) + 1} your last reply was not complete JSON (it was cut off). Reply "
                            f"again with shorter text: no plan, a one-sentence reasoning.", False))
            continue
        action, args = d.get("action", ""), d.get("args") or {}
        if action == "final_answer" and isinstance(args, dict):
            d = {**{k: args[k] for k in ANSWER_KEYS if k in args}, **{k: v for k, v in d.items() if v}}
        if not plan_given and isinstance(d.get("plan"), list) and d["plan"]:
            plan_given = True     # the plan stays at the top of the investigation log for every later decision
            history.insert(1, ("plan: " + " | ".join(str(x)[:120] for x in d["plan"][:6]), False))
        args = ground_args(action, args, link.data)
        args = resolve_evidence_ids(args, h.ledger)
        if action == "source_records" and isinstance(args, dict):
            if not args.get("event_id") and not args.get("published_before"):
                args = {**args, "query": question}
            if as_of and not args.get("as_of"):
                args = {**args, "as_of": as_of}
        if action == "graph_rag_search" and isinstance(args, dict) and as_of and not args.get("as_of"):
            args = {**args, "as_of": as_of}
        h.log_llm_step("orchestrator", f"decide:{action}", r, d.get("reasoning", ""), args)
        if action == "final_answer" or not action:
            ans, cites, status, missing = answer_fields(d)
            if status == "not_in_corpus":
                if not auto_searched and remaining > 1:
                    # minimum effort before not_in_corpus, done in code: every name in the question (and its last
                    # word, a surname or short form) is searched in the text of all articles, plus a similarity search
                    auto_searched = True
                    for obs_args in auto_search_plan(question, used):
                        name, kwargs = obs_args
                        obs = getattr(tb, name)(**kwargs)
                        h.observe("auto_search", name, kwargs, obs, "minimum search before not_in_corpus")
                        used.add(name)
                        summ = obs.summary if len(obs.summary) < 1500 else obs.summary[:1500] + " ...[truncated]"
                        history.append((f"step {len(history) + 1} {name}({json.dumps(kwargs, ensure_ascii=False)}) "
                                        f"[automatic search before not_in_corpus] -> {summ}", True))
                    history.append((f"step {len(history) + 1} evidence_evaluator: automatic searches above were run "
                                    f"before accepting not_in_corpus; answer from them if they hold the fact.", False))
                    continue
                todo = ([] if used & {"similarity_search", "graph_rag_search"} else ["graph_rag_search"]) + \
                       ([] if used & TEXT_TOOLS else ["find_documents or text_search"])
                if todo and remaining > 2 and nic_pushbacks < 2:
                    nic_pushbacks += 1   # never conclude not_in_corpus after a single empty search
                    history.append((f"step {len(history) + 1} evidence_evaluator: before not_in_corpus, also try "
                                    f"{' and '.join(todo)} (missing evidence is not a negative fact).", False))
                    continue
                h._trace(tool="evidence_evaluator", tigergraph=False, ok=True, ms=0.0)
                related = related_figure(h, d, question)
                if related:   # the agent reports a related figure the evidence states: a partial answer, not nothing
                    return accept(h, d, related[0], related[1], ["the figure asked for is not stated in the corpus"],
                                  "partial: related figure stated in the evidence")
                return not_in_corpus(h, d, cites, "the agent found no evidence that answers the question")
            if ANSWER_MODEL and not writer_used:
                writer_used = True   # optional: a stronger model writes the final answer from the cited evidence
                d2 = write_answer(h, question, d, ans, cites)
                if d2:
                    a2, c2, s2, m2 = answer_fields(d2)
                    if s2 != "not_in_corpus" and h.ground(a2, c2).ok:
                        d, ans, cites, status, missing = d2, a2, c2, s2, m2
            if not cites and h.ledger:   # no citations given: cite the gathered items that state the answer
                found = grounding.check(ans, list(h.ledger.values()), question)
                if found.ok:
                    cites = list(found.supporting)
            g = h.ground(ans, cites)
            if not g.ok and g.problem == "unsupported":
                # the missing names / numbers may be in evidence the agent gathered but did not cite: cite it
                extra = complete_citations(h, ans, cites, question)
                if extra:
                    cites = cites + extra
                    g = h.ground(ans, cites)
            if g.ok and g.supporting:      # cite selectively: keep the items that state part of the answer
                cites = [c for c in cites if str(c).strip("[]") in set(g.supporting)] or cites
            h.res.steps.append(Step(len(h.res.steps) + 1, "evidence_evaluator", "check_grounding",
                                    {"answer": ans, "citations": cites}, h.res.grounding, g.ok, 0.0))
            h._trace(tool="evidence_evaluator", tigergraph=False, ok=g.ok, ms=0.0)
            gap = completeness_gap(h, ans, cites, question)
            if g.ok and not gap and not status_pushed and remaining > 1:
                note = status_gap(h, ans, cites)
                if note:   # one push-back only: never counted as a rejection, never withholds an answer
                    status_pushed = True
                    history.append((f"step {len(history) + 1} evidence_evaluator: STATUS MISSING: {note}", False))
                    continue
            if g.ok and gap and rejections < max_rejections and remaining > 1:
                rejections += 1
                history.append((f"step {len(history) + 1} evidence_evaluator: INCOMPLETE answer: {gap}", False))
                continue
            if g.ok:
                return accept(h, d, ans, cites, missing, "evidence_sufficient: " + g.reason)
            if rejections >= max_rejections or remaining <= 1:
                return withhold(h, g)
            rejections += 1
            hint = FEEDBACK["ids"] if re.search(r"\bE\d+\b", g.reason) else FEEDBACK.get(g.problem, "")
            history.append((f"step {len(history) + 1} evidence_evaluator REJECTED answer '{ans[:300]}': {g.reason}. "
                            f"{hint}", False))
            continue
        fn = getattr(tb, action, None)
        if action not in TOOL_SPECS or fn is None:
            history.append((f"step {len(history) + 1} invalid action '{action}'", False))
            continue
        call_key = action + json.dumps(args, sort_keys=True, ensure_ascii=False)
        if call_key in calls_done:   # the same call again returns the same result: say so instead of re-running it
            history.append((f"step {len(history) + 1} {action}({json.dumps(args, ensure_ascii=False)}) was already run "
                            f"(step {calls_done[call_key]}) with the same arguments and gave the result above. Use a "
                            f"different tool or different arguments (e.g. text_search for a name, read_document with "
                            f"contains=, graph_rag_search with the question).", False))
            continue
        calls_done[call_key] = len(history) + 1
        try:
            obs = fn(**args)
        except Exception as ex:  # bad args from the LLM -> tell it, keep going
            obs = Observation(action, f"error: {type(ex).__name__}: {str(ex)[:200]}", [], False)
        fam = TOOL_FAMILY.get(action, action)
        if fam != last_family and not last_found:
            h.res.strategy_changes += 1
        last_family, last_found = fam, obs.found
        h.observe(action, action, args, obs, d.get("reasoning", ""))
        used.add(action)
        lim = OBS_CHARS_TOOL.get(action, OBS_CHARS)
        summary = obs.summary if len(obs.summary) < lim else obs.summary[:lim] + " ...[truncated]"
        history.append((f"step {len(history) + 1} {action}({json.dumps(args, ensure_ascii=False)}) -> {summary}", True))
        if action == "text_search" and not obs.found and not used & {"graph_rag_search", "similarity_search"}:
            # an exact phrase found nothing: run the hybrid TigerGraph retrieval with the question once
            kw = {"query": question, "k": 5}
            o = tb.graph_rag_search(**kw)
            h.observe("auto_search", "graph_rag_search", kw, o, "the phrase was not found; vector search + graph walk")
            used.add("graph_rag_search")
            history.append((f"step {len(history) + 1} graph_rag_search({json.dumps(kw, ensure_ascii=False)}) "
                            f"[automatic: the exact phrase was not found; search 1-3 word names, not sentences] -> "
                            f"{o.summary[:OBS_CHARS_TOOL['graph_rag_search']]}", True))
        if action == "text_search" and obs.found and "source_records" not in used and isinstance(obs.data, list) \
                and any(str(x.get("doc_id", "")) in tb.record_ids() for x in obs.data):
            # the phrase was found in a dated source record: read it as a record (source, time, tier, flags) together
            # with every other record about its event, so a blog or a headline is never weighed on its own
            kw = {"query": question, "as_of": as_of}
            o = tb.source_records(**kw)
            h.observe("auto_search", "source_records", kw, o, "a text hit is a source record: read its event's records")
            used.add("source_records")
            history.append((f"step {len(history) + 1} source_records({json.dumps(kw, ensure_ascii=False)}) [automatic: "
                            f"a text hit is a dated source record] -> {o.summary[:OBS_CHARS_TOOL['source_records']]}",
                            True))
        follow = scoped_follow_up(tb, question, action, obs)
        if follow:   # a rare name found in 1-3 articles: the passages of those articles closest to the question
            h.observe("scoped_similarity", "scoped_similarity", follow[0], follow[1], "passages near the question "
                      "inside the few articles that mention the phrase")
            history.append((f"step {len(history) + 1} scoped_similarity({json.dumps(follow[0], ensure_ascii=False)}) "
                            f"[automatic: vector search inside the articles found] -> {follow[1].summary[:OBS_CHARS]}",
                            True))
    # budget exhausted: answer from what we have
    context = "\n".join(f"[{e.id}] ({e.title}) {e.text}" for e in h.ledger.values())
    j = _answer_json(h, "answer_generator", question, context[:24000])
    ans, cites, status, missing = answer_fields(j)
    if status == "not_in_corpus":
        return not_in_corpus(h, j, cites, "step budget exhausted without evidence that answers the question")
    g = h.ground(ans, cites)
    return accept(h, j, ans, cites, missing, "step_budget_exhausted: " + g.reason) if g.ok else withhold(h, g)


ANSWER_MODEL = __import__("os").getenv("ANSWER_MODEL", "")   # optional stronger model for the final answer only


def write_answer(h: Harness, question: str, d: dict, draft: str, cites: list[str]) -> dict:
    """Answer writer (only with ANSWER_MODEL set): rewrites the orchestrator's draft from the cited evidence with a
    stronger model, under the same answer rules. The result is checked by the same grounding code; if it fails,
    the draft is kept."""
    items = [h.ledger[str(c).strip("[]")] for c in cites if str(c).strip("[]") in h.ledger] or list(h.ledger.values())
    context = "\n".join(f"[{e.id}] ({e.title}) {e.text[:2500]}" for e in items)[:16000]
    prompt = (f"{ANSWER_RULES}\n\nEvidence (each item has an id in brackets):\n{context}\n\nQuestion: {question}\n"
              f"Draft answer: {draft}\n\nWrite the final answer from the evidence (improve the draft: complete, "
              f"precise, every name and number from the evidence). Return JSON: {{\"answer\": str, "
              f"\"asked_parts\": [{{\"part\": str, \"stated\": bool}}], \"missing\": [str], "
              f"\"explanation\": str, \"citations\": [evidence ids], \"confidence\": \"high|medium|low\"}}")
    try:
        r = generate(prompt, model=ANSWER_MODEL, json_mode=True, max_output_tokens=2000)
    except RuntimeError:
        return {}
    h.res.input_tokens += r.input_tokens
    h.res.output_tokens += r.output_tokens
    h.res.llm_calls += 1
    h.log_llm_step("answer_writer", "write_answer", r)
    return r.json()


def scoped_follow_up(tb: Toolbox, question: str, action: str, obs: Observation):
    """After a text search that finds a phrase in only 1-3 articles, run TigerGraph vector search restricted to the
    chunks of those articles (chunk_search_in_docs) with the question itself: one passage per article is centred on
    the phrase, but the sentence that answers the question (a reason, a date) can sit elsewhere in the article.
    Returns (args, observation) or None."""
    if action != "text_search" or not obs.found or not isinstance(obs.data, list):
        return None
    docs = sorted({str(h.get("doc_id", "")) for h in obs.data if h.get("doc_id")})
    if not 1 <= len(docs) <= 3 or all(d.startswith("SYN-LA28-S") for d in docs):
        return None
    args = {"query": question, "doc_ids": docs, "k": 3}
    try:
        o = tb.scoped_similarity(**args)
    except Exception:   # never let a helper search break the investigation
        return None
    seen = {e.text[:200] for e in obs.evidence}
    return (args, o) if o.found and any(e.text[:200] not in seen for e in o.evidence) else None


def complete_citations(h: Harness, ans: str, cites: list[str], question: str) -> list[str]:
    """Evidence items already gathered (not cited) that state the names and numbers the cited ones lack. Only returns
    items when, with them, every name and number of the answer is stated; otherwise []."""
    cited = {str(c).strip("[]") for c in cites}
    rest = [e for i, e in h.ledger.items() if i not in cited]
    if not rest:
        return []
    full = grounding.check(ans, [h.ledger[c] for c in cited if c in h.ledger] + rest, question)
    if not full.ok:
        return []
    return [i for i in full.supporting if i not in cited]


def auto_search_plan(question: str, used: set[str]) -> list[tuple[str, dict]]:
    """Searches run in code before not_in_corpus is accepted: each name in the question (and, for a multi-word name,
    its last word: a surname or the short form of a title) as an exact phrase, then a similarity search."""
    plan, seen = [], set()
    for n in grounding.names_in(question)[:3]:
        for v in [n] + ([n.split()[-1]] if len(n.split()) > 1 and len(n.split()[-1]) >= 5 else []):
            if norm(v) not in seen:
                seen.add(norm(v))
                plan.append(("text_search", {"phrase": v, "k": 4}))
    if not used & {"similarity_search", "graph_rag_search"}:
        plan.append(("graph_rag_search", {"query": question, "k": 4}))
    if "source_records" not in used:   # the dated source records closest to the question, and their events' records
        plan.append(("source_records", {"query": question, "as_of": as_of_date(question)}))
    return plan[:6]


NOT_FINAL_ITEM = re.compile(r"provisional wording|\bPROVISIONAL\b|\bunverified\b|could not be verified|"
                            r"\bunconfirmed\b|\bdraft\b|\bprojected\b|\bestimate[ds]?\b", re.I)
NOT_FINAL_ANSWER = re.compile(r"provisional|preliminary|unofficial|unconfirmed|unverified|not (?:yet )?(?:a )?"
                              r"(?:final|official|confirmed|verified|certified|measured)|draft|superseded|replaced|"
                              r"overturned|corrected|estimate|projected|claim", re.I)


def status_gap(h: Harness, ans: str, cites: list[str]) -> str:
    """An answer that cites evidence marked provisional, draft, unverified or estimated must say so in the answer
    itself (the evidence policy asks for the status; this checks it in code). Returns the request, or ''."""
    flagged = [h.ledger[str(c).strip("[]")] for c in cites if str(c).strip("[]") in h.ledger
               and NOT_FINAL_ITEM.search(h.ledger[str(c).strip("[]")].text)]
    if not flagged or NOT_FINAL_ANSWER.search(ans or ""):
        return ""
    names = ", ".join(sorted({e.title[:60] for e in flagged})[:3])
    return (f"the answer cites evidence that is provisional, draft, unverified or an estimate ({names}) but does not "
            f"say so. State in the answer which facts are provisional / unverified / superseded and what the final "
            f"or official record says (with its time), or why nothing is confirmed.")


def completeness_gap(h: Harness, ans: str, cites: list[str], question: str = "") -> str:
    """When the answer cites a full table from a tool (every edition of an event, every repeat winner), every row
    must appear in the answer. Returns what is left out, or ''. When the question itself names the years it asks
    about, only those editions are required."""
    asked_years = set(re.findall(r"\b(?:19|20)\d\d\b", question or ""))
    for c in cites:
        c = str(c).strip("[]")
        if c in h.required:
            what, items = h.required[c]
            if what == "editions":
                # a year the table does not have must not get a value in the answer (no winner from memory)
                for m in re.finditer(r"\b((?:19|20)\d\d)\b[^;\n]{0,4}?[:\-–(]\s*([^;\n]{0,60})", ans):
                    y, rest = m.group(1), m.group(2)
                    if y not in items and re.search(r"[A-Z][a-z]", rest) and \
                            not re.search(r"\b(not|no|none|absent|missing|unknown|without)\b", rest, re.I):
                        return (f"the cited table [{c}] has no {y} edition, yet the answer gives a value for {y}. "
                                f"The corpus does not record it: say that {y} is not in the corpus.")
            if what == "editions" and len(asked_years) >= 2:
                items = [x for x in items if x in asked_years]
            left = [x for x in items if not grounding._contains(ans, x)]
            if left:
                return (f"the cited table [{c}] lists {len(items)} {what} but the answer leaves out "
                        f"{', '.join(left[:12])}. Include every row, each labelled, or say why one is excluded.")
    return ""


ANSWER_KEYS = ("answer", "asked_parts", "fact_stated", "status", "missing", "explanation", "citations",
               "confidence")
NOT_FOUND = {"", "unknown", "none", "n a", "not in corpus", "not in the corpus", "not_in_corpus", "null"}


def strip_evidence_ids(ans: str) -> tuple[str, list[str]]:
    """Evidence ids written inside the answer text ('... gold [E15, E16]') are a formatting slip: they are moved to the
    citations and removed from the text, so the answer is checked on its content."""
    ids = re.findall(r"\bE\d+\b", ans or "")
    if not ids:
        return ans, []
    text = re.sub(r"\s*[\[(]\s*E\d+(?:\s*(?:,|;|and|&)\s*E\d+)*\s*[\])]", "", ans)
    text = re.sub(r"\s*\bE\d+\b(?:\s*(?:,|;|and|&)\s*\bE\d+\b)*", "", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text).strip()
    return text, list(dict.fromkeys(ids))


def answer_fields(d: dict) -> tuple[str, list[str], str, list[str]]:
    """(answer text, citation ids, status, missing parts) from the agent's JSON, with the status decided in code:
    an empty / 'unknown' answer is not_in_corpus; otherwise the agent's asked_parts decide it: no part stated ->
    not_in_corpus, some parts not stated -> partial (those parts are the missing ones), all stated -> answered.
    Without asked_parts, the missing list (or the older fact_stated field) decides."""
    ans = d.get("answer")
    ans = json.dumps(ans, ensure_ascii=False) if isinstance(ans, (list, dict)) else str(ans or "")
    cites = [str(c) for c in (d.get("citations") or [])] if isinstance(d.get("citations"), list) else []
    ans, inline = strip_evidence_ids(ans)
    cites += [c for c in inline if c not in cites]
    missing = [str(m) for m in (d.get("missing") or []) if str(m).strip()] if isinstance(d.get("missing"), list) else []
    status = str(d.get("status") or "").strip().lower()
    stated = str(d.get("fact_stated") or "").strip().lower()
    parts = [x for x in (d.get("asked_parts") or []) if isinstance(x, dict) and str(x.get("part", "")).strip()] \
        if isinstance(d.get("asked_parts"), list) else []
    if parts:
        is_true = lambda v: v is True or str(v).strip().lower() in ("true", "yes", "1")
        absent = [str(x["part"]) for x in parts if not is_true(x.get("stated"))]
        stated = "no" if len(absent) == len(parts) else ("partly" if absent else "yes")
        missing = missing or absent
    if status == "not_in_corpus" or norm(ans) in NOT_FOUND or stated == "no":
        return ans, cites, "not_in_corpus", missing
    if stated == "partly" and not missing:
        missing = ["part of what was asked is not stated in the corpus"]
    if stated == "yes":
        return ans, cites, "answered", []
    return ans, cites, "partial" if missing else "answered", missing


def accept(h: Harness, d: dict, ans: str, cites: list[str], missing: list[str], reason: str) -> Result:
    h.res.answer, h.res.confidence = ans, d.get("confidence", "")
    h.res.citations = h.cite(cites)
    h.res.status, h.res.missing = ("partial" if missing else "answered"), missing
    h.res.explanation = str(d.get("explanation") or "")
    h.res.stop_reason = reason
    return h.finish()


def not_in_corpus(h: Harness, d: dict, cites: list[str], reason: str) -> Result:
    """The agent concluded the corpus does not answer the question. Cited items (e.g. a record that lists anonymous
    entries) are kept as the evidence for that conclusion."""
    h.res.answer, h.res.status, h.res.confidence = "", "not_in_corpus", d.get("confidence", "")
    said = d.get("answer")
    if said and norm(str(said)) not in NOT_FOUND:   # what the agent did find goes into the explanation
        h.res.notes.append(f"What the corpus does say: {str(said)[:600]}")
    h.res.citations = h.cite(cites)
    h.res.missing = [str(m) for m in (d.get("missing") or [])] if isinstance(d.get("missing"), list) else []
    h.res.explanation = str(d.get("explanation") or "") or reason
    h.res.grounded, h.res.grounding = True, "not_in_corpus: " + reason
    h.res.stop_reason = "not_in_corpus: " + reason
    return h.finish()


def related_figure(h: Harness, d: dict, question: str):
    """A not_in_corpus decision whose own text reports a number that the question does not contain and that the
    gathered evidence states (e.g. '48 athletes qualified, but the number who started is not stated') is released as
    a partial answer with that text, cited to the evidence that states it. Returns (answer, citations) or None."""
    said = str(d.get("answer") or "")
    nums = [n for n in grounding.numbers_in(said) if not grounding._has_number(question, n)]
    if not nums or norm(said) in NOT_FOUND:
        return None
    g = grounding.check(said, list(h.ledger.values()), question)
    if not g.ok or not g.supporting:
        return None
    h.res.grounded, h.res.grounding = True, g.reason
    return said, list(g.supporting)


def withhold(h: Harness, g) -> Result:
    """Never release a rejected answer: report not_in_corpus and say why, in code."""
    h.res.answer, h.res.status, h.res.confidence, h.res.citations = "", "not_in_corpus", "low", []
    h.res.grounded, h.res.grounding = False, "withheld after review"
    h.res.notes.append(f"Answer withheld: the proposed answer failed the grounding check ({g.reason}).")
    for group in h.ties:
        h.res.notes.append("Candidates that match the question equally: " + "; ".join(e["title"] for e in group) + ".")
    h.res.explanation = "No answer could be grounded in the evidence found."
    h.res.stop_reason = f"withheld_after_review: {g.reason}"
    return h.finish()


PIPELINES = {"rag": run_rag, "graphrag": run_graphrag, "agentic": run_agentic}
