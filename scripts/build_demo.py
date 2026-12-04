"""
Build the data file of the demo page (docs/data.json) from the result files in the repository.

    python scripts/build_demo.py            -> docs/data.json   (docs/index.html is the page; it reads this file)

The page has three parts: what the system is and its measured results, an explorer of every recorded answer (public and
held-out questions, with the published answer, our score, citations and the full trace), and a live box that sends a new
question to a locally running server (python -m agr.web), which runs the same agent against TigerGraph.
No secrets go into the page or the data file: only answers, traces and scores that are already in the repository.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def answers_with_gold(answers: Path, questions: Path, score: Path, label: str) -> list[dict]:
    qs = {q["qid"]: q for q in load_jsonl(questions)}
    sc = {r["qid"]: r for r in (load_json(score) or {}).get("questions", [])}
    full = {r["qid"]: r for r in load_jsonl(answers.with_suffix(".full.jsonl"))}
    out = []
    for a in load_jsonl(answers):
        q = qs.get(a["qid"], {})
        s = sc.get(a["qid"], {})
        out.append({"set": label, "qid": a["qid"], "question": q.get("question", ""), "gold_status": q.get("status"),
                    "gold_answer": q.get("answer"), "gold_docs": q.get("gold_doc_ids", []), "status": a["status"],
                    "answer": a["answer"], "explanation": a["explanation"], "citations": a["citations"],
                    "score": s.get("score"), "style": s.get("style"), "input_tokens": a["input_tokens"],
                    "output_tokens": a["output_tokens"], "latency_ms": a["latency_ms"], "trace": a["trace"],
                    "missing": full.get(a["qid"], {}).get("missing", []),
                    "stop_reason": full.get(a["qid"], {}).get("stop_reason", ""),
                    "grounding": full.get(a["qid"], {}).get("grounding", "")})
    return out


def summary(score: Path, metrics: Path | None = None, answers: Path | None = None) -> dict:
    s = (load_json(score) or {}).get("summary", {})
    m = ((load_json(metrics) or {}).get("public", {}) if metrics else {})
    if not m and answers and answers.exists():   # efficiency figures computed from the answer file itself
        import importlib.util
        spec = importlib.util.spec_from_file_location("metrics", ROOT / "scripts" / "metrics.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m = mod.split_metrics(answers, None, None)
    keep = ("accuracy_pct", "full_credit", "status_matches", "citation_precision_avg", "citation_recall_avg",
            "tokens_per_correct_answer", "grounding_report", "accuracy_by_style")
    out = {k: s.get(k) for k in keep}
    for k in ("tokens_per_question_avg", "llm_calls_per_question_avg", "tigergraph_queries_per_question_avg",
              "latency_ms_p50", "latency_ms_p95", "latency_ms_avg", "answers_with_tigergraph_step"):
        if k in m:
            out[k] = m[k]
    return out


def main() -> int:
    r = ROOT / "results"
    data = {
        "graph_counts": load_json(ROOT / "graph_counts.json"),
        "runs": [
            {"name": "Public, final run (submitted, Gemini 3.8 Flash)", "code": "1496dfe",
             **summary(r / "score_public.json", ROOT / "metrics.json")},
            {"name": "Public, third audit (flash-lite, previous submission)", "code": "a804198",
             **summary(r / "score_public_a804198.json", r / "metrics_a804198.json")},
            {"name": "Public, second audit", "code": "48c28fb",
             **summary(r / "score_public_48c28fb.json", r / "metrics_48c28fb.json")},
            {"name": "Public, first audit fixes", "code": "a16caba",
             **summary(r / "score_public_a16caba.json", r / "metrics_a16caba.json")},
            {"name": "Public, hybrid retrieval before the audit fixes", "code": "ffa687e",
             **summary(r / "score_public_ffa687e_run3.json", r / "metrics_ffa687e_run3.json")},
            {"name": "Public, previous submission (before hybrid retrieval)", "code": "f7100e4",
             **summary(r / "score_public_f7100e4.json", r / "metrics_f7100e4.json")},
            {"name": "Public, previous final run (45 s LLM timeout)", "code": "50825c5",
             **summary(r / "score_public_a5ebfdc.json", r / "metrics_a5ebfdc.json")},
            {"name": "Public, fast-period run", "code": "06930bd",
             **summary(r / "score_public_06930bd.json", r / "metrics_06930bd.json")},
            {"name": "Public, repeatability run A", "code": "c0c43ec", **summary(r / "score_run_A.json", answers=r / "run_A_public.jsonl")},
            {"name": "Public, repeatability run B", "code": "c0c43ec", **summary(r / "score_run_B.json", answers=r / "run_B_public.jsonl")},
            {"name": "Held-out, submitted run (39 questions, answers computed by code)", "code": "1496dfe",
             **summary(r / "score_heldout_1496dfe.json", answers=r / "heldout_1496dfe.jsonl")},
            {"name": "Held-out, third audit (flash-lite, 39 questions)", "code": "a804198",
             **summary(r / "score_heldout_a804198.json", answers=r / "heldout_a804198.jsonl")},
            {"name": "Held-out, second audit (39 questions)", "code": "48c28fb",
             **summary(r / "score_heldout_48c28fb.json", answers=r / "heldout_48c28fb.jsonl")},
            {"name": "Held-out, first audit fixes (39 questions)", "code": "a16caba",
             **summary(r / "score_heldout_a16caba.json", answers=r / "heldout_a16caba.jsonl")},
            {"name": "Held-out, previous submission code (39 questions, answers computed by code)", "code": "e890a5f",
             **summary(r / "score_heldout_e890a5f.json", answers=r / "heldout_e890a5f.jsonl")},
            {"name": "Held-out, earlier code (39 questions, answers computed by code)", "code": "c0c43ec",
             **summary(r / "score_heldout.json", answers=r / "answers_heldout.jsonl")},
            {"name": "Baseline: RAG (1 LLM call)", "code": "1496dfe",
             **summary(r / "score_baseline_rag.json", r / "metrics_baseline_rag.json")},
            {"name": "Baseline: GraphRAG (1 LLM call)", "code": "1496dfe",
             **summary(r / "score_baseline_graphrag.json", r / "metrics_baseline_graphrag.json")},
            {"name": "Baseline: RAG, flash-lite (1 LLM call)", "code": "a804198",
             **summary(r / "score_baseline_rag_a804198.json", r / "metrics_baseline_rag_a804198.json")},
            {"name": "Baseline: GraphRAG, flash-lite (1 LLM call)", "code": "a804198",
             **summary(r / "score_baseline_graphrag_a804198.json", r / "metrics_baseline_graphrag_a804198.json")},
            {"name": "Baseline: RAG, earlier run (1 LLM call)", "code": "fca70f6",
             **summary(r / "score_baseline_rag_fca70f6.json", r / "metrics_baseline_rag_fca70f6.json")},
            {"name": "Baseline: GraphRAG, earlier run (1 LLM call)", "code": "fca70f6",
             **summary(r / "score_baseline_graphrag_fca70f6.json", r / "metrics_baseline_graphrag_fca70f6.json")},
        ],
        "heldout_note": "The held-out set is no longer fully untouched: some fixes made after the c0c43ec run (for example citing supporting evidence the answer left uncited) were prompted by held-out misses. The hidden set remains the real test.",
        "repeatability": (load_json(r / "compare_A_B.json") or {}).get("summary"),
        "repeatability_rows": [{k: q.get(k) for k in ("qid", "score_a", "score_b", "status_a", "status_b")}
                               for q in (load_json(r / "compare_A_B.json") or {}).get("questions", [])],
        "answers": answers_with_gold(ROOT / "answers_public.jsonl", ROOT / "data/questions/questions_public.jsonl",
                                     r / "score_public.json", "public")
        + answers_with_gold(r / "heldout_1496dfe.jsonl", ROOT / "data/questions/questions_heldout.jsonl",
                            r / "score_heldout_1496dfe.json", "held-out")
        + answers_with_gold(ROOT / "answers_hidden.jsonl", ROOT / "data/questions/questions_hidden.jsonl",
                            r / "no_score_for_hidden.json", "hidden"),   # no answer key: unscored
    }
    out = ROOT / "docs" / "data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {len(data['answers'])} answers, {out.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
