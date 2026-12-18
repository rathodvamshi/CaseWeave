"""Ticket decisions and response construction. No text generation or remote calls."""
from __future__ import annotations

import re
from time import perf_counter_ns

from .calibration import calibrate_confidence
from .language import MODULES, classify, codes, message, words
from .search import Hit, Search
from .decisions import (GAP, TECH, clarity, conflict, missing_evidence, out_of_scope,
                        reliable, supporting_issue)

ESCALATED = "This ticket has been escalated to the technical team."


def public_escalation() -> dict:
    return {"summary": ESCALATED, "steps": [], "audience": "client"}


def manual(reason: str, module: str, missing: list[str], confidence: float = 0.96) -> dict:
    return {
        "solvable_by_ai": {"value": False, "confidence": confidence, "reason": reason},
        "clarity": clarity(module, missing), "classification": {"module": module},
        "requires_technical_team": False, "visibility": "manual",
        "solution": None, "technical_solution": None, "citations": [],
        "similar_ticket_ids": [], "confidence": 0.0,
    }


def citation(hit: Hit) -> dict:
    return {"id": hit.doc.id, "source_type": "module_note" if hit.doc.note else "ticket",
            "relevance": round(hit.score, 4)}


def public_steps(hit: Hit, clear: bool) -> list[str]:
    doc = hit.doc
    if doc.restricted:
        raise ValueError("Private repair cannot become a public step.")
    steps = list(doc.steps)
    if not clear:
        if steps and steps[0].lower().startswith("ask for "):
            steps = steps[1:]
        condition = "Only proceed if support confirms the same cause."
        if doc.cause:
            condition = "Confirm that this past diagnosis applies first. " + doc.cause
        return [condition, *steps]
    return steps


def private_fix(hit: Hit, clear: bool) -> dict:
    doc = hit.doc
    # Some historical step lists omit component names or prerequisites.
    _, marker, detail = doc.summary.partition("Assigned developer only:")
    steps = re.split(r"(?<=\.)\s+", detail.strip()) if marker else list(doc.steps)
    steps = [step[:1].upper() + step[1:] for step in steps]
    if not clear:
        steps.insert(0, "Do not apply the repair until the missing evidence and prerequisites are verified.")
    return {"root_cause_hypothesis": doc.cause or "Confirm the affected component.",
            "fix_steps": steps}


def resolve(ticket: dict, search: Search) -> dict:
    text = message(ticket)
    module = classify(text, ticket.get("module"))
    if out_of_scope(text, search):
        if re.search(r"\b(?:vpn|hardware|scanner|licen[cs]e|workshop|subscription)\b", text):
            module = "other"
        missing = ["requested scope, participants or quantity, and timing"] if GAP.search(text) else []
        result = manual("This request needs human review outside routine ERP troubleshooting.", module, missing)
        if missing:
            result["clarity"]["suggested_rewrite"] = "Please arrange [service] for [scope and people] by [date]."
        return result

    ranked = search.rank(text, module)
    keys = codes(text)
    known = keys.issubset(search.by_code)
    candidates = [h for h in ranked if reliable(h, known)]
    preflight = search.graph.preflight_check(module, words(text), keys, candidates)
    if module == "other" and preflight.consensus_module != "other":
        module = preflight.consensus_module
    issue = conflict(text, candidates)
    if not issue and preflight.visibility_conflict and not (candidates and candidates[0].exact):
        issue = "the exact record, its current state and which output is wrong"
    # When the strongest match fails its evidence test, don't fall through to a
    # weaker match from a different workflow.
    best = ranked[0] if ranked and ranked[0] in candidates and not issue else None
    if best and best.doc.handoff:
        return manual("The closest resolved case was referred to a human team.", module,
                      missing_evidence(text, module, ranked), confidence=0.75)
    if best:
        module = best.doc.module
    missing = [issue] if issue else missing_evidence(text, module, ranked)
    clear = not missing
    if missing and not GAP.search(text) and not (best and best.exact):
        best = None
    if best and not best.exact and text.startswith(("how do", "how can", "how to")):
        # A troubleshooting case isn't necessarily a guide to performing the action.
        if not best.doc.note and len(best.anchors) < 3:
            best = None
    # A service failure without a matching repair still warrants escalation.
    tech = bool((best and best.doc.restricted) or TECH.search(text))
    if best and tech != best.doc.restricted:
        best = None
    private = None
    citations = []
    confidence = 0.0
    if best:
        doc = best.doc
        citations.append(citation(best))
        runner_up = max((h.score for h in ranked if h is not best), default=0)
        margin = max(0.0, best.score - runner_up)
        confidence = calibrate_confidence(best.score, margin, clear, best.exact, preflight.verified)
        if tech:
            private = private_fix(best, clear)
            solution = public_escalation()
        else:
            summary = doc.summary
            if not doc.note:
                case = summary.removeprefix("after asking, ")
                summary = "Compare this past case before acting. " + case[:1].upper() + case[1:]
            if not clear:
                summary = "A possible match was found. Confirm the missing details before acting."
            solution = {"summary": summary, "steps": public_steps(best, clear),
                        "audience": doc.role if doc.role in ("support", "functional") else "client"}
        extra = supporting_issue(text, best, candidates[1:])
        if extra:
            citations.append(citation(extra))
            solution["steps"] += public_steps(extra, clear)
    elif tech:
        solution = public_escalation()
        private = {"root_cause_hypothesis": "No reliable diagnosis in the knowledge base.",
                   "fix_steps": ["Review the reported failure and confirm the cause before making changes."]}
    elif not clear:
        solution = {"summary": "More information is needed before a fix can be recommended.",
                    "steps": ["Provide the requested details without passwords or personal data."],
                    "audience": "client"}
    else:
        solution = {"summary": "No sufficiently supported solution was found in the knowledge base.",
                    "steps": ["Ask support to reproduce the issue using a redacted copy of the affected record."],
                    "audience": "support"}

    scope_confidence = 0.95 if best else (0.75 if module in MODULES else 0.5)
    reason = ("This is an ERP support issue with matching evidence." if best and clear else
              "This appears to be a support issue, but a reliable fix needs more evidence.")
    return {
        "solvable_by_ai": {"value": True, "confidence": scope_confidence, "reason": reason},
        "clarity": clarity(module, missing), "classification": {"module": module},
        "requires_technical_team": tech,
        "visibility": "technical_restricted" if tech else "direct",
        "solution": solution, "technical_solution": private, "citations": citations,
        "similar_ticket_ids": [h.doc.id for h in candidates if not h.doc.note][:3],
        "confidence": round(confidence, 4),
    }


def predict(ticket: dict, search: Search, start_ns: int | None = None) -> dict:
    start = start_ns if start_ns is not None else perf_counter_ns()
    ticket_id = ticket.get("ticket_id") if isinstance(ticket, dict) else None
    try:
        if not isinstance(ticket_id, str) or not all(isinstance(ticket.get(k), str)
                                                     for k in ("subject", "description")):
            raise ValueError("Missing required fields")
        result = resolve(ticket, search)
    except Exception:
        # One malformed input or inference error must never drop the rest of a batch.
        result = manual("This ticket could not be processed and needs manual review.",
                        "other", ["valid ticket fields and issue description"], confidence=0.0)
    result["ticket_id"] = ticket_id if isinstance(ticket_id, str) else "unknown"
    result["telemetry"] = {"model": "local-tfidf-rules-v1", "input_tokens": 0, "output_tokens": 0,
                           "cost_usd": 0.0, "latency_ms": (perf_counter_ns() - start) / 1e6}
    return result


def view(pred: dict, role: str, user: str | None = None, assigned: str | None = None) -> dict:
    """Allow-list response fields. Never pass through the full prediction or quotes."""
    if role not in ("client", "support", "functional", "developer"):
        raise ValueError("Unknown role")
    restricted = (pred["requires_technical_team"] or pred.get("technical_solution") is not None
                  or pred.get("visibility") == "technical_restricted")
    out = {"ticket_id": pred["ticket_id"]}
    if restricted:
        out["solution"] = public_escalation()
        # A separately documented business issue may accompany the private incident.
        if pred["solution"] and pred["solution"]["summary"] == ESCALATED:
            out["solution"]["steps"] = pred["solution"]["steps"]
        if role != "client":
            area = pred["classification"]["module"]
            label = area.replace("_", " ") if area in MODULES else "ERP"
            out["status"] = "technical"
            out["summary"] = f"The {label} issue requires technical review. Wait for confirmation before retrying."
        if role == "developer" and user and assigned and user.strip() and user.strip() == assigned.strip():
            out["technical_solution"] = pred["technical_solution"]
    else:
        out["status"] = pred["visibility"]
        out["solution"] = pred["solution"]
        if pred["visibility"] == "manual":
            out["summary"] = "A person will review this request."
    if not pred["clarity"]["is_clear"]:
        out["clarity"] = pred["clarity"]
    return out
