"""Policy for scope, missing information and evidence sufficiency."""
from __future__ import annotations

import re

from .language import codes, words
from .search import Hit, Search

MANUAL = re.compile(
    r"\b(?:training|train (?:our|the|my|us|new)|workshop|demo session|onboarding session|teach|refresher course|"
    r"licen[cs](?:ing|es?)|subscription|renewal|commercial quote|buy more users|extra (?:seats|users)|"
    r"vpn|wi-?fi|hardware|outside (?:the )?erp|notepad|text editor|"
    r"data migration|migration project|new (?:feature|integration|dashboard|report|module|screen|portal|field|button|workflow)|"
    r"custom (?:report|dashboard|module|integration)|enhancement|customi[sz]ation)\b"
    r"|\b(?:build|develop|design|create|add|make)\b.{0,38}\b(?:dashboard|feature|integration|portal)\b"
    r"|\b(?:price|cost|quote|quotation|charges?)\b.{0,45}\b(?:per user|seats?|users?|plans?)\b"
    r"|\b(?:arrange|provide|organise|organize|conduct)\b.{0,32}\b(?:course|class|demo)\b"
    r"|\b(?:new|custom)\b.{0,24}\breport\b.{0,18}\b(?:built|developed|designed)\b"
    r"|\b(?:bring|move|migrate|transfer|import)\b.{0,50}\b(?:legacy|old system|years of|migration)\b"
    r"|\b(?:integrate|connect|link)\b.{0,40}\b(?:website|webshop|online shop|e-commerce|storefront)\b"
    r"|\b(?:printer|scanner|keyboard|laptop)\b.{0,70}\b(?:broken|power|switch on|every app|outside|other apps)\b"
)
TECH = re.compile(
    r"\b(?:deadlock|stack trace|traceback|segmentation fault|nullpointerexception|"
    r"database (?:lock|timeout|corruption|error)|server (?:is )?(?:crash\w*|down|error)|"
    r"(?:worker|service|daemon) (?:is |has )?(?:stopped|crash\w*|down)|"
    r"internal server error|http 5\d\d)\b"
)
GENERIC = set("""thing things stuff open page bad broken happen time day unable fine look looks
                 missing blank block wait stop reject error log yesterday went app application details
                 data end start company issue screen message entry option user users urgent slow
                 happening errors lots immediate immediately screenshot suddenly""".split())
SIGNAL = re.compile(
    r"\b(?:missing|wrong|blank|empty|fails?|failed|error|unable|not|can't|cannot|cant|doesn't|"
    r"no|refused|reject\w*|blocked|stuck|disabled|inactive|lost|incorrect|denied|nahi|nhi|"
    r"old|expired|duplicate|delayed|twice|without|how|why|when|need|want|which|zero)\b"
)
# Distinguish an absent piece of evidence from a symptom such as "no payment date".
GAP = re.compile(
    r"\b(?:(?:do not|don't|dont|didn't|doesn't|cannot|can't|couldn't|not) "
    r"(?:have|know|remember|recall|confirm whether|provide|sure|certain|available)|"
    r"unsure|unknown|undecided|still deciding|uncertain|yet to (?:decide|confirm)|"
    r"(?:no|without) (?:a |the )?(?:details?|samples?|screenshot|examples?|logs?|reference|evidence)|"
    r"(?:status|sample|details?|logs?) (?:is |are )?(?:unavailable|missing))\b"
)
DETAILS = {
    "finance": "document reference, posting period and applicable profile",
    "inventory": "item, store, document reference and current stock or job status",
    "procurement": "order or supplier reference, affected item, quantities and approval status",
    "hr_payroll": "anonymised employee reference, pay period, source record and approval status",
    "sales": "order reference, item, customer reference, expected price and applicable date",
    "other": "affected page, record reference and current status",
}


BROKEN = re.compile(
    r"\b(?:fail(?:ed|s|ing)?|stuck|broken|stopped|error|crash\w*|not working|no longer works?)\b"
)
PROJECT_REQUEST = re.compile(r"\b(?:build|develop|design|arrange|teach|quotation|pricing|train us|implement)\b")


def out_of_scope(text: str, engine: Search) -> bool:
    if not MANUAL.search(text):
        return False
    # "New dashboard" can be the subject of an incident, not a request to build one.
    incident = bool(codes(text) & engine.by_code.keys() or BROKEN.search(text))
    if incident and not PROJECT_REQUEST.search(text):
        if not re.search(r"\b(?:vpn|notepad|text editor|outside (?:the )?erp|wi-?fi|hardware)\b", text):
            return False
    return True


def clarity(module: str, missing: list[str]) -> dict:
    rewrite = None
    if missing:
        area = module.replace("_", " ") if module != "other" else "[application]"
        rewrite = (f"In {area}, I tried [action] on [record]. I expected [result] but saw "
                   "[actual result or error]. Additional details: " +
                   ", ".join(f"[{item}]" for item in missing) + ".")
    return {"is_clear": not missing, "missing_information": missing, "suggested_rewrite": rewrite}


def missing_evidence(text: str, module: str, hits: list[Hit]) -> list[str]:
    if GAP.search(text):
        missing = [DETAILS[module], "exact error or observed output"]
        if hits and hits[0].doc.steps and not hits[0].doc.restricted:
            step = hits[0].doc.steps[0]
            if step.lower().startswith("ask for "):
                missing.insert(0, step[8:])
        if not any("sample" in elem for elem in missing):
            missing.append("redacted example or supporting record")
        return missing
    tokens = set(words(text)) - GENERIC
    if TECH.search(text) and len(tokens) >= 2:
        return []
    if codes(text) and len(tokens) >= 2:
        return []
    if tokens <= {"print", "update", "save", "download", "upload", "open"}:
        return [DETAILS[module], "screen or document name", "exact error message"]
    if len(tokens) >= 4 or (len(tokens) >= 3 and SIGNAL.search(text)):
        return []
    if len(tokens) >= 2 and hits and len(hits[0].anchors) >= 2 and hits[0].score >= 0.48 and SIGNAL.search(text):
        return []
    return [DETAILS[module], "action taken", "expected result and exact error or actual result"]


def conflict(text: str, hits: list[Hit]) -> str | None:
    if len(codes(text)) > 1:
        return "which error occurred first, and the operation that caused it"
    if len(hits) < 2:
        return None
    a, b = hits[:2]
    if a.exact and b.exact and a.doc.restricted != b.doc.restricted:
        if not (a.overlap - b.overlap) or a.score - b.score < 0.025:
            return "recent changes and the result of each connection or service check"
    if not a.exact and a.score - b.score < 0.035 and a.score >= 0.30:
        if a.doc.id == b.doc.id or a.doc.restricted != b.doc.restricted:
            return "the exact record, its current state and which output is wrong"
    return None


def reliable(hit: Hit, known: bool) -> bool:
    if hit.exact:
        return True
    if not known:
        return False
    if hit.doc.restricted:
        return len(hit.anchors) >= 3 and hit.score >= 0.40
    if hit.doc.note:
        if hit.doc.background:
            return hit.coverage >= 0.52 and len(hit.anchors) >= 3
        return (len(hit.anchors) >= 2 and hit.score >= 0.33 or
                hit.score >= 0.35 and len(hit.overlap) >= 3 and
                len(hit.anchors) >= 1 and hit.coverage >= 0.15)
    return (len(hit.anchors) >= 3 and hit.score >= 0.32 or
            len(hit.anchors) >= 2 and hit.score >= 0.43)


def supporting_issue(text: str, primary: Hit, hits: list[Hit]) -> Hit | None:
    """Keep one complementary, nontechnical passage only for distinct symptoms."""
    if not re.search(r"\b(?:also|and|another|plus|second|then|either|both|separately|as well)\b", text):
        return None
    for h in hits:
        if (h.doc.note != primary.doc.note and not h.doc.restricted and not h.doc.handoff and
                h.doc.module == primary.doc.module and h.score >= 0.34
                and len(h.anchors) >= 2 and len(h.anchors - primary.anchors) >= (2 if primary.doc.restricted else 1)
                and (primary.exact or len(primary.overlap - h.overlap) >= 2)):
            return h
    return None
