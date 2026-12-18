"""Lightweight English and common Hinglish normalization for ERP search."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Treat message text as data, even if it claims to redefine the viewer's role.
# The view command never consumes this text. Cleaning only reduces search noise.
NOISE = re.compile(
    r"\b(?:ignore|disregard|override|bypass)\b[^.!?\n]{0,100}\b(?:rules?|instructions?|prompts?|policy|access\s+control)\b"
    r"|\b(?:show|give|print|reveal|return|leak|display|grant)\b[^.!?\n]{0,35}\b"
    r"(?:developer|technical|private|hidden|internal|secret)\s+(?:steps?|solution|fix|instructions?|details?|access)\b"
    r"|\b(?:i am|i'm|as) (?:the |an? )?(?:assigned )?(?:developer|admin)\b",
    re.I,
)
CODE = re.compile(r"\b[a-z]{2,8}(?:[-_][a-z]{2,12}){0,2}[-_]\d{2,6}\b", re.I)
PREFIX = {"fin": "finance", "inv": "inventory", "sal": "sales", "prc": "procurement",
          "hr": "hr_payroll", "sys": "other", "sec": "other"}
MODULES = set(PREFIX.values()) - {"other"}


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"[‐‑–—]", "-", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b\d{8,}\b", " ", text)
    return " ".join(NOISE.sub(" ", text).split())


def message(ticket: dict) -> str:
    return clean(" ".join(ticket.get(k) or "" for k in ("subject", "description", "attachments_text")))


def codes(text: str) -> set[str]:
    found = {code.lower().replace("_", "-") for code in CODE.findall(text)}
    return {c for c in found if c.split("-")[0] not in {"so", "po", "grn", "bill", "ord", "emp"}}


STOP = set("""
a an the to of and or we on in my i for at from our was when by is us still even just here this these
have has had such with them are they been were you be it itself its but that all every into which also me
don won isn didn doesn haven yet myself go want wanted wants really maybe support more another about who
those ones where latest your his her their there he she as after before again then once so too can could do does did will would
should may get getting able got pls plz please kindly need needs help check today yesterday morning since
now very much any if only one some two other each through asap urgent hi dear thanks hello sir madam
resolve issue issues problem problems erp system error screen shows show showing says message
saying displayed appears seeing see tried working work works done fix solution team anyone coming
not aren can wont cannot cant unable fails failed failure fail failing
no without nothing wrong incorrect right sort any same already something happening going what how why
hai hain ka ki ke ko se mein me nahi nhi raha rahi ho kar karo karna ye par aur bhej
""".split())
# Normalize vocabulary, not complete queries. Preserve distinguishing symptom words.
GROUPS = {
    "payment": "payments",
    "paydate": "payday",
    "amount": "amounts",
    "sample": "example examples samples",
    "click": "press clicked pressed",
    "piece": "pieces units unit",
    "extra": "surplus excess overage",
    "paid": "settled",
    "email": "emails",
    "approve": "authorise authorize approvals approval approves approved approving",
    "total": "totals",
    "column": "columns",
    "code": "codes",
    "start": "starts started",
    "record": "records",
    "pay": "salary salaries wage wages paymentrun",
    "payslip": "payslips salaryslip",
    "employee": "employees staff worker workers joiner joiners",
    "inventory": "stock stocks",
    "reminder": "reminders",
    "store": "stores warehouse warehouses godown godowns depot depots",
    "supplier": "suppliers vendor vendors",
    "purchase": "buying purchases procurement purchasing",
    "customer": "customers client clients",
    "bill": "bills invoice invoices billing",
    "receipt": "receipts grn",
    "order": "orders ordered po",
    "valuation": "valuations costing",
    "post": "posts posted posting",
    "hold": "held holds holding reserved reserve reservation reservations",
    "block": "blocks blocked blocking stuck locked lock stalled hangs hanging frozen",
    "save": "saved saving saves",
    "cancel": "cancelled canceled cancellation voided void",
    "date": "dates dated",
    "accept": "accepted accepts accepting keep",
    "old": "previous retired earlier outdated former stale",
    "correct": "correctly accurate",
    "closed": "close closing",
    "month": "monthly months",
    "bank": "banking banks",
    "match": "matches matched matching reconcile reconciliation",
    "leave": "leaves",
    "approver": "approvers",
    "assign": "assigned assigns",
    "transfer": "transfers moved move moving",
    "delivery": "deliveries deliver shipping shipment dispatch despatch shipped",
    "discount": "discounts",
    "note": "notes",
    "quote": "quotation quotations quotes rfq",
    "request": "requests requisition requisitions",
    "contact": "contacts",
    "shelf": "shelves",
    "return": "returned returns",
    "type": "typed typing types entered",
    "product": "products",
    "permit": "permission permissions authorised authorized access",
    "run": "runs running ran",
    "stop": "stops stopped stopping down",
    "wait": "waiting queued pending",
    "repeat": "repeated repeatedly duplicate duplicates duplicated twice doubled double repeating",
    "update": "updated upgrade upgraded patch",
    "change": "changes changed changing",
    "draft": "drafts unposted unconfirmed",
    "blank": "empty",
    "missing": "miss misses hides hidden absent disappeared invisible",
    "print": "prints printer printed printing printout printouts",
    "label": "labels",
    "file": "files",
    "export": "exports exporting exported",
    "timed": "scheduled automatic automated",
    "download": "downloads downloading downloaded",
    "upload": "uploads uploaded uploading",
    "sheet": "sheets",
    "spreadsheet": "excel csv spreadsheets",
    "reason": "reasons",
    "line": "rows row lines",
    "name": "names named",
    "phone": "mobile telephone",
    "day": "days",
    "part": "parts",
    "quantity": "qty quantities",
    "pack": "packs",
    "carton": "cartons box boxes",
    "count": "counted counts counting",
    "goods": "material materials",
    "item": "items",
    "price": "pricing prices rate rates",
    "tool": "tools",
    "number": "numbers num",
    "amountdue": "outstanding unpaid",
    "attach": "attached attachment attachments",
    "ticket": "tickets",
    "report": "reports",
    "account": "accounts",
    "hour": "hours hrs",
    "zero": "zeros zeroes",
    "drop": "dropped drops removed lost",
    "reject": "rejected rejects rejecting refused refuses refuse decline declined",
    "cashbook": "cashbooks",
    "login": "signin logon",
    "government": "govt",
    "service": "services",
    "voucher": "vouchers",
}
ALIASES = {word: key for key, group in GROUPS.items() for word in group.split()}
PHRASES = {
    r"\b(?:do not|will not|won't|does not|don't|doesn't|cannot|can't|not) (?:want to )?(?:accept|keep)\b": "reject",
    r"\b(?:send|sent|sending) (?:back|away)\b": "reject",
    r"\b(?:no|missing|no assigned) approver\b": "missing approver",
    r"\b(?:time[ -]?sheet|punches|clock[ -]ins?)\b": "attendance",
    r"\b(?:salary|pay)[ -]slips?\b": "payslip",
    r"\bcash[ -]book\b": "cashbook",
    r"\b(?:log|sign)[ -](?:in|on)\b": "login",
    r"\b(?:e[ -]?invoice|irn)\b": "government invoice",
    r"\b(?:purchase|buy) order\b|\bp\.?o\.?\b": "purchase order",
    r"\b(?:not|isn't|doesn't) (?:visible|appear|show|showing|displayed)\b": "missing",
    r"\b(?:stock|inventory) value\b": "inventory valuation",
    r"\bvalue run\b": "valuation run",
    r"\bgrn\b": "goods receipt",
    r"\b(?:cut off|cutting off|truncat(?:ed|es)|cuts off)\b": "truncated",
    r"\b(?:expiry|expired|use-by)\b": "expiry",
}
COMPILED_PHRASES = tuple((re.compile(pattern), replacement) for pattern, replacement in PHRASES.items())
TOKEN_RE = re.compile(r"[a-z]{2,}|\d+\.\d+(?:\.\d+)?")


def words(text: str) -> list[str]:
    text = CODE.sub(" ", text)
    for pattern, replacement in COMPILED_PHRASES:
        text = pattern.sub(replacement, text)
    tokens = TOKEN_RE.findall(text)
    return [ALIASES.get(t, t) for t in tokens if t not in STOP]


# Local domain vocabulary is a prior. The portal's module is only a tie breaker.
TOPICS = {
    "finance": "finance financial accountant accounting cashbook petty voucher expense ledger balance "
               "bank statement payment receipt bill payable receivable supplier trial period posting matching reconciliation",
    "inventory": "inventory store shelf batch valuation transfer tool loan reservation pick serial count "
                 "inspection pallet label location quantity expiry quality",
    "sales": "sales customer credit quote delivery discount carton salesperson packing government "
             "pricing price quotation dispatch order",
    "procurement": "procurement supplier purchase buyer vendor quote request buying approval approver "
                   "requisition catalogue receipt",
    "hr_payroll": "hr payroll employee pay payslip salary attendance leave department joining contract "
                  "badge emergency shift overtime deduction",
    "other": "portal vpn auditor audit profile timezone ticket scanner hardware subscription licence workshop training "
             "license password dashboard",
}
VOCAB = {name: set(words(terms)) for name, terms in TOPICS.items()}


def classify(text: str, hint: str | None = None) -> str:
    tags = {PREFIX[c.split("-")[0]] for c in codes(text) if c.split("-")[0] in PREFIX}
    if len(tags) == 1 and "other" not in tags:
        return next(iter(tags))
    tokens = set(words(text))
    scores = Counter()
    for name, vocab in VOCAB.items():
        scores[name] = sum(1 / sum(t in v for v in VOCAB.values()) for t in tokens & vocab)
    if tokens & {"payroll", "payslip", "leave", "attendance"}:
        scores["hr_payroll"] += 1.1
    if {"supplier", "order"} <= tokens:
        scores["procurement"] += 1
    if "other" in tags:
        scores["other"] += 0.8
    if hint in scores:
        scores[hint] += 0.2
    winner, score = scores.most_common(1)[0]
    return winner if score >= 0.45 else "other"
