"""Index only history and module notes. Rank symptom matches, never gold labels."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from difflib import get_close_matches
from pathlib import Path

from .files import output_file
from .graph import KnowledgeGraph
from .language import MODULES, classify, clean, codes, message, words
from .store import save_sqlite

DEFAULT_HISTORY = Path("data/tickets/past_tickets.json")
DEFAULT_INDEX = Path("index/sources.json")


@dataclass(frozen=True)
class Source:
    id: str
    module: str
    symptom: str
    context: str
    role: str
    summary: str
    steps: list[str]
    cause: str = ""
    keys: tuple[str, ...] = ()

    @property
    def restricted(self) -> bool:
        # Fail closed even if a historical developer solution was mislabelled.
        content = " ".join([self.summary, self.cause, *self.steps])
        return self.role == "developer" or bool(re.search(
            r"developer only|hotfix|\bHF-\d|\b[A-Z]+_[A-Z_]+\b|\b(?:database|server) repair\b"
            r"|\b(?:apply|install) (?:a |the )?patch\b|\b\w+-(?:worker|renderer)\b",
            content, re.I))

    @property
    def background(self) -> bool:
        return self.note and not self.context

    @property
    def handoff(self) -> bool:
        return bool(re.search(r"project team|account manager|client's IT team|outside ERP support",
                              self.summary, re.I))

    @property
    def note(self) -> bool:
        return self.role == "note"


def sources(history: Path, notes: Path):
    rows = json.loads(history.read_text(encoding="utf-8-sig"))
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or "gold" in row or "input" in row:
            raise ValueError("Index only resolved historical tickets, never evaluation data.")
        ticket_id = row["ticket_id"]
        if ticket_id in seen:
            raise ValueError(f"Duplicate source ID {ticket_id}")
        seen.add(ticket_id)
        text = message(row)
        context = clean(row["root_cause"] + " " + row["solution"])
        keys = sorted(codes(text) | codes(" ".join(row.get("error_codes", []))))
        module = classify(" ".join([text, context, *keys]), row.get("module"))
        yield Source(ticket_id, module, text, context, row["resolved_by_role"],
                     row["solution"], row["resolution_steps"], row["root_cause"], tuple(keys))
    for path in sorted(notes.glob("*.txt")):
        if path.stem not in MODULES:
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            # Each problem/answer pair is a separate passage with the parent note ID.
            if line.startswith("- ") and ":" in line:
                symptom, action = line[2:].split(":", 1)
                step = action.strip()
                step = step[:1].upper() + step[1:]
                yield Source("MOD-" + path.stem.upper(), path.stem, clean(symptom),
                             clean(action), "note", symptom + ".", [step])
            elif len(line) > 80 and not line.lower().startswith(("not sure", "ask functional")):
                yield Source("MOD-" + path.stem.upper(), path.stem, clean(line),
                             "", "note", "Relevant guidance from the module notes.", [line])


def build_index(history: Path, target: Path = DEFAULT_INDEX) -> list[Source]:
    docs = list(sources(history, history.parent.parent / "modules"))
    if not docs:
        raise ValueError("No knowledge sources found.")
    if target.resolve() == history.resolve():
        raise ValueError("Index and history must be separate files.")
    with output_file(target) as stream:
        json.dump([asdict(d) for d in docs], stream, ensure_ascii=False, sort_keys=True)
    engine = Search(docs)
    save_sqlite(docs, engine.graph, target.with_suffix(".db"))
    return docs


@dataclass(frozen=True)
class Hit:
    doc: Source
    score: float
    overlap: frozenset[str]
    exact: bool
    coverage: float
    anchors: frozenset[str]


def features(tokens: list[str]) -> set[str]:
    return set(tokens) | {a + " " + b for a, b in zip(tokens, tokens[1:]) if a != b}


def grams(word: str) -> set[str]:
    return {word[i:i+3] for i in range(len(word)-2)}


def subword_similarity(query_tokens: list[str], doc_tokens: set[str]) -> float:
    """Lightweight character-trigram Jaccard reranker for unseen morphology/compounds."""
    q_grams = {g for t in query_tokens if len(t) >= 5 for g in grams(t)}
    if not q_grams or not doc_tokens:
        return 0.0
    d_grams = {g for t in doc_tokens if len(t) >= 5 for g in grams(t)}
    if not d_grams:
        return 0.0
    return len(q_grams & d_grams) / len(q_grams | d_grams)


class Search:
    """Inverted lists with IDF-weighted overlap, phrase and error-code signals."""

    def __init__(self, docs: list[Source]):
        self.docs = docs
        self.postings = defaultdict(list)
        self.by_code = defaultdict(set)
        self.spellings = defaultdict(set)
        self.sizes = []
        self.anchors = []
        for i, doc in enumerate(docs):
            primary = features(words(doc.symptom))
            self.anchors.append(set(words(doc.symptom + " " + clean(doc.cause))))
            context = features(words(doc.context)) - primary
            for term in sorted(primary | context):
                self.postings[term].append((i, 1.0 if term in primary else 0.52))
            self.sizes.append(len(primary) + 0.27 * len(context))
            for key in doc.keys:
                self.by_code[key].add(i)
        n = len(docs)
        self.idf = {t: 1 + math.log((n + 1) / (1 + len(hits))) for t, hits in self.postings.items()}
        for term in self.postings:
            if " " not in term and len(term) > 4:
                for gram in grams(term):
                    self.spellings[gram].add(term)
        self.graph = KnowledgeGraph(docs, self.idf)
        self.anchor_grams = [frozenset(g for t in a if len(t) >= 5 for g in grams(t)) for a in self.anchors]

    @classmethod
    def load(cls, path: Path = DEFAULT_INDEX):
        if not path.exists():
            return cls(build_index(DEFAULT_HISTORY, path))
        return cls([Source(**row) for row in json.loads(path.read_text(encoding="utf-8"))])

    def correct(self, token: str) -> str:
        if token in self.postings or not 5 <= len(token) <= 32 or not token.isalpha():
            return token
        counts = Counter(t for gram in grams(token) for t in self.spellings.get(gram, ()))
        candidates = sorted(counts, key=lambda w: (-counts[w], w))[:10]
        matched = get_close_matches(token, candidates, n=1, cutoff=0.81)
        return matched[0] if matched else token

    def rank(self, text: str, module: str, limit: int = 6) -> list[Hit]:
        toks = [self.correct(t) for t in words(text)[:300]]
        query = features(toks)
        keys = codes(text)
        exact = {i for code in keys for i in self.by_code.get(code, ())}
        # The intended business action can contradict an otherwise exact code match.
        opposed = set()
        if re.search(r"\b(?:no|without) (?:stock )?(?:hold|reservation)s?\b", text):
            opposed.add("hold")
        if "reject" in query and "accept" not in query and query & {"buyer", "extra", "goods"}:
            opposed.add("accept")
        if "accept" in query and "reject" not in query and query & {"buyer", "extra", "goods"}:
            opposed.add("reject")
        shared = defaultdict(set)
        totals = Counter()
        weights = {term: self.idf.get(term, 3.0) * (0.55 if " " in term else 1)
                   for term in sorted(query)}
        for term, weight in weights.items():
            for i, strength in self.postings.get(term, ()):
                totals[i] += weight * strength
                if " " not in term:
                    shared[i].add(term)
        denom = sum(weights.values()) or 1
        graph_boosts, _ = self.graph.propagate(toks, keys, module)
        hits = []
        for i in sorted(set(totals) | exact):
            doc = self.docs[i]
            if self.anchors[i] & opposed:
                continue
            if keys and doc.keys and i not in exact:
                continue  # a different explicit error code contradicts the match
            coverage = totals[i] / denom
            # Saturate the benefit of long descriptions. Reward short, specific matches.
            specificity = totals[i] / (totals[i] + 2.0 + self.sizes[i] ** 0.65)
            score = 0.57 * coverage + 0.43 * specificity + min(0.015, graph_boosts.get(i, 0.0))
            if module != "other" and module == doc.module:
                score += 0.045
            if doc.background:
                score *= 0.70  # general background is weaker than actionable guidance
            if i in exact:
                score = 0.65 + 0.35 * score
            hits.append(Hit(doc, min(score, 1), frozenset(shared[i]), i in exact, coverage,
                            frozenset(shared[i] & self.anchors[i])))
        top = sorted(hits, key=lambda h: (-h.score, h.doc.id))[:limit]
        # Reciprocal Rank Fusion (RRF) across lexical, 2-hop graph, and subword rankers.
        if len(top) > 1 and not keys:
            lex_order = {id(h.doc): rank for rank, h in enumerate(top, 1)}
            graph_sorted = sorted(top, key=lambda h: (-graph_boosts.get(self.graph.doc_to_idx.get(id(h.doc), -1), 0.0), h.doc.id))
            graph_order = {id(h.doc): rank for rank, h in enumerate(graph_sorted, 1)}
            q_grams = {g for t in toks if len(t) >= 5 for g in grams(t)}
            sub_scores = {}
            for h in top:
                did = id(h.doc)
                idx = self.graph.doc_to_idx.get(did, -1)
                d_grams = self.anchor_grams[idx] if idx >= 0 else frozenset()
                sub_scores[did] = (len(q_grams & d_grams) / len(q_grams | d_grams)) if (q_grams and d_grams) else 0.0
            sub_sorted = sorted(top, key=lambda h: (-sub_scores[id(h.doc)], h.doc.id))
            sub_order = {id(h.doc): rank for rank, h in enumerate(sub_sorted, 1)}
            max_rrf = 3.0 / 61.0
            reranked = []
            for h in top:
                did = id(h.doc)
                idx = self.graph.doc_to_idx.get(did, -1)
                if graph_boosts.get(idx, 0.0) <= 0.0 and sub_scores[did] <= 0.0:
                    reranked.append(h)
                    continue
                rrf = (1.0 / (60 + lex_order[did]) + 1.0 / (60 + graph_order[did]) + 1.0 / (60 + sub_order[did])) / max_rrf
                boosted = min(1.0, h.score + min(0.010, rrf * 0.010))
                reranked.append(Hit(h.doc, boosted, h.overlap, h.exact, h.coverage, h.anchors))
            return sorted(reranked, key=lambda h: (-h.score, h.doc.id))
        return top
