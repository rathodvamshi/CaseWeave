"""Local entity-relation knowledge graph and pre-flight consistency checks."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from .language import MODULES, clean, words


@dataclass(frozen=True)
class PreflightReport:
    consensus_module: str
    visibility_conflict: bool
    bridged_terms: tuple[str, ...]
    verified: bool


class KnowledgeGraph:
    """Bipartite + concept co-occurrence graph across tickets, notes, modules, and error codes."""

    def __init__(self, docs: list, idf: dict[str, float]):
        self.docs = list(docs)
        self.doc_to_idx: dict[int, int] = {id(doc): i for i, doc in enumerate(docs)}
        self.idf = idf
        self.doc_concepts: list[frozenset[str]] = []
        self.concept_docs: dict[str, set[int]] = defaultdict(set)
        self.module_concepts: dict[str, Counter[str]] = defaultdict(Counter)
        self.code_modules: dict[str, set[str]] = defaultdict(set)
        self.cooccur: dict[str, dict[str, float]] = defaultdict(dict)

        raw_cooccur: dict[str, Counter[str]] = defaultdict(Counter)
        concept_df: Counter[str] = Counter()

        for i, doc in enumerate(self.docs):
            concepts = self._index_doc_nodes(i, doc, idf)
            for c in concepts:
                concept_df[c] += 1
            ordered = sorted(concepts)[:24]
            for idx_a, a in enumerate(ordered):
                for b in ordered[idx_a + 1:]:
                    raw_cooccur[a][b] += 1
                    raw_cooccur[b][a] += 1

        # Normalize co-occurrence edges by geometric mean of concept degrees (cosine-like).
        for a, neighbors in raw_cooccur.items():
            deg_a = concept_df[a]
            if deg_a == 0:
                continue
            scored = {}
            for b, count in neighbors.items():
                deg_b = concept_df[b]
                if deg_b > 0:
                    weight = count / math.sqrt(deg_a * deg_b)
                    if weight >= 0.18:
                        scored[b] = weight
            if scored:
                # Keep top 12 strongest relations per concept for fast bounded traversal.
                top = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
                self.cooccur[a] = dict(top)

    def propagate(self, query_tokens: list[str], query_codes: set[str], module: str) -> tuple[dict[int, float], dict[int, frozenset[str]]]:
        """2-hop relation propagation: query -> concept -> related concept -> doc."""
        direct = {t for t in query_tokens if t in self.concept_docs}
        if not direct and not query_codes:
            return {}, {}

        # Hop 1 -> Hop 2 concept activation
        hop2_weights: Counter[str] = Counter()
        for c in direct:
            c_idf = min(self.idf.get(c, 1.5), 4.0) / 4.0
            for neighbor, edge_w in self.cooccur.get(c, {}).items():
                if neighbor not in direct:
                    hop2_weights[neighbor] += edge_w * c_idf * 0.45

        boosts: dict[int, float] = {}
        bridged: dict[int, set[str]] = defaultdict(set)

        for neighbor, act in hop2_weights.items():
            if act < 0.08:
                continue
            for doc_idx in self.concept_docs.get(neighbor, ()):
                boosts[doc_idx] = boosts.get(doc_idx, 0.0) + act
                bridged[doc_idx].add(neighbor)

        # Normalize and bound boost so it assists recall without overriding exact signals.
        final_boosts: dict[int, float] = {}
        for doc_idx, raw in boosts.items():
            norm = raw / (1.0 + 0.18 * len(self.doc_concepts[doc_idx]))
            if module in MODULES and self.docs[doc_idx].module == module:
                norm += 0.01
            final_boosts[doc_idx] = min(0.06, norm * 0.12)

        return final_boosts, {k: frozenset(v) for k, v in bridged.items()}

    def preflight_check(
        self,
        module: str,
        query_tokens: list[str],
        query_codes: set[str],
        ranked: list,
    ) -> PreflightReport:
        """Verify module consensus, visibility boundaries, and bridged relations before deciding."""
        votes: Counter[str] = Counter()
        for code in query_codes:
            for m in self.code_modules.get(code, ()):
                votes[m] += 3.0
        for tok in set(query_tokens):
            weight = min(self.idf.get(tok, 1.0), 3.5)
            for m, counts in self.module_concepts.items():
                if counts[tok]:
                    votes[m] += weight * min(counts[tok], 3) * 0.25

        consensus = module
        if votes:
            top_m, top_v = votes.most_common(1)[0]
            if module == "other" and top_v >= 1.5:
                consensus = top_m
            elif top_m != module and top_v >= votes.get(module, 0.0) * 1.8 and top_v >= 3.0:
                consensus = top_m

        vis_conflict = False
        if len(ranked) >= 2:
            a, b = ranked[0], ranked[1]
            if a.doc.restricted != b.doc.restricted and (a.score - b.score) < 0.03 and a.score >= 0.30:
                vis_conflict = True

        bridged: tuple[str, ...] = ()
        if ranked:
            top_doc_idx = self.doc_to_idx.get(id(ranked[0].doc), -1)
            if top_doc_idx >= 0 and ranked[0].overlap:
                bridged = tuple(sorted(
                    n for t in set(query_tokens) & self.concept_docs.keys()
                    for n in self.cooccur.get(t, ())
                    if n in self.doc_concepts[top_doc_idx] and n not in query_tokens
                )[:5])

        verified = not vis_conflict and (consensus == module or module == "other")
        return PreflightReport(
            consensus_module=consensus,
            visibility_conflict=vis_conflict,
            bridged_terms=bridged,
            verified=verified,
        )

    def _index_doc_nodes(self, doc_idx: int, doc, idf: dict[str, float], default_idf: float = 0.0) -> frozenset[str]:
        """Extract and index concept, module, and error-code edges for one document."""
        terms = set(words(doc.symptom + " " + clean(doc.cause)))
        concepts = frozenset(t for t in terms if idf.get(t, default_idf) >= 1.35)
        self.doc_concepts.append(concepts)
        for c in concepts:
            self.concept_docs[c].add(doc_idx)
            if doc.module in MODULES:
                self.module_concepts[doc.module][c] += 1
        for code in doc.keys:
            if doc.module in MODULES:
                self.code_modules[code].add(doc.module)
        return concepts

    def add_resolved(self, doc) -> int:
        """Incrementally add a newly resolved ticket/note to the graph without full rebuild."""
        doc_idx = len(self.docs)
        self.docs.append(doc)
        self.doc_to_idx[id(doc)] = doc_idx
        concepts = self._index_doc_nodes(doc_idx, doc, self.idf, default_idf=2.0)
        ordered = sorted(concepts)[:24]
        for idx_a, a in enumerate(ordered):
            for b in ordered[idx_a + 1:]:
                if b not in self.cooccur[a]:
                    self.cooccur[a][b] = 0.25
                    self.cooccur[b][a] = 0.25
        return doc_idx
