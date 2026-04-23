from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class LocalSchemaRAGRetriever:
    """Lightweight local retriever for schema matching hints.

    This retriever intentionally avoids external vector DB dependencies.
    It uses token overlap plus fuzzy text matching over a local JSONL
    knowledge base and returns short guidance snippets.
    """

    def __init__(self, knowledge_path: str = "rag_knowledge_base.jsonl") -> None:
        self.knowledge_path = Path(knowledge_path)
        self._retrieve_cache: Dict[str, List[Dict]] = {}
        self.entries = self._load_entries()

    @staticmethod
    def _normalize_text(value: object) -> str:
        text = str(value or "").strip().lower()
        text = re.sub(r"[_\-/]+", " ", text)
        text = re.sub(r"[^a-z0-9\u4e00-\u9fff ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _tokenize(cls, value: object) -> List[str]:
        normalized = cls._normalize_text(value)
        if not normalized:
            return []
        return re.findall(r"[a-z0-9\u4e00-\u9fff]+", normalized)

    @staticmethod
    def _dedupe_preserve_order(items: List[str]) -> List[str]:
        seen = set()
        ordered = []
        for item in items:
            cleaned = str(item).strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            ordered.append(cleaned)
        return ordered

    def _prepare_entry(self, raw_entry: Dict) -> Dict:
        entry = dict(raw_entry)
        entry.setdefault("id", f"entry_{len(self._retrieve_cache)}")
        entry.setdefault("domain", "general")
        entry.setdefault("title", entry["id"])
        entry.setdefault("text", "")
        entry["keywords"] = self._dedupe_preserve_order([str(item) for item in entry.get("keywords", [])])
        entry["dataset_tags"] = self._dedupe_preserve_order([str(item) for item in entry.get("dataset_tags", [])])
        entry["semantic_hints"] = self._dedupe_preserve_order([str(item) for item in entry.get("semantic_hints", [])])

        search_parts = [
            entry.get("domain", ""),
            entry.get("title", ""),
            entry.get("text", ""),
            " ".join(entry["keywords"]),
            " ".join(entry["dataset_tags"]),
            " ".join(entry["semantic_hints"]),
        ]
        entry["_search_text"] = self._normalize_text(" ".join(search_parts))
        entry["_search_tokens"] = set(self._tokenize(entry["_search_text"]))
        entry["_keyword_tokens"] = set(self._tokenize(" ".join(entry["keywords"])))
        entry["_dataset_tokens"] = set(self._tokenize(" ".join(entry["dataset_tags"])))
        return entry

    def _load_entries(self) -> List[Dict]:
        entries: List[Dict] = []
        if self.knowledge_path.exists():
            for line in self.knowledge_path.read_text(encoding="utf-8").splitlines():
                raw_line = line.strip()
                if not raw_line:
                    continue
                try:
                    parsed = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    entries.append(self._prepare_entry(parsed))
        return entries

    def _score_entry(self, query_text: str, query_tokens: set, entry: Dict) -> float:
        if not query_tokens:
            return 0.0

        entry_tokens = entry.get("_search_tokens", set())
        keyword_tokens = entry.get("_keyword_tokens", set())
        dataset_tokens = entry.get("_dataset_tokens", set())
        if not entry_tokens:
            return 0.0

        token_overlap = len(query_tokens & entry_tokens) / max(len(query_tokens | entry_tokens), 1)
        keyword_overlap = len(query_tokens & keyword_tokens) / max(len(keyword_tokens), 1) if keyword_tokens else 0.0
        dataset_overlap = len(query_tokens & dataset_tokens) / max(len(dataset_tokens), 1) if dataset_tokens else 0.0
        text_ratio = SequenceMatcher(None, query_text[:240], str(entry.get("_search_text", ""))[:240]).ratio()

        exact_bonus = 0.0
        for keyword in entry.get("keywords", []):
            normalized_keyword = self._normalize_text(keyword)
            if normalized_keyword and normalized_keyword in query_text:
                exact_bonus = max(exact_bonus, 0.18)

        score = (
            0.40 * keyword_overlap
            + 0.30 * token_overlap
            + 0.12 * text_ratio
            + 0.10 * dataset_overlap
            + exact_bonus
        )
        return float(score)

    def retrieve(
        self,
        query: str,
        *,
        domain: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict]:
        normalized_query = self._normalize_text(query)
        cache_key = json.dumps(
            {
                "query": normalized_query,
                "domain": domain or "",
                "top_k": int(top_k),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if cache_key in self._retrieve_cache:
            return [dict(item) for item in self._retrieve_cache[cache_key]]

        query_tokens = set(self._tokenize(normalized_query))
        scored_entries: List[Dict] = []
        for entry in self.entries:
            if domain and entry.get("domain") not in {domain, "general"}:
                continue
            score = self._score_entry(normalized_query, query_tokens, entry)
            if score <= 0.10:
                continue
            scored = {
                key: value
                for key, value in entry.items()
                if not key.startswith("_")
            }
            scored["score"] = float(score)
            scored_entries.append(scored)

        scored_entries.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        result = scored_entries[: max(1, int(top_k))]
        self._retrieve_cache[cache_key] = [dict(item) for item in result]
        return result

    @staticmethod
    def format_entries(entries: List[Dict], max_entries: int = 3) -> str:
        lines: List[str] = []
        for idx, entry in enumerate(entries[: max(1, int(max_entries))], start=1):
            title = str(entry.get("title", "")).strip()
            text = str(entry.get("text", "")).strip()
            hints = [str(item).strip() for item in entry.get("semantic_hints", []) if str(item).strip()]
            line = f"{idx}. {title}: {text}" if title else f"{idx}. {text}"
            if hints:
                line += f" Hints: {', '.join(hints[:4])}."
            lines.append(line)
        return "\n".join(lines)

    @classmethod
    def _infer_candidate_rule_features(cls, source_payload: Dict, candidate_payload: Dict, entries: List[Dict]) -> Dict[str, float]:
        source_text = cls._normalize_text(
            " ".join(
                str(source_payload.get(key, ""))
                for key in ["table", "column", "type", "description"]
            )
        )
        candidate_text = cls._normalize_text(
            " ".join(
                str(candidate_payload.get(key, ""))
                for key in ["table", "column", "type", "description"]
            )
        )

        positive_score = 0.0
        negative_score = 0.0
        exact_rule_hits = 0
        matched_rule_ids: List[str] = []
        matched_titles: List[str] = []

        for entry in entries:
            score = float(entry.get("score", 0.0))
            rule_id = str(entry.get("id", "")).strip()
            title = str(entry.get("title", "")).strip()
            hints = [cls._normalize_text(item) for item in entry.get("semantic_hints", [])]
            text = cls._normalize_text(entry.get("text", ""))
            keyword_tokens = {cls._normalize_text(item) for item in entry.get("keywords", [])}
            keyword_tokens.discard("")

            supports = False
            opposes = False
            combined_text = f"{source_text} {candidate_text}".strip()
            if any(token and token in combined_text for token in keyword_tokens):
                exact_rule_hits += 1

            if "generic_target" in hints and "source value" in text:
                if "source value" in candidate_text:
                    supports = True
                elif any(token in source_text for token in ["numeric", "integer", "float", "datetime", "date"]):
                    opposes = True

            if "concept_mapping" in hints:
                if "concept id" in candidate_text or "source concept id" in candidate_text:
                    if any(token in source_text for token in ["code", "icd", "ndc", "concept", "vocabulary"]):
                        supports = True
                    elif any(token in source_text for token in ["name", "text", "label", "valueuom", "gender", "sex"]):
                        opposes = True
                if "source value" in candidate_text and any(token in source_text for token in ["raw", "text", "name", "label", "verbatim"]):
                    supports = True

            if "numeric_value" in hints:
                if any(token in source_text for token in ["valuenum", "numeric", "number", "float", "int"]):
                    if any(token in candidate_text for token in ["value as number", "number", "numeric"]):
                        supports = True
                    if "source value" in candidate_text:
                        opposes = True

            if "person_identifier" in hints:
                if any(token in source_text for token in ["subject id", "patient id", "person id"]):
                    if "person id" in candidate_text:
                        supports = True
                    elif any(token in candidate_text for token in ["visit occurrence id", "visit detail id"]):
                        opposes = True

            if "not_standard_concept_id" in hints and "concept id" in candidate_text:
                opposes = True
            if "visit_identifier" in hints:
                if any(token in source_text for token in ["hadm id", "icustay id"]):
                    if any(token in candidate_text for token in ["visit occurrence id", "visit detail id"]):
                        supports = True
                    elif any(token in candidate_text for token in ["person id", "care site"]):
                        opposes = True
            if "time_field" in hints and any(token in source_text for token in ["charttime", "chartdate"]):
                if "measurement" in candidate_text and any(token in candidate_text for token in ["date", "time", "datetime"]):
                    supports = True
            if "source_value_preferred" in hints and any(token in source_text for token in ["gender", "sex", "m", "f"]):
                if "gender source value" in candidate_text:
                    supports = True
                elif "gender concept id" in candidate_text:
                    opposes = True

            if supports:
                positive_score += score
                if rule_id and rule_id not in matched_rule_ids:
                    matched_rule_ids.append(rule_id)
                if title and title not in matched_titles:
                    matched_titles.append(title)
            if opposes:
                negative_score += score
                if rule_id and rule_id not in matched_rule_ids:
                    matched_rule_ids.append(rule_id)
                if title and title not in matched_titles:
                    matched_titles.append(title)

        return {
            "rag_positive_score": float(min(1.0, positive_score)),
            "rag_negative_score": float(min(1.0, negative_score)),
            "rag_net_score": float(max(-1.0, min(1.0, positive_score - negative_score))),
            "rag_exact_rule_hits": float(exact_rule_hits),
            "matched_rule_ids": matched_rule_ids,
            "matched_rule_titles": matched_titles,
        }

    def retrieve_smd_rule_features(
        self,
        dataset_name: str,
        source_payload: Dict,
        candidate_payloads: List[Dict],
        top_k: int = 4,
    ) -> Tuple[List[Dict], Dict[str, Dict[str, float]]]:
        query_parts = [
            dataset_name,
            source_payload.get("table", ""),
            source_payload.get("column", ""),
            source_payload.get("type", ""),
            source_payload.get("description", ""),
        ]
        for candidate in candidate_payloads[:8]:
            query_parts.extend([
                candidate.get("table", ""),
                candidate.get("column", ""),
                candidate.get("type", ""),
                candidate.get("description", ""),
            ])
        entries = self.retrieve(
            " ".join(str(part) for part in query_parts if str(part).strip()),
            domain="smd",
            top_k=top_k,
        )

        features_by_target: Dict[str, Dict[str, float]] = {}
        for candidate in candidate_payloads:
            target_id = str(candidate.get("target_id", "")).strip()
            if not target_id:
                continue
            features_by_target[target_id] = self._infer_candidate_rule_features(source_payload, candidate, entries)
        return entries, features_by_target

    def retrieve_smd_context(
        self,
        dataset_name: str,
        source_payload: Dict,
        candidate_payloads: List[Dict],
        top_k: int = 3,
    ) -> str:
        entries, _ = self.retrieve_smd_rule_features(
            dataset_name,
            source_payload,
            candidate_payloads,
            top_k=top_k,
        )
        return self.format_entries(entries, max_entries=top_k)
