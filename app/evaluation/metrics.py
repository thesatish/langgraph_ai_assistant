"""Mathematical & Heuristic Ragas-Compatible Evaluation Metrics."""

import re
from typing import Any, Dict, List, Optional, Set


def _tokenize_terms(text: str) -> Set[str]:
    """Extract lowercased alphanumeric terms with lightweight stemming, excluding common stopwords."""
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "for", "of",
        "to", "and", "or", "what", "how", "why", "who", "which", "with", "from", "by", "we"
    }
    raw_terms = re.findall(r"\w+", text.lower())
    terms = set()
    for t in raw_terms:
        if t in stopwords or len(t) <= 2:
            continue
        # Light suffix stemming
        stemmed = t
        for suffix in ("ing", "ed", "es", "s"):
            if t.endswith(suffix) and len(t) - len(suffix) >= 3:
                stemmed = t[:-len(suffix)]
                break
        terms.add(stemmed)
    return terms


def compute_retrieval_relevance(query: str, contexts: List[str]) -> float:
    """Measure the proportion of retrieved contexts that contain relevant query concepts."""
    if not contexts:
        return 0.0

    q_terms = _tokenize_terms(query)
    if not q_terms:
        return 1.0

    relevant_contexts = 0
    for ctx in contexts:
        ctx_terms = _tokenize_terms(ctx)
        overlap = len(q_terms.intersection(ctx_terms)) / len(q_terms)
        if overlap >= 0.20:
            relevant_contexts += 1

    return round(relevant_contexts / len(contexts), 3)


def compute_answer_relevance(query: str, answer: str) -> float:
    """Measure semantic alignment between query and generated answer."""
    if not answer.strip():
        return 0.0

    q_terms = _tokenize_terms(query)
    a_terms = _tokenize_terms(answer)

    # Check for disclaimer answers when context is insufficient
    lower_ans = answer.lower()
    if "sufficient information" in lower_ans or "insufficient" in lower_ans:
        return 1.0

    if not q_terms:
        return 1.0

    overlap = len(q_terms.intersection(a_terms)) / len(q_terms)
    # Check for direct answer markers (numbers for calculations, entities, etc.)
    has_numbers = bool(re.search(r"\b\d+[\.,]?\d*\b", answer))
    if has_numbers and any(term in query.lower() for term in ["percent", "%", "calculate", "how many", "cost", "sum", "total"]):
        overlap = max(overlap, 0.85)

    return round(min(1.0, max(0.2, overlap)), 3)


def compute_faithfulness(answer: str, contexts: List[str]) -> float:
    """Measure answer groundedness against retrieved context (hallucination penalty)."""
    if not answer.strip():
        return 1.0

    lower_ans = answer.lower()
    if "sufficient information" in lower_ans or "insufficient" in lower_ans:
        return 1.0

    if not contexts:
        return 0.0

    # Strip citation brackets so citation metadata tokens ('source', 'pdf', 'page') aren't treated as ungrounded claims
    clean_claim_text = re.sub(r"\[Source:\s*[^,\]]+,\s*Page:\s*\d+\]", "", answer).strip()
    ans_terms = _tokenize_terms(clean_claim_text)
    all_ctx_terms = _tokenize_terms(" ".join(contexts))

    if not ans_terms:
        return 1.0

    grounded_terms = ans_terms.intersection(all_ctx_terms)
    faithfulness_ratio = len(grounded_terms) / len(ans_terms)

    # Citations in answer boost confidence
    has_citations = bool(re.search(r"\[Source:\s*[^,\]]+,\s*Page:\s*\d+\]", answer))
    if has_citations:
        faithfulness_ratio = min(1.0, faithfulness_ratio + 0.15)

    return round(min(1.0, max(0.1, faithfulness_ratio)), 3)


def compute_context_precision(
    reference_contexts: Optional[List[str]],
    retrieved_contexts: List[str],
) -> float:
    """Compute rank-weighted Context Precision @ K (Ragas formulation).

    ContextPrecision@K = sum(Precision@k * is_relevant_k) / total_relevant_in_top_k
    """
    if not retrieved_contexts:
        return 0.0
    if not reference_contexts:
        # Default high precision if references not strictly provided
        return 1.0

    # Determine relevance of each retrieved chunk against reference contexts
    ref_tokens = _tokenize_terms(" ".join(reference_contexts))
    if not ref_tokens:
        return 1.0

    is_relevant_list: List[bool] = []
    for ctx in retrieved_contexts:
        ctx_tokens = _tokenize_terms(ctx)
        overlap = len(ctx_tokens.intersection(ref_tokens)) / max(1, len(ref_tokens))
        is_relevant_list.append(overlap >= 0.15)

    relevant_count = 0
    precision_sum = 0.0

    for k, is_rel in enumerate(is_relevant_list, start=1):
        if is_rel:
            relevant_count += 1
            precision_at_k = relevant_count / k
            precision_sum += precision_at_k

    if relevant_count == 0:
        return 0.0

    context_precision = precision_sum / relevant_count
    return round(min(1.0, max(0.0, context_precision)), 3)


def compute_context_recall(
    ground_truth_answer: Optional[str],
    retrieved_contexts: List[str],
) -> float:
    """Measure fraction of ground truth factual claims present in retrieved context."""
    if not ground_truth_answer or not ground_truth_answer.strip():
        return 1.0
    if not retrieved_contexts:
        return 0.0

    gt_terms = _tokenize_terms(ground_truth_answer)
    if not gt_terms:
        return 1.0

    ctx_terms = _tokenize_terms(" ".join(retrieved_contexts))
    recalled_terms = gt_terms.intersection(ctx_terms)
    recall = len(recalled_terms) / len(gt_terms)

    return round(min(1.0, max(0.0, recall)), 3)


def compute_citation_correctness(
    answer: str,
    retrieved_chunks_or_citations: List[Any],
) -> float:
    """Evaluate whether citations in the answer accurately reference valid chunks and page numbers."""
    citation_pattern = re.compile(
        r"\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]", re.IGNORECASE
    )
    found_citations = citation_pattern.findall(answer)

    if not found_citations:
        lower_ans = answer.lower()
        if "sufficient information" in lower_ans or "insufficient" in lower_ans:
            return 1.0
        # If no citations found and no disclaimer, return baseline
        return 0.5

    # Extract valid signatures from provided chunks or expected citations
    valid_signatures = set()
    for item in retrieved_chunks_or_citations:
        if isinstance(item, dict):
            fname = str(item.get("filename", "")).strip().lower()
            page = int(item.get("page_number", item.get("page", 1)))
            valid_signatures.add((fname, page))
        elif hasattr(item, "filename"):
            fname = str(item.filename).strip().lower()
            page = int(item.page_number)
            valid_signatures.add((fname, page))
        elif hasattr(item, "metadata"):
            meta = getattr(item, "metadata", {}) or {}
            fname = str(meta.get("filename", "")).strip().lower()
            page = int(meta.get("page_number", meta.get("page", 1)))
            valid_signatures.add((fname, page))

    if not valid_signatures:
        return 0.7  # Cannot verify without reference signatures, return neutral

    correct_count = 0
    for fname, p_str in found_citations:
        sig = (fname.strip().lower(), int(p_str))
        if sig in valid_signatures:
            correct_count += 1

    return round(correct_count / len(found_citations), 3)


def compute_tool_selection_accuracy(
    expected_tools: Optional[List[str]],
    selected_tools: List[str],
) -> float:
    """Measure Jaccard set accuracy between expected and invoked tools."""
    exp_set = set(expected_tools or [])
    sel_set = set(selected_tools or [])

    if not exp_set and not sel_set:
        return 1.0
    if not exp_set or not sel_set:
        return 0.0

    intersection = exp_set.intersection(sel_set)
    union = exp_set.union(sel_set)
    return round(len(intersection) / len(union), 3)


def compute_composite_score(metrics: Dict[str, float]) -> float:
    """Compute weighted composite score across all evaluation dimensions."""
    weights = {
        "retrieval_relevance": 0.15,
        "answer_relevance": 0.15,
        "faithfulness": 0.20,
        "context_precision": 0.15,
        "context_recall": 0.15,
        "citation_correctness": 0.10,
        "tool_selection_accuracy": 0.10,
    }

    weighted_sum = sum(
        metrics.get(k, 0.5) * w for k, w in weights.items()
    )
    return round(min(1.0, max(0.0, weighted_sum)), 3)
