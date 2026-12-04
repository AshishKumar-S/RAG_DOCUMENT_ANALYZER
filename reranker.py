from sentence_transformers import CrossEncoder

# A CROSS-ENCODER is a small model made specifically for scoring how well a
# single (question, passage) PAIR match each other. This is different from
# the embedding model used earlier: that one scores the question and each
# chunk SEPARATELY (fast, but approximate). A cross-encoder reads the
# question and the chunk TOGETHER at the same time (slower, but far more
# accurate) — which is exactly what we want for a final quality check.
_reranker_model = None


def get_reranker():
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker_model


def rerank(question, documents, top_k=4):
    """
    RERANKING STEP.

    Why it exists: similarity search (vector search) is fast but
    approximate. It sometimes returns chunks that are only loosely/topically
    related, not chunks that actually answer the question.

    What it does: takes all the candidate chunks pulled back by similarity
    search (possibly across several rewritten queries), scores each one
    against the ORIGINAL question using the cross-encoder, sorts them by
    that score, and keeps only the best `top_k` — these become the
    "Best Chunks" that get passed on as Context to the LLM.
    """
    if not documents:
        return []

    model = get_reranker()
    pairs = [[question, doc.page_content] for doc in documents]
    scores = model.predict(pairs)

    scored_docs = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, _score in scored_docs[:top_k]]