import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from query_rewriting import rewrite_query
from reranker import rerank

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# SYSTEM PROMPT: sets the model's role and ground rules once. It doesn't
# change per question - it's the model's standing instructions for how to
# behave in this app.
SYSTEM_PROMPT = (
    "You are a knowledgeable document assistant. Answer questions using "
    "ONLY the context provided by the user - never guess or rely on "
    "outside knowledge. If the context does not contain enough information "
    "to answer confidently, respond politely and professionally along "
    "these lines: acknowledge the question, explain that the uploaded "
    "document does not appear to cover it, and invite the user to rephrase "
    "the question or upload a document that addresses it. Do not simply "
    "say 'I don't know.' Keep answers clear, concise, and well-organized, "
    "using short paragraphs or bullet points where that improves "
    "readability."
)

# USER PROMPT: the per-question message - just the context and the actual
# question, filled in fresh on every request.
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

# How many chunks similarity search pulls back PER rewritten query,
# before reranking narrows things down.
CANDIDATES_PER_QUERY = 5
# How many chunks survive reranking and actually get sent to the LLM.
FINAL_TOP_K = 4


def run_rag_pipeline(vectorstore, question):
    """
    Runs the full pipeline shown in your diagram, end to end:

    User Question
        -> Query Rewriting   (generate a few phrasings of the question)
        -> Retriever          (turn the vector DB into something searchable)
        -> Similarity Search  (find nearest chunks per phrasing)
        -> Top-K               (a handful of raw candidates per phrasing)
        -> Reranking            (re-score all candidates vs. the REAL question)
        -> Best Chunks           (the reranked winners)
        -> Context                 (best chunks stitched into one text block)
        -> LLM                      (generate the final answer from context)
        -> Grounded Answer
    """

    # ---- Query Rewriting ----
    # Turn 1 question into several phrasings so search has more chances to
    # hit the right wording inside the document.
    queries = rewrite_query(question, n=3)

    # ---- Retriever ----
    # A "retriever" is just the vector store wrapped in a standard interface
    # that knows how to fetch the most relevant chunks for a given query.
    retriever = vectorstore.as_retriever(search_kwargs={"k": CANDIDATES_PER_QUERY})

    # ---- Similarity Search + Top-K (done once per rewritten query) ----
    # "Similarity search" compares the question's embedding (a list of
    # numbers representing its meaning) against every chunk's embedding,
    # and returns the closest (most similar) ones. "Top-K" just means "give
    # me the K best matches" (here, K = CANDIDATES_PER_QUERY).
    candidate_docs = []
    seen_snippets = set()
    for q in queries:
        results = retriever.invoke(q)
        for doc in results:
            # de-duplicate chunks that show up for more than one query variant
            fingerprint = doc.page_content[:200]
            if fingerprint not in seen_snippets:
                seen_snippets.add(fingerprint)
                candidate_docs.append(doc)

    # ---- Reranking -> Best Chunks ----
    best_docs = rerank(question, candidate_docs, top_k=FINAL_TOP_K)

    # ---- Context ----
    # Simply glue the winning chunks together into one block of text that
    # will be handed to the LLM as background knowledge.
    context = "\n\n".join(doc.page_content for doc in best_docs)

    # ---- LLM -> Grounded Answer ----
    # "Grounded" means the answer is based on (grounded in) the retrieved
    # context, rather than the model just making something up from memory.
    llm = ChatGroq(
        model_name="openai/gpt-oss-120b",
        temperature=0.1,
        groq_api_key=GROQ_API_KEY,
    )
    chain = ANSWER_PROMPT | llm
    response = chain.invoke({"context": context, "question": question})

    return {
        "answer": response.content,
        "sources": [
            {"page": doc.metadata.get("page"), "snippet": doc.page_content[:150]}
            for doc in best_docs
        ],
    }