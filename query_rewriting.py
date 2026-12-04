import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# SYSTEM PROMPT: standing instructions for the rewriting task - sets the
# model's job once, separate from the actual question being rewritten.
SYSTEM_PROMPT = (
    "You help improve document search by rewriting questions. Given a "
    "question, write alternative versions that keep the same meaning but "
    "use different words or phrasing, so a search system has more chances "
    "to match the exact wording used inside a document. Return ONLY the "
    "questions, one per line - no numbering, no bullets, no extra "
    "commentary."
)

# USER PROMPT: the per-request message - just how many variants to make,
# and the original question, filled in fresh each call.
REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Write {n} alternative versions of this question:\n\n{question}"),
    ]
)


def rewrite_query(question, n=3):
    """
    QUERY REWRITING STEP.

    Why it exists: a user might ask "How much does it cost?" while the PDF
    actually says "pricing" or "subscription fees". A single literal
    similarity search could miss that chunk entirely because the wording
    doesn't line up closely enough in embedding space.

    What it does: asks the LLM to produce a few reworded versions of the
    user's question (synonyms, different phrasing, more/less formal, etc).
    We then search the vector database once per version and combine the
    results, which greatly increases the odds of finding the right chunk.

    Returns: a list of strings -> [original_question, variant_1, variant_2, ...]
    """
    llm = ChatGroq(
        model_name="openai/gpt-oss-120b",
        temperature=0.3,
        groq_api_key=GROQ_API_KEY,
    )
    chain = REWRITE_PROMPT | llm
    response = chain.invoke({"n": n, "question": question})

    variants = [line.strip() for line in response.content.split("\n") if line.strip()]

    all_queries = [question]
    for v in variants:
        if v.lower() != question.lower():
            all_queries.append(v)

    return all_queries