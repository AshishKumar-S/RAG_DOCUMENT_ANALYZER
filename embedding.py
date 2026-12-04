import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()


def embed_and_store(chunks):
    """
    EMBEDDINGS + VECTOR DB STEP.

    "Embedding" = converting a chunk of text into a list of numbers (a
    vector) that represents its MEANING. Chunks with similar meaning end up
    with numbers that are close together mathematically, even if they use
    different words. This is what makes "similarity search" possible later.

    "Vector DB" (Pinecone here) = a database built specifically to store
    these number-lists and quickly find the closest ones to a given query
    vector, out of potentially millions of chunks.
    """
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = "multi-query-rag-index"

    # 1. Initialize Pinecone Client
    pc = Pinecone(api_key=api_key)

    # 2. Check if index exists; if not, create it
    if not pc.has_index(index_name):
        print(f"Index '{index_name}' not found. Creating new serverless index...")
        pc.create_index(
            name=index_name,
            dimension=384,  # Must match 'all-MiniLM-L6-v2' embedding size
            metric="cosine",  # "cosine" = how similarity is measured between vectors
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

        # 3. Wait until the index is ready to avoid 404/403 errors
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
    else:
        # IMPORTANT: this app only tracks ONE active document at a time
        # (see the single global `vector_store` in app.py). If we don't
        # clear out whatever was embedded from a PREVIOUS upload, old
        # chunks stay in the index forever and can get returned as
        # "context" for a completely different document later - which is
        # exactly what causes answers to mix content from unrelated PDFs.
        index = pc.Index(index_name)
        try:
            index.delete(delete_all=True)
            print(f"Cleared previous vectors from '{index_name}' before storing new document.")
        except Exception as e:
            # Pinecone can raise a "namespace not found" style error if the
            # index is already empty - that's fine, just continue.
            print(f"Nothing to clear (index likely already empty): {e}")

    # 4. Initialize Embeddings and Vector Store
    # 'all-MiniLM-L6-v2' is a small, fast, free embedding model that turns
    # each chunk of text into a 384-number vector.
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = PineconeVectorStore.from_documents(
        chunks,
        embeddings,
        index_name=index_name,
    )
    return vectorstore