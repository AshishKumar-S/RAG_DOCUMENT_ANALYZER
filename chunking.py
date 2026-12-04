from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_docs(documents):
    """
    CHUNKING STEP.

    LLMs and vector databases work best with small pieces of text, not
    whole documents. This function breaks each page's text into overlapping
    "chunks" (windows of text):

      - chunk_size=1000    -> each chunk is roughly 1000 characters long
      - chunk_overlap=200  -> each chunk shares its last 200 characters with
                              the next chunk, so a sentence/idea that falls
                              right on a chunk boundary doesn't get cut in
                              half and lost.

    "Recursive" splitting means it first tries to cut on paragraph breaks,
    then sentences, then words — only falling back to a hard character cut
    if nothing else fits — which keeps chunks more coherent.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_documents(documents)