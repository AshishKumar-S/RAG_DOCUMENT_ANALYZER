import shutil, os, webbrowser, uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from data_ingestion import load_pdf
from chunking import split_docs
from embedding import embed_and_store
from main import run_rag_pipeline

app = FastAPI()

# Mount the static directory to protect source code but allow access to UI assets
app.mount("/static", StaticFiles(directory="static"), name="static")

vector_store = None


@app.get("/")
async def serve_ui():
    # Ensure your HTML file matches this exact name (case-sensitive in Linux)
    return FileResponse("index.html")


@app.post("/upload")
async def handle_upload(file: UploadFile = File(...)):
    # FIX: Prepend '/tmp/' so the secure non-root user can write the file
    temp_path = f"/tmp/temp_{file.filename}"

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # load_pdf now automatically OCRs any page that has no extractable text
    # (scanned pages / image-only pages), in addition to normal text pages.
    docs = load_pdf(temp_path)
    chunks = split_docs(docs)
    global vector_store
    vector_store = embed_and_store(chunks)

    os.remove(temp_path)
    return {"status": "Success", "message": "Knowledge Base Ready!"}


@app.post("/ask")
async def ask_question(query: str = Form(...)):
    if not vector_store:
        return {"answer": "Error: Please upload a PDF first."}

    # Full pipeline: query rewriting -> retrieval -> reranking -> LLM answer
    result = run_rag_pipeline(vector_store, query)
    return result


# Automatically open the browser when the script runs locally
if __name__ == "__main__":
    port = 8000
    webbrowser.open(f"http://127.0.0.1:{port}")
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)