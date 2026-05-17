from doc_rag import DocRag
from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
import shutil
import os

app = FastAPI()

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
def read_root():
    return {"message": "Hello, World!"}



@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    """Accepts a PDF file upload and stores it temporarily."""
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "message": "File uploaded successfully",
        "filename": file.filename,
        "file_path": file_path
    }


@app.post("/search")
def search_user_query(file: UploadFile = File(...), query: str = Form(...)):
    """Accepts a PDF file upload and a user query, passes both to DocRag."""
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    rag = DocRag(pdf_path=file_path, user_query=query)
    result = rag.executor()

    return {
        "query": query,
        "result": result
    }