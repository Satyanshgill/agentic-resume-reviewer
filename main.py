import os
import shutil
from doc_rag import DocRag
from pydantic import BaseModel, Field
from controller import GeneralController
from doc_uploader import DocumentUploader
from fastapi import FastAPI, UploadFile, File, Form

app = FastAPI()

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class QueryRequest(BaseModel):
    doc_id: str
    user_query: str = Field(..., min_length=1)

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


@app.post("/upload_document")
def upload_document(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    obj = DocumentUploader(pdf_path=file_path)
    obj.executor()

    return {
            "message": "File chunked and uploaded to Database."
        }


@app.post("/query")
def search_query_based_doc_id(request: QueryRequest):
    doc_id = request.doc_id
    user_query = request.user_query

    ctrl = GeneralController()
    response = ctrl.execute_query(doc_id, user_query)

    return {
        "doc_id": doc_id,
        "user_query": user_query,
        "response": response
    }

@app.get("/fetch_data")
def fetch_data():
    ctrl = GeneralController()
    result = ctrl.fetch_records_from_db()

    return {"result": result}