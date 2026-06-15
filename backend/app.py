import logging
import os
from pathlib import Path
from typing import Dict, Any, List

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, status
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import UPLOAD_FOLDER
from rag import rag

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

UPLOAD_PATH = Path(UPLOAD_FOLDER)
UPLOAD_PATH.mkdir(parents=True, exist_ok=True)

FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="Heavy RAG API",
    description="Production-ready Retrieval-Augmented Generation backend",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")

class ErrorResponse(BaseModel):
    status: str = "error"
    message: str

class SuccessResponse(BaseModel):
    status: str = "success"

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Return JSON error responses for any unhandled exception."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"status": "error", "message": str(exc)}
    )

@app.get("/health", response_model=SuccessResponse)
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF document, index it, and make it searchable.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are allowed."
        )
    
    safe_filename = Path(file.filename).name
    file_path = UPLOAD_PATH / safe_filename
    
    try:
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        logger.info(f"File saved: {file_path}")
    except Exception as e:
        logger.error(f"Failed to save file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save uploaded file."
        )
    
    try:
        logger.info(f"Upload started: {safe_filename}")
        result = rag.upload_document(str(file_path))
        logger.info(f"Upload completed: {safe_filename}, chunks: {result.get('chunks', 0)}")
        return {
            "status": "success",
            "message": "Document uploaded successfully.",
            "data": result
        }
    except Exception as e:
        logger.error(f"RAG upload failed: {e}")
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document processing failed: {str(e)}"
        )

@app.post("/query")
async def query_documents(request: QueryRequest):
    """
    Ask a question over the indexed documents.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty."
        )
    
    logger.info(f"Question received: {question[:100]}...")
    try:
        result = rag.query(question)
        logger.info(f"Answer generated (length: {len(result.get('answer', ''))})")
        return result
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}"
        )

@app.get("/documents")
async def list_documents():
    """List all uploaded PDF documents."""
    try:
        docs = rag.list_documents()
        return {"documents": docs}
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve document list."
        )

@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """
    Delete a document from the index and filesystem.
    """
    try:
        safe_name = Path(filename).name
        if not safe_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid document name."
            )
        rag.delete_document(safe_name)
        logger.info(f"Document deleted: {safe_name}")
        return {"status": "success"}
    except Exception as e:
        logger.error(f"Delete failed for {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Deletion failed: {str(e)}"
        )

@app.get("/download/{filename}")
async def download_document(filename: str):
    """
    Download an uploaded PDF file.
    """
    safe_name = Path(filename).name
    file_path = UPLOAD_PATH / safe_name
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found."
        )
    return FileResponse(
        path=file_path,
        filename=safe_name,
        media_type="application/pdf"
    )

@app.get("/favicon.ico")
async def favicon():
    """Return empty response for favicon requests."""
    return JSONResponse(status_code=status.HTTP_200_OK, content={})

app.mount("/", StaticFiles(directory=str(FRONTEND_PATH), html=True), name="frontend")

@app.on_event("startup")
async def startup_event():
    """Print startup banner and open browser."""
    banner = """
=========================================
Heavy RAG Started
Frontend : http://127.0.0.1:8000
API Docs : http://127.0.0.1:8000/docs
=========================================
    """
    print(banner)
    logger.info("Heavy RAG application started successfully.")
    import threading, webbrowser
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )