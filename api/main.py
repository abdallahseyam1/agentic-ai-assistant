"""
FastAPI Backend for Agentic AI Assistant
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

import sys
sys.path.append('..')
from agents.coordinator import CoordinatorAgent
from tools.rag_tool import RAGTool
from config import API_HOST, API_PORT


app = FastAPI(
    title="Agentic AI Assistant API",
    description="Multi-agent AI system with RAG capabilities",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
coordinator = CoordinatorAgent()
rag_tool = RAGTool()


# Request/Response Models
class QueryRequest(BaseModel):
    query: str
    use_rag: bool = True
    k: int = 5


class QueryResponse(BaseModel):
    response: str
    sources: List[str] = []
    agents_used: List[str] = []


class DocumentRequest(BaseModel):
    documents: List[str]
    metadatas: Optional[List[dict]] = None


class SearchRequest(BaseModel):
    query: str
    k: int = 5


# Endpoints
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Agentic AI Assistant",
        "version": "1.0.0"
    }


@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a query through the multi-agent system.
    Optionally uses RAG for context retrieval.
    """
    try:
        context = ""
        sources = []
        
        # Get RAG context if enabled
        if request.use_rag:
            docs = rag_tool.search(request.query, k=request.k)
            context = rag_tool.get_context(request.query, k=request.k)
            sources = [doc.metadata.get("source", "Unknown") for doc in docs]
        
        # Build enhanced query with context
        enhanced_query = request.query
        if context:
            enhanced_query = f"""
            Context from knowledge base:
            {context}
            
            User Query: {request.query}
            
            Please use the context above to inform your research and analysis.
            """
        
        # Run the multi-agent workflow
        response = await coordinator.run(enhanced_query)
        
        return QueryResponse(
            response=response,
            sources=sources,
            agents_used=["coordinator", "researcher", "analyst", "writer"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents")
async def add_documents(request: DocumentRequest):
    """Add documents to the RAG knowledge base"""
    try:
        num_chunks = rag_tool.add_documents(
            request.documents,
            request.metadatas
        )
        return {
            "status": "success",
            "chunks_added": num_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a file to the knowledge base"""
    try:
        content = await file.read()
        text = content.decode("utf-8")
        
        num_chunks = rag_tool.add_documents(
            [text],
            [{"source": file.filename}]
        )
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_added": num_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
async def search_documents(request: SearchRequest):
    """Search the knowledge base"""
    try:
        results = rag_tool.search_with_scores(request.query, k=request.k)
        
        return {
            "results": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)
                }
                for doc, score in results
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents")
async def clear_documents():
    """Clear all documents from the knowledge base"""
    try:
        rag_tool.clear()
        return {"status": "success", "message": "Knowledge base cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True
    )
