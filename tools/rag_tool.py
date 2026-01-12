"""
RAG Tool - Retrieval-Augmented Generation for document search
"""
from typing import List, Optional
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

import sys
sys.path.append('..')
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME, EMBEDDING_MODEL


class RAGTool:
    """
    RAG-powered document search and retrieval tool.
    Uses ChromaDB for vector storage and semantic search.
    """
    
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        self.vector_store = self._init_vector_store()
    
    def _init_vector_store(self) -> Chroma:
        """Initialize or load the vector store"""
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=CHROMA_PERSIST_DIR
        )
    
    def add_documents(self, documents: List[str], metadatas: Optional[List[dict]] = None) -> int:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of document texts
            metadatas: Optional list of metadata dicts
            
        Returns:
            Number of chunks added
        """
        # Split documents into chunks
        all_chunks = []
        all_metadatas = []
        
        for i, doc in enumerate(documents):
            chunks = self.text_splitter.split_text(doc)
            all_chunks.extend(chunks)
            
            # Add metadata to each chunk
            if metadatas and i < len(metadatas):
                all_metadatas.extend([metadatas[i]] * len(chunks))
            else:
                all_metadatas.extend([{"source": f"doc_{i}"}] * len(chunks))
        
        # Add to vector store
        self.vector_store.add_texts(
            texts=all_chunks,
            metadatas=all_metadatas
        )
        
        return len(all_chunks)
    
    def search(self, query: str, k: int = 5) -> List[Document]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        results = self.vector_store.similarity_search(query, k=k)
        return results
    
    def search_with_scores(self, query: str, k: int = 5) -> List[tuple]:
        """
        Search with relevance scores.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of (document, score) tuples
        """
        results = self.vector_store.similarity_search_with_score(query, k=k)
        return results
    
    def hybrid_search(self, query: str, k: int = 5) -> List[Document]:
        """
        Hybrid search combining semantic and keyword search.
        Uses MMR (Maximum Marginal Relevance) for diversity.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of relevant documents
        """
        results = self.vector_store.max_marginal_relevance_search(
            query,
            k=k,
            fetch_k=k * 2
        )
        return results
    
    def get_context(self, query: str, k: int = 3) -> str:
        """
        Get formatted context for LLM prompts.
        
        Args:
            query: Search query
            k: Number of context chunks
            
        Returns:
            Formatted context string
        """
        docs = self.search(query, k=k)
        
        context_parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            context_parts.append(f"[Source {i}: {source}]\n{doc.page_content}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def clear(self):
        """Clear all documents from the vector store"""
        self.vector_store.delete_collection()
        self.vector_store = self._init_vector_store()


# Example usage
if __name__ == "__main__":
    rag = RAGTool()
    
    # Add sample documents
    docs = [
        "Artificial Intelligence is transforming industries worldwide.",
        "Machine Learning models can predict customer behavior.",
        "Deep Learning enables complex pattern recognition."
    ]
    
    num_chunks = rag.add_documents(docs)
    print(f"Added {num_chunks} chunks")
    
    # Search
    results = rag.search("AI applications")
    for doc in results:
        print(f"- {doc.page_content[:100]}...")
