# 🤖 Agentic AI Assistant

> **IBM RAG and Agentic AI Certification Project**

An intelligent multi-agent system that can research, analyze, and generate comprehensive reports using Retrieval-Augmented Generation (RAG) with agentic workflows.

## 🎯 Features

- **Multi-Agent Architecture**: Coordinator agent routes tasks to specialized agents
- **RAG-Powered Research**: Semantic search across uploaded documents
- **Agentic Workflows**: Agents can use tools, make decisions, and collaborate
- **Streaming Responses**: Real-time response generation
- **Tool Integration**: Web search, calculator, code execution capabilities

## 🛠️ Tech Stack

- **Python 3.10+**
- **LangChain** - LLM orchestration
- **LangGraph** - Agentic workflows
- **FastAPI** - REST API backend
- **ChromaDB** - Vector database
- **Streamlit** - Web interface

## 📁 Project Structure

```
agentic-ai-assistant/
├── agents/
│   ├── coordinator.py      # Main coordinator agent
│   ├── researcher.py       # Research agent
│   ├── analyst.py          # Analysis agent
│   └── writer.py           # Report writing agent
├── tools/
│   ├── search_tool.py      # Web search integration
│   ├── rag_tool.py         # RAG retrieval tool
│   └── calculator.py       # Math operations
├── services/
│   ├── vector_store.py     # ChromaDB operations
│   ├── embeddings.py       # Embedding generation
│   └── llm.py              # LLM configuration
├── api/
│   └── main.py             # FastAPI endpoints
├── ui/
│   └── app.py              # Streamlit interface
├── config.py               # Configuration settings
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY="your-api-key"

# Run the API
uvicorn api.main:app --reload

# Run the UI (in another terminal)
streamlit run ui/app.py
```

## 📊 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Query                                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                  Coordinator Agent                           │
│         (Routes tasks, manages workflow)                     │
└─────────────────────────────────────────────────────────────┘
          │              │              │
          ▼              ▼              ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│  Researcher │  │   Analyst   │  │   Writer    │
│    Agent    │  │    Agent    │  │    Agent    │
└─────────────┘  └─────────────┘  └─────────────┘
          │              │              │
          ▼              ▼              ▼
┌─────────────────────────────────────────────────────────────┐
│                      Tools                                   │
│   [RAG Search] [Web Search] [Calculator] [Code Exec]        │
└─────────────────────────────────────────────────────────────┘
```

## 💡 Key Concepts Demonstrated

1. **Agentic AI**: Autonomous agents that can plan, reason, and execute
2. **RAG Integration**: Grounding responses in retrieved context
3. **Multi-Agent Collaboration**: Specialized agents working together
4. **Tool Use**: Agents leveraging external tools for enhanced capabilities
5. **Workflow Orchestration**: Managing complex multi-step tasks

## 📝 License

MIT License - Abdallah Seyam
