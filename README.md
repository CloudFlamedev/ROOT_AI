# ROOT_AI - Personal AI Chatbot

A personal AI chatbot built with Python, Streamlit, LangGraph,
Groq and Neon PostgreSQL.

The application supports multiple chat sessions, persistent
conversation history and streaming AI responses.

## Features

- Chat interface built with Streamlit.
- Groq LLM integration.
- LangGraph workflow.
- PostgreSQL connection pooling.
- Persistent conversation memory using LangGraph checkpointer.
- Multiple chat sessions.
- Create and switch conversations.
- Rename conversations.
- Delete conversations and associated checkpoints.
- Automatic conversation titles.
- Token-by-token AI response streaming.
- Persistent message history in Neon PostgreSQL.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| LLM Workflow | LangGraph |
| LLM Integration | LangChain |
| LLM Provider | Groq |
| Database | Neon PostgreSQL |
| Conversation Memory | LangGraph Postgres Checkpointer |
| Database Driver | Psycopg |
| Environment Variables | Python Dotenv |

## Project Structure

```text
ROOT_AI/
│
├── app/
│   ├── database/
│   │   ├── __init__.py
│   │   ├── db.py
│   │   └── models.py
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   └── llm.py
│   │
│   ├── memory/
│   │   ├── __init__.py
│   │   └── checkpointer.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   └── chat_service.py
│   │
│   ├── __init__.py
│   ├── graph.py
│   ├── nodes.py
│   ├── prompts.py
│   └── state.py
│
├── streamlit_app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md