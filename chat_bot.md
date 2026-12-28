# Personal AI Chatbot — Architecture and Database Flow

## 1. Main components

| Component | Responsibility |
|---|---|
| **Streamlit** | Displays the chatbot interface in the browser. |
| **Chat Service** | Creates users and conversations, and saves and loads chat messages. |
| **LangGraph** | Runs the chatbot workflow and manages conversation state. |
| **Chatbot Node** | Prepares the messages and calls the language model. |
| **Groq LLM** | Reads the prompt and generates the AI response. |
| **Neon PostgreSQL** | Stores application data and LangGraph checkpoints. |
| **PostgreSQL Checkpointer** | Saves and restores LangGraph state for each conversation. |

## 2. What happens when the application starts?

You start the application with:

```bash
streamlit run streamlit_app.py
```

The application then:

1. Starts the Streamlit interface.
2. Loads the database connection pool.
3. Creates the LangGraph PostgreSQL checkpointer.
4. Runs the checkpointer setup so its required tables exist.
5. Builds the LangGraph workflow and connects it to the checkpointer.
6. Finds or creates the default application user.
7. Loads that user's conversations from Neon.
8. Opens a new conversation if the user has none.
9. Displays the chat interface and conversation history.

The Streamlit resource cache keeps the database pool and chatbot resources available across normal Streamlit reruns.

## 3. What happens when a user sends a message?

Example user message:

> Explain Python to me.

The flow is:

1. **Streamlit receives the message.** The user types a message in the chat input.
2. **The Chat Service saves the user message.** It inserts the message into the application `messages` table and updates the conversation's `updated_at` value.
3. **Streamlit calls LangGraph.** It sends the new message and a `thread_id` for the active conversation.
4. **The checkpointer restores the conversation state.** LangGraph uses the same `thread_id` to find the saved state for this conversation. For a new conversation, there may be no earlier state.
5. **The Chatbot Node prepares the prompt.** It adds the system prompt to the conversation messages.
6. **The node calls Groq.** Groq processes the messages and generates an answer.
7. **LangGraph updates and saves its state.** The checkpointer stores the updated graph state in Neon.
8. **The Chat Service saves the assistant response.** It inserts the AI response into the application `messages` table.
9. **Streamlit reruns and displays the history.** It loads the messages from the application table and shows the user message and AI response.

## 4. Application database tables

The application uses three tables that we created.

| Table | What it stores | Example |
|---|---|---|
| `users` | User information | User ID and email |
| `conversations` | Separate chat sessions | Python Learning, AI Projects |
| `messages` | User and assistant messages | “Explain Python” and the AI answer |

### How the tables are related

```text
users
  |
  | One user can have many conversations
  v
conversations
  |
  | One conversation can have many messages
  v
messages
```

Example:

```text
User: Alex
  |
  |--- Conversation 1: Python Learning
  |       |--- User: Explain Python.
  |       |--- Assistant: Python is a programming language.
  |
  |--- Conversation 2: LangGraph
          |--- User: What is LangGraph?
          |--- Assistant: LangGraph helps build stateful workflows.
```

## 5. What are the LangGraph checkpoint tables?

The checkpointer creates and uses its own tables in the same Neon database. These tables are separate from the three application tables.

- **Application `messages` table:** The Streamlit application uses this table to load and display the chat transcript.
- **LangGraph checkpoint tables:** LangGraph uses these tables to save and restore the graph state.

Both are needed in our current design because they have different jobs. The application table supports the chat-history interface. The checkpoint tables support LangGraph memory.

## 6. How conversation memory works

A `thread_id` identifies one LangGraph conversation. Our application uses the active conversation's ID as its `thread_id`.

Example:

```text
Conversation A
thread_id = conversation-A

User: My name is Alex.
Assistant: Nice to meet you, Alex.

User: What is my name?
Assistant: Your name is Alex.
```

This works because:

1. LangGraph saves the conversation state through the checkpointer.
2. Neon stores the checkpoint data.
3. The next request uses the same `thread_id`.
4. LangGraph restores the earlier state and adds the new message.
5. The Groq model receives the available conversation messages and can use that context to answer.

A new chat receives a different conversation ID and therefore a different `thread_id`. Its conversation state is separate.

**This is short-term conversation memory.** It keeps the context of one chat session. It is not yet a separate long-term memory system that carries selected facts across different chat sessions.

## 7. Complete architecture diagram

```text
                         USER
                           |
                           v
                      STREAMLIT UI
                           |
                           v
                      CHAT SERVICE
                           |
             Save user message in app table
                           |
                           v
                    NEON POSTGRESQL
                           |
                           v
                        LANGGRAPH
                           |
               Restore state by thread_id
                           |
                           v
                     CHATBOT NODE
                           |
                 Add system prompt and
                  conversation messages
                           |
                           v
                        GROQ LLM
                           |
                  Generate AI response
                           |
                           v
                        LANGGRAPH
                           |
                Save updated graph state
                  through checkpointer
                           |
                           v
                    NEON POSTGRESQL
                           |
             Save assistant message in app table
                           |
                           v
                      STREAMLIT UI
                           |
                           v
                  DISPLAY THE ANSWER
```

## 8. Remember these key points

1. **Streamlit** = Frontend.
2. **Chat Service** = Application database operations.
3. **LangGraph** = Workflow and conversation-state management.
4. **Chatbot Node** = Calls the model with the prompt and messages.
5. **Groq** = Language model that generates the answer.
6. **Neon PostgreSQL** = Persistent database storage.
7. **Checkpointer** = Saves and restores LangGraph state.
8. **Thread ID** = Identifies one conversation for LangGraph.

## 9. Current project scope

The current version has a working Groq connection, a basic LangGraph chatbot, Neon application tables, and PostgreSQL-backed conversation checkpoints. The Streamlit interface uses the application tables for chat history and the checkpointer for LangGraph state.

Features such as authentication, public multi-user access, long-term memory, document uploads, and RAG are future improvements. They are not part of the current implementation yet.
