# RAG Chatbot

A [Streamlit](https://streamlit.io/) app for asking questions about uploaded
documents (`.txt`, `.pdf`, `.docx`). Uploaded files are chunked with
LangChain's `RecursiveCharacterTextSplitter`, and questions are answered by a
Together AI chat model via `langchain-together`.

## Setup

1. **Clone the repo and enter the directory.**

2. **Create a virtual environment and install dependencies:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure your Together AI credentials.**

   The app reads credentials through Streamlit's secrets mechanism
   (`st.secrets`), not environment variables. Create
   `.streamlit/secrets.toml` with:

   ```toml
   [together_ai]
   api_key = "your-together-ai-api-key"
   model = "meta-llama/Llama-3-70b-chat-hf"
   ```

   `.env.example` lists the same two values (`TOGETHER_API_KEY`,
   `TOGETHER_MODEL`) for reference if you prefer to manage secrets via a
   `.env` file in your own tooling; copy it to `.env` and fill in real
   values, then mirror them into `secrets.toml` as shown above. Never commit
   `.env` or `secrets.toml`.

## Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically http://localhost:8501), upload
one or more `.txt`, `.pdf`, or `.docx` files, and ask questions about their
contents in the chat box.
