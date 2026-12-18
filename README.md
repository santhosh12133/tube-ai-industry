# Tube Intelligence API

Ask questions about a YouTube transcript and trace the answer back to the video. The API splits transcripts into timestamped passages, ranks matching passages and returns the source timestamps with the answer.

**Python · FastAPI · SQLite · ChromaDB · Ollama**

[Setup and API examples](Tube-AI-API-main/README.md) · [Retrieval code](Tube-AI-API-main/services/query.py) · [Tests](Tube-AI-API-main/tests)

## Run locally

From the repository root, enter the application directory before installing dependencies.

```bash
cd Tube-AI-API-main
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For live queries, run Ollama locally with the `llama3.2` model, start the API with `uvicorn app:app --reload` and open the [interactive API docs](http://127.0.0.1:8000/docs). The tests use substitutes for the model and vector store. A passing test suite does not verify a live video or a local model installation.
