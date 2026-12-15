# Mini Task/Ticket Tracker (Class 5 Starter Repo)

Starter repository for Module 1 Class 5 (TA-led Integration Sprint).

## Setup (from inside `module1-class5-task-tracker/`)

*(Tip: if you already activated `week1/day2/.venv`, you can reuse it via `source ../.venv/bin/activate` on macOS/Linux or `source ../.venv/Scripts/activate` on Windows Git Bash, or create a standalone `.venv` below.)*

### Option A: Standard Python `venv` + `pip`
```bash
python -m venv .venv
source .venv/bin/activate   # Windows Git Bash: source .venv/Scripts/activate | PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Then create `.env` (in VS Code: create `.env` and copy the 2 lines from `.env.example`, or run `cp .env.example .env`).

### Option B: `uv`
```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run the App (Two Terminals, activate `.venv` in both!)
Start the FastAPI backend (Terminal 1):
```bash
uvicorn app.main:app --reload
```
*(Why `app.main:app`? Because `app/` has an `__init__.py` file, making it a Python package!)*  
Open Swagger API docs at `http://127.0.0.1:8000/docs`.

Start the Streamlit UI (Terminal 2 — remember to activate `.venv` first):
```bash
streamlit run ui/streamlit_app.py
```
- Browser UI: `http://localhost:8501`
- Inspect `tickets.db`: install **SQLite Viewer** (`qwtel.sqlite-viewer`) in VS Code, or run `sqlite3 -header -column tickets.db "SELECT * FROM tickets;"`.

## Run Tests
```bash
pytest -v
```
Expected result: **8 passed** (covers create/list, update, invalid priority/status/empty title -> 422, and 404 on a missing ticket).
Tests use pytest's `tmp_path`, so they never touch your real `tickets.db`.

## API Summary
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Returns `{"status": "ok"}` |
| POST | `/tickets` | Create a ticket (201); empty title or invalid priority -> 422 |
| GET | `/tickets` | List tickets, newest first |
| PATCH | `/tickets/{id}` | Update `status` and/or `priority`; 404 if the ID does not exist, 422 on invalid values |

## Project Layout
- `app/schemas.py` - Pydantic request/response models (validation)
- `app/db.py` - all parameterized SQLite queries
- `app/main.py` - FastAPI routes
- `ui/streamlit_app.py` - Streamlit UI (create tickets, view tickets, change status)
- `tests/test_tickets.py` - pytest suite

## Git Notes
`.env`, `.venv/`, `__pycache__/` and `*.db` are in `.gitignore` and must never be committed.
