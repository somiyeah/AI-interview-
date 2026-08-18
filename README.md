AI Interviewer
==============

A Streamlit-based technical interviewer that parses a job description and resume, runs a voice-first interview, and produces an evidence-based skill scorecard with a hire/no-hire recommendation.

Architecture
------------

The interview is driven by backend state, not by browser button state.

1. Streamlit UI uploads JD/resume PDFs and renders the active interview.
2. REST backend creates sessions, stores transcript/context, and provides snapshots.
3. WebSocket gateway receives live turn-taking events from the browser.
4. Interview orchestrator owns the finite-state machine.
5. Interview engine generates adaptive questions and final scorecards.

Core phases:

```text
setup -> question_ready -> ai_speaking -> candidate_turn
      -> candidate_speaking -> thinking -> question_ready
      -> scoring -> complete
```

Why this matters:

- The microphone and speech synthesis lifecycle can fail independently without losing interview state.
- The backend always knows whose turn it is.
- Refreshes and reconnects can restore the latest session snapshot.
- The question engine can reason over JD skills, resume evidence, and transcript context.

Run
---

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501
```

Then open:

```text
http://localhost:8501
```

Backend endpoints:

```text
REST:      http://127.0.0.1:8001
WebSocket: ws://127.0.0.1:8002
```

Environment
-----------

Create `.env` with:

```text
GROQ_API_KEY=your_key_here
```

Without a key, the app still runs with local fallback questions and scoring, which is useful for testing the interview loop.
