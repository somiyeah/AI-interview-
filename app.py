from __future__ import annotations

import html
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import streamlit as st
import streamlit.components.v1 as components

from backend import run_server
from src.logging_utils import configure_logging, get_logger
from src.parser import extract_text_from_pdf


configure_logging()
logger = get_logger(__name__)
load_dotenv()

BACKEND_PORT = int(os.getenv("AI_INTERVIEWER_BACKEND_PORT", "8001"))
BACKEND_URL = f"http://127.0.0.1:{BACKEND_PORT}"
WEBSOCKET_PORT = int(os.getenv("AI_INTERVIEWER_WS_PORT", "8002"))
WEBSOCKET_URL = f"ws://127.0.0.1:{WEBSOCKET_PORT}"


st.set_page_config(
    page_title="TalentSonic AI Interviewer",
    page_icon="AI",
    layout="wide",
)


def backend_request(method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    body = json.dumps(payload or {}).encode("utf-8")
    request = urllib.request.Request(
        f"{BACKEND_URL}{path}",
        data=body if method.upper() != "GET" else None,
        method=method.upper(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8")
        try:
            detail = json.loads(detail).get("detail", detail)
        except json.JSONDecodeError:
            pass
        raise RuntimeError(str(detail)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Backend is not reachable at {BACKEND_URL}: {exc.reason}") from exc


def is_backend_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{BACKEND_URL}/health", timeout=1.5) as response:
            return response.status == 200
    except Exception:
        return False


def wait_for_port(port: int, timeout_seconds: float = 6.0) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.35)
            if sock.connect_ex(("127.0.0.1", port)) == 0 and is_backend_healthy():
                return True
        time.sleep(0.2)
    return False


@st.cache_resource(show_spinner=False)
def ensure_backend() -> bool:
    if is_backend_healthy():
        return True

    thread = threading.Thread(target=run_server, kwargs={"port": BACKEND_PORT}, daemon=True)
    thread.start()
    return wait_for_port(BACKEND_PORT)


def load_backend_state(session_id: str) -> Dict[str, Any]:
    return backend_request("GET", f"/sessions/{session_id}")


def query_value(name: str) -> str:
    value = st.query_params.get(name)
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value or "")


def set_session_route(session_id: str, stage: str = "active") -> None:
    try:
        st.query_params["session_id"] = session_id
        st.query_params["stage"] = stage
    except Exception:
        logger.debug("could not update query params", exc_info=True)


def clear_session_route() -> None:
    try:
        st.query_params.clear()
    except Exception:
        logger.debug("could not clear query params", exc_info=True)


def init_state() -> None:
    defaults = {
        "backend_session_id": "",
        "backend_state": {},
        "chat_history": [],
        "last_ai_question": "",
        "stage": "setup",
        "scorecard": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    route_session_id = query_value("session_id")
    route_stage = query_value("stage")
    if route_session_id and not st.session_state.backend_session_id:
        st.session_state.backend_session_id = route_session_id
        st.session_state.stage = "score" if route_stage == "score" else "active"


def reset_session() -> None:
    for key in ["backend_session_id", "backend_state", "chat_history", "last_ai_question", "scorecard"]:
        st.session_state[key] = "" if key in {"backend_session_id", "last_ai_question"} else [] if key == "chat_history" else None
    st.session_state.stage = "setup"
    clear_session_route()


def apply_styles() -> None:
    st.markdown(
        """
        <style>
            #MainMenu, footer, header {visibility: hidden;}
            .block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 2rem;}
            html, body, [class*="css"] {font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;}
            .app-title {font-size: 34px; line-height: 1.1; font-weight: 780; color: #111827; margin: 0 0 10px;}
            .app-subtitle {font-size: 15px; line-height: 1.6; color: #4b5563; max-width: 760px; margin: 0;}
            .section-label {font-size: 11px; font-weight: 750; letter-spacing: .12em; color: #6b7280; text-transform: uppercase; margin-bottom: 10px;}
            .status-pill {display: inline-flex; align-items: center; gap: 8px; border: 1px solid #d1d5db; border-radius: 999px; padding: 6px 10px; color: #374151; font-size: 12px; font-weight: 650; background: #ffffff;}
            .score-card {border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; background: #ffffff;}
            .metric-value {font-size: 28px; font-weight: 780; color: #111827; margin-top: 6px;}
            .skill-row {border-top: 1px solid #e5e7eb; padding: 15px 0;}
            .skill-row:first-child {border-top: 0;}
            .skill-header {display: flex; justify-content: space-between; gap: 16px; align-items: baseline; margin-bottom: 7px;}
            .skill-name {font-size: 15px; font-weight: 750; color: #111827;}
            .skill-score {font-size: 14px; font-weight: 760; color: #2563eb;}
            .muted {color: #6b7280; font-size: 13px; line-height: 1.5;}
            .stButton > button {border-radius: 8px; font-weight: 700; min-height: 42px;}
            .stTextInput input, .stTextArea textarea {border-radius: 8px;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div style="padding: 8px 0 22px;">
            <div class="status-pill">Live JD and resume interview engine</div>
            <h1 class="app-title">{html.escape(title)}</h1>
            <p class="app-subtitle">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_setup() -> None:
    render_header(
        "Technical interviewer for evidence-based hiring",
        "Upload a job description and resume. The interview adapts question by question, then produces a skill matrix and hire recommendation.",
    )

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    if not api_key:
        st.warning("Add GROQ_API_KEY to .env for model-generated questions. Without it, the app still runs with local fallback questions.")

    st.caption(f"Backend: {BACKEND_URL} | Events: {WEBSOCKET_URL}")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("<div class='section-label'>Role context</div>", unsafe_allow_html=True)
            company_input = st.text_input("Company", value="Google")
            role_input = st.text_input("Role", value="Software Engineer")
            jd_file = st.file_uploader("Job description PDF", type=["pdf"])

    with right:
        with st.container(border=True):
            st.markdown("<div class='section-label'>Candidate context</div>", unsafe_allow_html=True)
            resume_file = st.file_uploader("Resume PDF", type=["pdf"])
            st.caption("PDF text is extracted locally, then the backend compares JD requirements, resume evidence, and interview answers.")

    if st.button("Start interview", type="primary", use_container_width=True):
        if not (jd_file and resume_file and company_input.strip() and role_input.strip()):
            st.error("Upload both PDFs and complete the company and role fields.")
            return

        with st.spinner("Preparing interview context..."):
            try:
                jd_text = extract_text_from_pdf(jd_file)
                resume_text = extract_text_from_pdf(resume_file)
                response = backend_request(
                    "POST",
                    "/sessions",
                    {
                        "jd_text": jd_text,
                        "resume_text": resume_text,
                        "company_name": company_input.strip(),
                        "job_title": role_input.strip(),
                    },
                )
            except Exception as exc:
                logger.exception("session creation failed")
                st.error(str(exc))
                return

        st.session_state.backend_session_id = response["session_id"]
        st.session_state.backend_state = response
        st.session_state.last_ai_question = response["first_question"]
        st.session_state.chat_history = response.get("chat_history", [])
        st.session_state.scorecard = None
        st.session_state.stage = "active"
        set_session_route(response["session_id"], "active")
        st.rerun()


def render_voice_component(session_id: str, question_text: str, state: Dict[str, Any]) -> None:
    chat_history = state.get("chat_history", [])
    turn_index = int(state.get("turn_index", 0) or 0)
    phase = str(state.get("phase", "question_ready") or "question_ready")
    voice_html = """
    <div class="voice-panel">
        <style>
            .voice-panel {font-family: Inter, system-ui, sans-serif; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px; background: #ffffff; color: #111827;}
            .voice-top {display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: start;}
            .mini-label {font-size: 11px; font-weight: 780; letter-spacing: .1em; color: #6b7280; text-transform: uppercase; margin-bottom: 6px;}
            .question-box {min-height: 58px; border: 1px solid #e5e7eb; border-radius: 8px; padding: 11px 12px; background: #f8fafc; font-size: 14px; line-height: 1.45; color: #111827;}
            .phase-pill {white-space: nowrap; border: 1px solid #d1d5db; border-radius: 999px; padding: 6px 10px; color: #374151; background: #ffffff; font-size: 12px; font-weight: 700;}
            .controls {display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 12px;}
            .voice-btn {height: 40px; padding: 0 13px; border-radius: 8px; font-weight: 760; cursor: pointer;}
            .voice-primary {border: 0; background: #2563eb; color: #ffffff;}
            .voice-primary[disabled] {background: #111827; cursor: not-allowed;}
            .voice-secondary {border: 1px solid #d1d5db; background: #ffffff; color: #111827;}
            .voice-secondary[disabled] {color: #9ca3af; cursor: not-allowed;}
            .mic-status {color: #4b5563; font-size: 13px; min-height: 18px;}
            .answer-label {display: block; margin-top: 13px; font-size: 12px; font-weight: 760; color: #374151;}
            .answer-box {width: 100%; box-sizing: border-box; resize: vertical; min-height: 82px; margin-top: 6px; border: 1px solid #d1d5db; border-radius: 8px; padding: 10px 11px; font-family: Inter, system-ui, sans-serif; font-size: 14px; line-height: 1.45; color: #111827; background: #ffffff;}
            .answer-box:focus {outline: 2px solid #93c5fd; outline-offset: 1px;}
            .sync-row {display: flex; justify-content: space-between; gap: 12px; margin-top: 7px; color: #6b7280; font-size: 12px;}
            .transcript {margin-top: 8px; max-height: 126px; overflow-y: auto; border-top: 1px solid #e5e7eb; padding-top: 8px;}
            .turn {display: grid; grid-template-columns: 86px minmax(0, 1fr); gap: 8px; padding: 6px 0; border-bottom: 1px solid #f3f4f6;}
            .turn:last-child {border-bottom: 0;}
            .turn-role {font-size: 12px; font-weight: 780; color: #4b5563;}
            .turn-text {font-size: 13px; line-height: 1.4; color: #111827; overflow-wrap: anywhere;}
            .empty-transcript {color: #6b7280; font-size: 13px; padding: 8px 0;}
            @media (max-width: 640px) {
                .voice-top {grid-template-columns: 1fr;}
                .phase-pill {justify-self: start;}
                .turn {grid-template-columns: 1fr;}
            }
        </style>
        <div class="voice-top">
            <div>
                <div class="mini-label">Current question</div>
                <div id="voice-question" class="question-box"></div>
            </div>
            <div id="phase-pill" class="phase-pill">Syncing</div>
        </div>
        <div class="controls">
            <button id="record-btn" class="voice-btn voice-primary" disabled>Question playing</button>
            <button id="stop-btn" class="voice-btn voice-secondary" disabled>Stop & submit</button>
            <button id="replay-btn" class="voice-btn voice-secondary">Replay</button>
            <div id="mic-status" class="mic-status">Connecting to interview engine...</div>
        </div>
        <label class="answer-label" for="candidate-answer">Candidate answer</label>
        <textarea id="candidate-answer" class="answer-box" readonly placeholder="Candidate speech will appear here as text."></textarea>
        <div class="sync-row">
            <span id="answer-status">Waiting for the interviewer.</span>
            <span id="sync-status">Transcript synced</span>
        </div>
        <div class="mini-label" style="margin-top: 12px;">Live transcript</div>
        <div id="mini-transcript" class="transcript"></div>
    </div>
    <script>
        const btn = document.getElementById('record-btn');
        const stopBtn = document.getElementById('stop-btn');
        const replayBtn = document.getElementById('replay-btn');
        const statusText = document.getElementById('mic-status');
        const answerStatus = document.getElementById('answer-status');
        const syncStatus = document.getElementById('sync-status');
        const phasePill = document.getElementById('phase-pill');
        const voiceQuestion = document.getElementById('voice-question');
        const answerBox = document.getElementById('candidate-answer');
        const transcriptBox = document.getElementById('mini-transcript');
        let currentPrompt = __QUESTION_TEXT__;
        let currentTurnIndex = __TURN_INDEX__;
        let currentPhase = __PHASE__;
        let latestHistory = __CHAT_HISTORY__;
        const backendUrl = __BACKEND_URL__;
        const websocketUrl = __WEBSOCKET_URL__;
        const sessionId = __SESSION_ID__;
        const SpeechAPI = window.SpeechRecognition || window.webkitSpeechRecognition;
        const AUTO_SUBMIT_DELAY_MS = 1800;
        let recognizer = null;
        let socket = null;
        let isRecording = false;
        let isSubmitting = false;
        let finalTranscript = '';
        let interimTranscript = '';
        let autoSubmitTimer = null;
        let activeAnswerId = '';
        let awaitingParentSync = false;

        function normalizeTranscript(text) {
            return (text || '').replace(/\\s+/g, ' ').trim();
        }

        function formatPhase(phase) {
            const cleaned = (phase || 'syncing').replace(/_/g, ' ');
            return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
        }

        function setQuestion(text) {
            currentPrompt = text || currentPrompt || '';
            voiceQuestion.textContent = currentPrompt || 'Waiting for the next question...';
        }

        function promptFingerprint(text) {
            let hash = 0;
            const input = text || '';
            for (let i = 0; i < input.length; i++) {
                hash = ((hash << 5) - hash) + input.charCodeAt(i);
                hash |= 0;
            }
            return String(Math.abs(hash));
        }

        function spokenKeyFor(text) {
            return `talentsonic-spoken-${sessionId}-${currentTurnIndex}-${promptFingerprint(text)}`;
        }

        function updatePhase(phase) {
            currentPhase = phase || currentPhase;
            phasePill.textContent = formatPhase(currentPhase);
        }

        function roleLabel(role) {
            return role === 'assistant' ? 'Interviewer' : 'Candidate';
        }

        function renderTranscript(history, pendingAnswer = '') {
            const rows = Array.isArray(history) ? [...history] : [];
            const cleanPending = normalizeTranscript(pendingAnswer);
            const lastRow = rows.length ? rows[rows.length - 1] : null;
            if (cleanPending && !(lastRow && lastRow.role === 'user' && normalizeTranscript(lastRow.content) === cleanPending)) {
                rows.push({ role: 'user', content: cleanPending });
            }
            transcriptBox.innerHTML = '';
            const visibleRows = rows.slice(-8);
            if (!visibleRows.length) {
                const empty = document.createElement('div');
                empty.className = 'empty-transcript';
                empty.textContent = 'Transcript will appear as the interview starts.';
                transcriptBox.appendChild(empty);
                return;
            }
            visibleRows.forEach((item) => {
                const row = document.createElement('div');
                row.className = 'turn';
                const role = document.createElement('div');
                role.className = 'turn-role';
                role.textContent = roleLabel(item.role);
                const content = document.createElement('div');
                content.className = 'turn-text';
                content.textContent = item.content || '';
                row.appendChild(role);
                row.appendChild(content);
                transcriptBox.appendChild(row);
            });
            transcriptBox.scrollTop = transcriptBox.scrollHeight;
        }

        function syncFromSession(session) {
            if (!session) return;
            latestHistory = Array.isArray(session.chat_history) ? session.chat_history : latestHistory;
            currentTurnIndex = Number(session.turn_index || currentTurnIndex || 0);
            updatePhase(session.phase || currentPhase);
            if (session.last_question) setQuestion(session.last_question);
            renderTranscript(latestHistory, isSubmitting ? currentCandidateText() : '');
            syncStatus.textContent = 'Transcript synced';
        }

        function sendEvent(payload) {
            if (!socket || socket.readyState !== WebSocket.OPEN) return false;
            socket.send(JSON.stringify({ ...payload, session_id: sessionId }));
            return true;
        }

        function reloadInterview(stage = 'active') {
            const params = new URLSearchParams(window.parent.location.search);
            params.set('session_id', sessionId);
            params.set('stage', stage);
            params.set('refresh', String(Date.now()));
            try {
                window.parent.location.replace(`${window.parent.location.pathname}?${params.toString()}`);
                return true;
            } catch (error) {
                syncStatus.textContent = 'Live component sync active';
                return false;
            }
        }

        function continueLocallyWithQuestion(nextQuestion) {
            if (!awaitingParentSync || document.visibilityState === 'hidden') return;
            awaitingParentSync = false;
            isSubmitting = false;
            activeAnswerId = '';
            finalTranscript = '';
            interimTranscript = '';
            answerBox.value = '';
            if (nextQuestion) {
                setQuestion(nextQuestion);
                localStorage.removeItem(spokenKeyFor(nextQuestion));
                syncStatus.textContent = 'Transcript synced live';
                speak(nextQuestion);
            } else {
                setReady();
            }
        }

        function requestPageSync(stage = 'active', nextQuestion = '') {
            awaitingParentSync = Boolean(stage === 'active' && nextQuestion);
            reloadInterview(stage);
            if (awaitingParentSync) {
                window.setTimeout(() => continueLocallyWithQuestion(nextQuestion), 700);
            }
        }

        function setReady() {
            if (isSubmitting) return;
            btn.disabled = false;
            stopBtn.disabled = true;
            btn.style.cursor = 'pointer';
            btn.textContent = 'Start speaking';
            statusText.textContent = 'Ready for the candidate answer.';
            answerStatus.textContent = 'Speech will be transcribed here.';
        }

        function setBusy(label, message) {
            btn.disabled = true;
            stopBtn.disabled = true;
            btn.style.cursor = 'not-allowed';
            btn.textContent = label;
            statusText.textContent = message || label;
        }

        function setRecording() {
            btn.disabled = true;
            stopBtn.disabled = false;
            btn.textContent = 'Listening';
            statusText.textContent = 'Listening to the candidate.';
            answerStatus.textContent = 'Transcribing speech...';
        }

        function currentCandidateText() {
            return normalizeTranscript(`${finalTranscript} ${interimTranscript}`) || normalizeTranscript(answerBox.value);
        }

        function renderCandidateText() {
            const text = currentCandidateText();
            answerBox.value = text;
            answerStatus.textContent = text ? 'Candidate speech captured.' : 'Listening for speech...';
            renderTranscript(latestHistory, text);
        }

        function clearAutoSubmitTimer() {
            if (autoSubmitTimer) window.clearTimeout(autoSubmitTimer);
            autoSubmitTimer = null;
        }

        function scheduleAutoSubmit() {
            clearAutoSubmitTimer();
            if (!currentCandidateText()) return;
            autoSubmitTimer = window.setTimeout(() => submitAnswer(currentCandidateText()), AUTO_SUBMIT_DELAY_MS);
        }

        function newAnswerId(transcript) {
            return `${sessionId}-${currentTurnIndex}-${Date.now()}-${promptFingerprint(transcript)}`;
        }

        function submitAnswerViaRest(transcript, answerId) {
            fetch(`${backendUrl}/sessions/${sessionId}/answer`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ answer: transcript, answer_id: answerId })
            })
            .then(async (response) => {
                const data = await response.json();
                if (!response.ok) throw new Error(data.detail || 'Answer submission failed');
                syncFromSession(data);
                statusText.textContent = 'Next question is ready. Syncing the page.';
                const nextQuestion = data.next_question || data.last_question || '';
                requestPageSync('active', nextQuestion);
            })
            .catch((error) => {
                isSubmitting = false;
                activeAnswerId = '';
                statusText.textContent = `Submission error: ${error.message}`;
                answerStatus.textContent = 'Try again or use the typed answer fallback below.';
                setReady();
            });
        }

        function submitAnswer(rawTranscript) {
            const transcript = normalizeTranscript(rawTranscript);
            if (!transcript || isSubmitting) return;
            clearAutoSubmitTimer();
            isSubmitting = true;
            activeAnswerId = activeAnswerId || newAnswerId(transcript);
            answerBox.value = transcript;
            renderTranscript(latestHistory, transcript);
            setBusy('Analyzing...', 'Analyzing the candidate answer and preparing the next question.');
            answerStatus.textContent = 'Answer submitted for analysis.';
            syncStatus.textContent = 'Waiting for backend update';
            if (isRecording && recognizer) {
                try { recognizer.stop(); } catch (error) {}
            }
            const sent = sendEvent({ type: 'candidate.answer', answer: transcript, answer_id: activeAnswerId });
            if (!sent) submitAnswerViaRest(transcript, activeAnswerId);
        }

        function speak(text, remember = true) {
            if (!text) {
                setReady();
                return;
            }
            setQuestion(text);
            if (!('speechSynthesis' in window) || !window.SpeechSynthesisUtterance) {
                statusText.textContent = 'Speech playback is unavailable in this browser.';
                setReady();
                return;
            }
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 1.02;
            utterance.pitch = 1;
            utterance.onstart = () => {
                sendEvent({ type: 'tts.started' });
                updatePhase('ai_speaking');
                setBusy('Question playing', 'Interviewer is speaking.');
                answerStatus.textContent = 'Waiting for the question to finish.';
            };
            utterance.onend = () => {
                if (remember) localStorage.setItem(spokenKeyFor(text), '1');
                sendEvent({ type: 'tts.ended' });
                updatePhase('candidate_turn');
                setReady();
            };
            utterance.onerror = () => {
                statusText.textContent = 'Could not play the question aloud.';
                setReady();
            };
            window.speechSynthesis.speak(utterance);
        }

        function connectSocket() {
            try {
                socket = new WebSocket(websocketUrl);
                socket.onopen = () => {
                    syncStatus.textContent = 'Live sync connected';
                    sendEvent({ type: 'client.ready' });
                };
                socket.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    if (data.session) syncFromSession(data.session);
                    if (data.type === 'state.updated') {
                        if (data.session?.phase === 'thinking') {
                            statusText.textContent = 'Analyzing the candidate answer.';
                            answerStatus.textContent = 'Answer submitted for analysis.';
                        }
                    } else if (data.type === 'question.ready') {
                        const nextQuestion = data.next_question || data.session?.last_question || '';
                        if (nextQuestion) setQuestion(nextQuestion);
                        statusText.textContent = 'Next question is ready. Syncing transcript and audio.';
                        answerStatus.textContent = 'Transcript updated.';
                        window.speechSynthesis?.cancel();
                        window.setTimeout(() => requestPageSync('active', nextQuestion), 120);
                    } else if (data.type === 'score.ready') {
                        requestPageSync('score');
                    } else if (data.type === 'error') {
                        isSubmitting = false;
                        activeAnswerId = '';
                        statusText.textContent = data.detail || 'Interview event failed.';
                        answerStatus.textContent = 'Try again or use the typed answer fallback below.';
                        setReady();
                    }
                };
                socket.onclose = () => {
                    socket = null;
                    syncStatus.textContent = 'REST fallback active';
                };
            } catch (error) {
                socket = null;
                syncStatus.textContent = 'REST fallback active';
            }
        }

        function startRecording() {
            if (!recognizer || btn.disabled || isSubmitting) return;
            clearAutoSubmitTimer();
            finalTranscript = '';
            interimTranscript = '';
            activeAnswerId = '';
            answerBox.value = '';
            renderTranscript(latestHistory);
            window.speechSynthesis?.cancel();
            try {
                recognizer.start();
                isRecording = true;
                sendEvent({ type: 'recording.started' });
                updatePhase('candidate_speaking');
                setRecording();
            } catch (error) {
                statusText.textContent = 'Microphone is already active. Stop and try again.';
            }
        }

        function stopAndSubmit() {
            if (isSubmitting) return;
            const text = currentCandidateText();
            if (isRecording && recognizer) {
                try { recognizer.stop(); } catch (error) {}
            }
            if (text) submitAnswer(text);
            else setReady();
        }

        setQuestion(currentPrompt);
        updatePhase(currentPhase);
        renderTranscript(latestHistory);
        connectSocket();
        replayBtn.addEventListener('click', () => speak(currentPrompt, false));
        stopBtn.addEventListener('click', stopAndSubmit);

        if (!SpeechAPI) {
            statusText.textContent = 'Voice recognition needs Chrome or Edge. Use the typed answer box below.';
            btn.disabled = true;
            btn.textContent = 'Voice unavailable';
            answerStatus.textContent = 'Typed fallback is available below.';
        } else {
            recognizer = new SpeechAPI();
            recognizer.continuous = true;
            recognizer.interimResults = true;
            recognizer.lang = 'en-US';

            btn.addEventListener('click', startRecording);

            recognizer.onresult = (event) => {
                const finalParts = [];
                const interimParts = [];
                for (let i = 0; i < event.results.length; i++) {
                    const part = event.results[i][0].transcript;
                    if (event.results[i].isFinal) finalParts.push(part);
                    else interimParts.push(part);
                }
                finalTranscript = normalizeTranscript(finalParts.join(' '));
                interimTranscript = normalizeTranscript(interimParts.join(' '));
                renderCandidateText();
                sendEvent({ type: 'candidate.speaking' });
                if (finalTranscript) scheduleAutoSubmit();
            };

            recognizer.onspeechend = scheduleAutoSubmit;
            recognizer.onsoundend = scheduleAutoSubmit;

            recognizer.onerror = (event) => {
                clearAutoSubmitTimer();
                isRecording = false;
                stopBtn.disabled = true;
                if (event.error === 'no-speech') {
                    statusText.textContent = 'No speech detected. Try again or type the answer below.';
                } else {
                    statusText.textContent = 'Could not capture audio. Try again or type the answer below.';
                }
                setReady();
            };

            recognizer.onend = () => {
                isRecording = false;
                stopBtn.disabled = true;
                clearAutoSubmitTimer();
                if (isSubmitting) return;
                const text = currentCandidateText();
                if (text) submitAnswer(text);
                else setReady();
            };
        }

        if (localStorage.getItem(spokenKeyFor(currentPrompt)) === '1') setReady();
        else speak(currentPrompt);
    </script>
    """
    replacements = {
        "__QUESTION_TEXT__": json.dumps(question_text),
        "__TURN_INDEX__": json.dumps(turn_index),
        "__PHASE__": json.dumps(phase),
        "__CHAT_HISTORY__": json.dumps(chat_history),
        "__BACKEND_URL__": json.dumps(BACKEND_URL),
        "__WEBSOCKET_URL__": json.dumps(WEBSOCKET_URL),
        "__SESSION_ID__": json.dumps(session_id),
    }
    for placeholder, value in replacements.items():
        voice_html = voice_html.replace(placeholder, value)
    components.html(voice_html, height=430)


def submit_typed_answer(session_id: str, answer: str) -> None:
    if not answer.strip():
        st.warning("Type an answer before submitting.")
        return
    with st.spinner("Generating next question..."):
        response = backend_request("POST", f"/sessions/{session_id}/answer", {"answer": answer.strip()})
    st.session_state.backend_state = response
    st.session_state.chat_history = response.get("chat_history", [])
    st.session_state.last_ai_question = response.get("last_question", response.get("next_question", ""))
    st.session_state.typed_answer = ""
    set_session_route(session_id, "active")
    st.rerun()


def render_active() -> None:
    render_header(
        "Live technical interview",
        "The interviewer asks one focused question at a time and adapts from the candidate's previous answer.",
    )

    session_id = st.session_state.backend_session_id
    if not session_id:
        st.error("No active session. Start a new interview.")
        return

    try:
        state = load_backend_state(session_id)
    except Exception as exc:
        logger.exception("state fetch failed")
        st.error(str(exc))
        return

    st.session_state.backend_state = state
    st.session_state.chat_history = state.get("chat_history", [])
    st.session_state.last_ai_question = state.get("last_question", st.session_state.last_ai_question)

    left, right = st.columns([1.3, 0.7])
    with left:
        st.markdown("<div class='section-label'>Interview console</div>", unsafe_allow_html=True)
        render_voice_component(session_id, st.session_state.last_ai_question, state)

        with st.form("typed_answer_form", clear_on_submit=True):
            typed_answer = st.text_area("Typed answer fallback", height=110, placeholder="Use this if browser voice recognition is unavailable.")
            submitted = st.form_submit_button("Submit typed answer", type="primary", use_container_width=True)
            if submitted:
                submit_typed_answer(session_id, typed_answer)

    with right:
        with st.container(border=True):
            st.markdown("<div class='section-label'>Session controls</div>", unsafe_allow_html=True)
            st.caption(f"Session {session_id[:8]}")
            phase_label = state.get("phase", "unknown").replace("_", " ").title()
            turn_index = state.get("turn_index", 0)
            st.write(f"State: {phase_label}")
            st.caption(f"Turn {turn_index}")
            last_answer = state.get("orchestration", {}).get("last_candidate_answer", "")
            if last_answer:
                st.markdown("<div class='section-label' style='margin-top: 14px;'>Last answer</div>", unsafe_allow_html=True)
                st.caption(last_answer[:260])
            if st.button("End interview and score", type="primary", use_container_width=True):
                try:
                    response = backend_request("POST", f"/sessions/{session_id}/score", {})
                except Exception as exc:
                    logger.exception("score failed")
                    st.error(str(exc))
                    return
                st.session_state.scorecard = response.get("scorecard")
                st.session_state.backend_state = response
                st.session_state.stage = "score"
                set_session_route(session_id, "score")
                st.rerun()
            if st.button("Reset", use_container_width=True):
                reset_session()
                st.rerun()

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("<div class='section-label'>Transcript</div>", unsafe_allow_html=True)
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])


def render_score() -> None:
    render_header(
        "Technical hiring scorecard",
        "Scores are based on the job description, resume evidence, and the interview transcript.",
    )

    scorecard = st.session_state.scorecard or st.session_state.backend_state.get("scorecard")
    if not scorecard:
        session_id = st.session_state.backend_session_id
        if not session_id:
            st.error("No scorecard is available.")
            return
        response = backend_request("POST", f"/sessions/{session_id}/score", {})
        scorecard = response.get("scorecard")
        st.session_state.scorecard = scorecard
        set_session_route(session_id, "score")

    verdict = scorecard.get("hiring_decision", "NO HIRE")
    verdict_color = "#15803d" if verdict == "HIRE" else "#b91c1c"

    col1, col2, col3 = st.columns(3)
    metrics = [
        ("Hiring verdict", verdict, verdict_color),
        ("Overall fit", f"{scorecard.get('overall_match_score', 0)}%", "#2563eb"),
        ("Confidence", scorecard.get("confidence_level", "Low"), "#111827"),
    ]
    for column, (label, value, color) in zip([col1, col2, col3], metrics):
        with column:
            st.markdown(
                f"<div class='score-card'><div class='section-label'>{label}</div><div class='metric-value' style='color:{color}'>{html.escape(str(value))}</div></div>",
                unsafe_allow_html=True,
            )

    left, right = st.columns([1.2, 0.8])
    with left:
        with st.container(border=True):
            st.markdown("<div class='section-label'>Summary</div>", unsafe_allow_html=True)
            st.write(scorecard.get("summary", "No summary generated."))
            recommendation = scorecard.get("recommendation")
            if recommendation:
                st.caption(recommendation)
    with right:
        with st.container(border=True):
            st.markdown("<div class='section-label'>Strengths and gaps</div>", unsafe_allow_html=True)
            strengths = scorecard.get("strengths") or ["Not enough strong evidence"]
            gaps = scorecard.get("gaps") or ["No major gap detected"]
            st.write("Strengths: " + ", ".join(strengths))
            st.write("Gaps: " + ", ".join(gaps))

    with st.container(border=True):
        st.markdown("<div class='section-label'>Skill matrix</div>", unsafe_allow_html=True)
        for skill, analysis in (scorecard.get("skills_matrix") or {}).items():
            st.markdown(
                f"""
                <div class="skill-row">
                    <div class="skill-header">
                        <div class="skill-name">{html.escape(skill)}</div>
                        <div class="skill-score">{int(analysis.get("percentage", 0))}%</div>
                    </div>
                    <div class="muted">{html.escape(analysis.get("justification", ""))}</div>
                    <div class="muted">{html.escape(analysis.get("gap", ""))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.button("Start new assessment", type="primary", use_container_width=True):
        reset_session()
        st.rerun()


init_state()
apply_styles()

if not ensure_backend():
    st.error(f"Could not start the backend on {BACKEND_URL}. Check whether the port is already in use.")
    st.stop()

if st.session_state.stage == "setup":
    render_setup()
elif st.session_state.stage == "active":
    render_active()
elif st.session_state.stage == "score":
    render_score()
