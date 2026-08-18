from __future__ import annotations

import copy
import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import ServerConnection, serve

from src.interviewer import InterviewSession
from src.logging_utils import configure_logging, get_logger
from src.orchestrator import InterviewOrchestrator

configure_logging()
logger = get_logger(__name__)


@dataclass
class InterviewRecord:
    session_id: str
    interviewer: InterviewSession
    orchestrator: InterviewOrchestrator
    stage: str = "active"
    last_question: str = ""
    scorecard: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> Dict[str, Any]:
        orchestration = self.orchestrator.snapshot()
        return {
            "session_id": self.session_id,
            "stage": self.stage,
            "phase": orchestration["phase"],
            "turn_index": orchestration["turn_index"],
            "last_question": orchestration["last_question"] or self.last_question,
            "chat_history": copy.deepcopy(self.interviewer.full_transcript),
            "scorecard": self.scorecard,
            "error": orchestration["error"] or self.error,
            "orchestration": orchestration,
            "metadata": copy.deepcopy(self.metadata),
        }


SESSIONS: Dict[str, InterviewRecord] = {}
LOCK = threading.Lock()
SERVER: Optional[ThreadingHTTPServer] = None
WS_SERVER = None
WS_PORT = int(os.getenv("AI_INTERVIEWER_WS_PORT", "8002"))


def record_snapshot(session_id: str) -> Optional[Dict[str, Any]]:
    with LOCK:
        record = SESSIONS.get(session_id)
        return record.snapshot() if record else None


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: Dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.end_headers()
    handler.wfile.write(body)


class InterviewBackendHandler(BaseHTTPRequestHandler):
    server_version = "TalentSonicBackend/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            _json_response(self, 200, {"status": "ok"})
            return

        if parsed.path.startswith("/sessions/"):
            session_id = parsed.path.rsplit("/", 1)[-1]
            with LOCK:
                record = SESSIONS.get(session_id)
            if not record:
                _json_response(self, 404, {"detail": "Session not found"})
                return
            _json_response(self, 200, record.snapshot())
            return

        _json_response(self, 404, {"detail": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(content_length) if content_length else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            _json_response(self, 400, {"detail": "Invalid JSON"})
            return

        if parsed.path == "/sessions":
            self._create_session(payload)
            return

        if parsed.path.startswith("/sessions/"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) != 3:
                _json_response(self, 404, {"detail": "Not found"})
                return

            session_id = parts[1]
            action = parts[2]
            if action == "answer":
                self._submit_answer(session_id, payload)
                return
            if action == "score":
                self._score_session(session_id)
                return

        _json_response(self, 404, {"detail": "Not found"})

    def _create_session(self, payload: Dict[str, Any]) -> None:
        required = ["jd_text", "resume_text", "company_name", "job_title"]
        missing = [field for field in required if not str(payload.get(field, "")).strip()]
        if missing:
            _json_response(self, 400, {"detail": f"Missing fields: {', '.join(missing)}"})
            return

        session_id = uuid.uuid4().hex
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY") or "dummy"
        logger.info(
            "creating interview session | session_id=%s | company=%s | role=%s",
            session_id,
            payload["company_name"],
            payload["job_title"],
        )
        interviewer = InterviewSession(
            payload["jd_text"],
            payload["resume_text"],
            payload["company_name"],
            payload["job_title"],
            api_key,
        )
        record = InterviewRecord(
            session_id=session_id,
            interviewer=interviewer,
            orchestrator=InterviewOrchestrator(session_id=session_id),
            metadata={
                "company_name": payload["company_name"],
                "job_title": payload["job_title"],
            },
        )

        try:
            first_question = interviewer.process_turn()
            record.last_question = first_question
            record.orchestrator.question_ready(first_question)
            record.interviewer = interviewer
            logger.info("session primed | session_id=%s | first_question=%s", session_id, first_question[:120])
        except Exception:
            logger.exception("failed to prime session | session_id=%s", session_id)
            record.error = "Failed to generate the first question."
            _json_response(self, 500, {"detail": record.error})
            return

        with LOCK:
            SESSIONS[session_id] = record

        _json_response(self, 200, {"session_id": session_id, "first_question": first_question, **record.snapshot()})

    def _submit_answer(self, session_id: str, payload: Dict[str, Any]) -> None:
        answer = str(payload.get("answer", "")).strip()
        answer_id = str(payload.get("answer_id", "")).strip()
        if not answer:
            _json_response(self, 400, {"detail": "Answer is required"})
            return

        with LOCK:
            record = SESSIONS.get(session_id)
        if not record:
            _json_response(self, 404, {"detail": "Session not found"})
            return

        logger.info("answer received | session_id=%s | chars=%s", session_id, len(answer))
        try:
            next_question = _process_candidate_answer(record, answer, answer_id)
            logger.info("next question generated | session_id=%s | preview=%s", session_id, next_question[:120])
            _json_response(self, 200, {"next_question": next_question, **record.snapshot()})
        except Exception:
            logger.exception("failed to process answer | session_id=%s", session_id)
            record.error = "Failed to generate the next question."
            record.orchestrator.fail(record.error)
            with LOCK:
                SESSIONS[session_id] = record
            _json_response(self, 500, {"detail": record.error, **record.snapshot()})

    def _score_session(self, session_id: str) -> None:
        with LOCK:
            record = SESSIONS.get(session_id)
        if not record:
            _json_response(self, 404, {"detail": "Session not found"})
            return

        logger.info("score requested | session_id=%s", session_id)
        try:
            record.orchestrator.scoring()
            with LOCK:
                SESSIONS[session_id] = record
            scorecard = record.interviewer.compile_final_scorecard()
            record.scorecard = scorecard.model_dump()
            record.stage = "score"
            record.orchestrator.complete()
            with LOCK:
                SESSIONS[session_id] = record
            logger.info(
                "scorecard ready | session_id=%s | verdict=%s | overall=%s",
                session_id,
                scorecard.hiring_decision,
                scorecard.overall_match_score,
            )
            _json_response(self, 200, {"scorecard": record.scorecard, **record.snapshot()})
        except Exception:
            logger.exception("failed to generate scorecard | session_id=%s", session_id)
            record.orchestrator.fail("Failed to generate scorecard")
            with LOCK:
                SESSIONS[session_id] = record
            _json_response(self, 500, {"detail": "Failed to generate scorecard", **record.snapshot()})


def _ws_response(event_type: str, record: Optional[InterviewRecord] = None, **extra: Any) -> str:
    payload: Dict[str, Any] = {"type": event_type, **extra}
    if record is not None:
        payload["session"] = record.snapshot()
    return json.dumps(payload)


def _get_record(session_id: str) -> Optional[InterviewRecord]:
    with LOCK:
        return SESSIONS.get(session_id)


def _store_record(record: InterviewRecord) -> None:
    with LOCK:
        SESSIONS[record.session_id] = record


def _process_candidate_answer(
    record: InterviewRecord,
    answer: str,
    answer_id: str = "",
    mark_thinking: bool = True,
) -> str:
    processed_ids = record.metadata.setdefault("processed_answer_ids", {})
    if answer_id and answer_id in processed_ids:
        next_question = str(processed_ids[answer_id].get("next_question") or record.last_question)
        logger.info(
            "duplicate answer ignored | session_id=%s | answer_id=%s",
            record.session_id,
            answer_id,
        )
        return next_question

    if mark_thinking:
        record.orchestrator.thinking(answer)
        _store_record(record)
    next_question = record.interviewer.process_turn(answer)
    record.last_question = next_question
    record.orchestrator.question_ready(next_question)
    if answer_id:
        processed_ids[answer_id] = {
            "next_question": next_question,
            "turn_index": record.orchestrator.turn_index,
        }
        while len(processed_ids) > 30:
            processed_ids.pop(next(iter(processed_ids)))
    _store_record(record)
    return next_question


def _handle_candidate_answer(record: InterviewRecord, answer: str) -> None:
    _process_candidate_answer(record, answer)


def _handle_score_request(record: InterviewRecord) -> None:
    record.orchestrator.scoring()
    _store_record(record)
    scorecard = record.interviewer.compile_final_scorecard()
    record.scorecard = scorecard.model_dump()
    record.stage = "score"
    record.orchestrator.complete()
    _store_record(record)


def handle_ws_client(websocket: ServerConnection) -> None:
    session_id = ""
    try:
        for raw_message in websocket:
            try:
                payload = json.loads(raw_message if isinstance(raw_message, str) else raw_message.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                websocket.send(_ws_response("error", detail="Invalid JSON message"))
                continue

            event_type = str(payload.get("type", "")).strip()
            session_id = str(payload.get("session_id") or session_id).strip()
            if not session_id:
                websocket.send(_ws_response("error", detail="session_id is required"))
                continue

            record = _get_record(session_id)
            if record is None:
                websocket.send(_ws_response("error", detail="Session not found", session_id=session_id))
                continue

            try:
                if event_type == "client.ready":
                    websocket.send(_ws_response("session.snapshot", record))
                elif event_type == "tts.started":
                    record.orchestrator.ai_speaking()
                    _store_record(record)
                    websocket.send(_ws_response("state.updated", record))
                elif event_type == "tts.ended":
                    record.orchestrator.candidate_turn()
                    _store_record(record)
                    websocket.send(_ws_response("state.updated", record))
                elif event_type in {"candidate.speaking", "recording.started"}:
                    record.orchestrator.candidate_speaking()
                    _store_record(record)
                    websocket.send(_ws_response("state.updated", record))
                elif event_type == "candidate.answer":
                    answer = str(payload.get("answer", "")).strip()
                    answer_id = str(payload.get("answer_id", "")).strip()
                    if not answer:
                        websocket.send(_ws_response("error", record, detail="Answer is required"))
                        continue
                    if answer_id and answer_id in record.metadata.get("processed_answer_ids", {}):
                        next_question = _process_candidate_answer(record, answer, answer_id)
                    else:
                        record.orchestrator.thinking(answer)
                        _store_record(record)
                        websocket.send(_ws_response("state.updated", record))
                        next_question = _process_candidate_answer(record, answer, answer_id, mark_thinking=False)
                    websocket.send(_ws_response("question.ready", record, next_question=next_question))
                elif event_type == "score.requested":
                    record.orchestrator.scoring()
                    _store_record(record)
                    websocket.send(_ws_response("state.updated", record))
                    scorecard = record.interviewer.compile_final_scorecard()
                    record.scorecard = scorecard.model_dump()
                    record.stage = "score"
                    record.orchestrator.complete()
                    _store_record(record)
                    websocket.send(_ws_response("score.ready", record, scorecard=record.scorecard))
                else:
                    websocket.send(_ws_response("error", record, detail=f"Unknown event type: {event_type}"))
            except Exception as exc:
                logger.exception("websocket event failed | session_id=%s | event=%s", session_id, event_type)
                record.error = str(exc)
                record.orchestrator.fail("Interview event failed.")
                _store_record(record)
                websocket.send(_ws_response("error", record, detail=record.error))
    except ConnectionClosed:
        logger.info("websocket closed | session_id=%s", session_id or "unknown")


def run_websocket_server(port: Optional[int] = None) -> None:
    global WS_SERVER
    selected_port = WS_PORT if port is None else port
    try:
        with serve(handle_ws_client, "127.0.0.1", selected_port) as server:
            WS_SERVER = server
            logger.info("websocket gateway listening on ws://127.0.0.1:%s", selected_port)
            server.serve_forever()
    except OSError as exc:
        logger.warning("websocket gateway unavailable on port %s: %s", selected_port, exc)
    finally:
        WS_SERVER = None


def start_websocket_thread(port: Optional[int] = None) -> threading.Thread:
    selected_port = WS_PORT if port is None else port
    thread = threading.Thread(target=run_websocket_server, kwargs={"port": selected_port}, daemon=True)
    thread.start()
    return thread


def create_server(port: Optional[int] = None) -> ThreadingHTTPServer:
    selected_port = int(os.getenv("AI_INTERVIEWER_BACKEND_PORT", "8001")) if port is None else port
    return ThreadingHTTPServer(("127.0.0.1", selected_port), InterviewBackendHandler)


def run_server(port: Optional[int] = None) -> None:
    global SERVER
    selected_port = int(os.getenv("AI_INTERVIEWER_BACKEND_PORT", "8001")) if port is None else port
    start_websocket_thread()
    server = create_server(selected_port)
    SERVER = server
    logger.info("backend server listening on http://127.0.0.1:%s", selected_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("backend server stopped")
    finally:
        server.server_close()
        SERVER = None


def main() -> None:
    run_server()


if __name__ == "__main__":
    main()
