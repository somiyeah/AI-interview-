from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from groq import Groq

from src.parser import extract_sentences, extract_skill_mentions, limit_text, top_skills
from src.logging_utils import get_logger
from src.schema import Scorecard, SkillAnalysis


logger = get_logger(__name__)


@dataclass
class InterviewProfile:
    skills: List[str]
    mentions: Dict[str, int]
    highlights: List[str]


@dataclass
class SkillSignal:
    skill: str
    asked: int = 0
    evidence: List[str] = field(default_factory=list)
    concern: str = ""


def _dedupe_preserve_order(values: List[str]) -> List[str]:
    seen = set()
    ordered = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _safe_json_loads(payload: str) -> dict:
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", payload, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


class InterviewSession:
    def __init__(self, jd_text: str, resume_text: str, company_name: str, job_title: str, api_key: str):
        self.client = Groq(api_key=api_key)
        self.model_name = "llama-3.1-8b-instant"

        self.company = company_name.strip()
        self.job_title = job_title.strip()
        self.jd_text = limit_text(jd_text)
        self.resume_text = limit_text(resume_text)
        self.context = (
            f"Company Hiring: {self.company}\n"
            f"Target Job Role: {self.job_title}\n\n"
            f"Job Description:\n{self.jd_text}\n\n"
            f"Candidate Resume:\n{self.resume_text}"
        )
        self.full_transcript: List[dict] = []
        self.sliding_history: List[dict] = []
        self.job_profile = InterviewProfile(
            skills=_dedupe_preserve_order(top_skills(self.jd_text, limit=10)),
            mentions=extract_skill_mentions(self.jd_text),
            highlights=extract_sentences(self.jd_text, limit=5),
        )
        self.candidate_profile = InterviewProfile(
            skills=_dedupe_preserve_order(top_skills(self.resume_text, limit=10)),
            mentions=extract_skill_mentions(self.resume_text),
            highlights=extract_sentences(self.resume_text, limit=5),
        )
        self.skill_cursor = 0
        self.turn_count = 0
        self.skill_signals: Dict[str, SkillSignal] = {
            skill: SkillSignal(skill=skill)
            for skill in _dedupe_preserve_order(self.job_profile.skills + self.candidate_profile.skills)
        }
        self.remote_enabled = bool(api_key and api_key != "dummy")

        self.system_instruction = (
            f"You are a calm, professional technical interviewer for {self.company} hiring a {self.job_title}.\n"
            "Ask exactly one question at a time. Keep each response short, specific, and conversational.\n"
            "Use the job description and resume to choose the next most important skill to probe.\n"
            "Adapt to the candidate's last answer. If the answer is shallow, ask for implementation detail. "
            "If it is strong, move to a related tradeoff or harder scenario.\n"
            "Never mention scoring, phases, or hidden analysis."
        )

        logger.info(
            "InterviewSession initialized | company=%s | role=%s | jd_skills=%s | resume_skills=%s",
            self.company,
            self.job_title,
            ",".join(self.job_profile.skills[:6]) or "none",
            ",".join(self.candidate_profile.skills[:6]) or "none",
        )

    def _next_focus_skill(self) -> str:
        ordered_skills = self.job_profile.skills or self.candidate_profile.skills
        if not ordered_skills:
            return "core technical fundamentals"

        for _ in range(len(ordered_skills)):
            skill = ordered_skills[self.skill_cursor % len(ordered_skills)]
            self.skill_cursor += 1
            signal = self.skill_signals.setdefault(skill, SkillSignal(skill=skill))
            if signal.asked == 0:
                return skill

        return min(
            (self.skill_signals.setdefault(skill, SkillSignal(skill=skill)) for skill in ordered_skills),
            key=lambda item: item.asked,
        ).skill

    def _record_candidate_signal(self, candidate_answer: str) -> None:
        answer_lower = candidate_answer.lower()
        for skill in self.skill_signals:
            if skill.lower() in answer_lower:
                self.skill_signals[skill].evidence.append(candidate_answer[:220])

    def _build_prompt(self, candidate_answer: Optional[str], focus_skill: str) -> str:
        recent_lines = "\n".join(
            f"{item['role'].upper()}: {item['content']}" for item in self.sliding_history[-4:]
        )
        answer_context = (
            f"Candidate answer:\n{candidate_answer}"
            if candidate_answer
            else "Opening turn: greet briefly in one sentence, then ask for a 20-second overview of the candidate's background."
        )

        return (
            f"JOB CONTEXT:\n{self.context}\n\n"
            f"JD SIGNALS: {', '.join(self.job_profile.skills[:6]) or 'general technical depth'}\n"
            f"RESUME SIGNALS: {', '.join(self.candidate_profile.skills[:6]) or 'limited direct skill mentions'}\n"
            f"FOCUS SKILL: {focus_skill}\n"
            f"QUESTION NUMBER: {self.turn_count + 1}\n"
            f"RECENT TRANSCRIPT:\n{recent_lines or 'No prior turns.'}\n\n"
            f"{answer_context}\n\n"
            "Return one concise interviewer question only. Prefer a concrete example, implementation detail, debugging scenario, or tradeoff. "
            "Do not repeat a previous question."
        )

    def _fallback_question(self, focus_skill: str, candidate_answer: Optional[str]) -> str:
        if not candidate_answer:
            return f"Hi, I'm Rohan from {self.company}. Give me a quick 20-second overview of your background."

        weak_skill = focus_skill or "this area"
        templates = [
            f"Tell me about a project where you used {weak_skill} and what you personally built.",
            f"What tradeoffs did you make when working with {weak_skill}?",
            f"Walk me through one technical decision you made around {weak_skill} and why.",
        ]
        return templates[self.skill_cursor % len(templates)]

    def process_turn(self, candidate_answer: str = None) -> str:
        messages = [{"role": "system", "content": self.system_instruction}]

        if candidate_answer is None and not self.full_transcript:
            ai_reply = f"Hi, I'm your interviewer for {self.company}. Give me a quick 20-second overview of your background."
            model_turn = {"role": "assistant", "content": ai_reply}
            self.full_transcript.append(model_turn)
            self.sliding_history.append(model_turn)
            self.turn_count += 1
            logger.info("opening question selected | reply_preview=%s", ai_reply[:120])
            return ai_reply

        focus_skill = self._next_focus_skill()
        self.skill_signals.setdefault(focus_skill, SkillSignal(skill=focus_skill)).asked += 1

        logger.info(
            "process_turn start | has_candidate_answer=%s | focus_skill=%s | transcript_turns=%s",
            bool(candidate_answer),
            focus_skill,
            len(self.full_transcript),
        )

        if candidate_answer:
            user_turn = {"role": "user", "content": candidate_answer.strip()}
            self.full_transcript.append(user_turn)
            self.sliding_history.append(user_turn)
            self._record_candidate_signal(candidate_answer.strip())
            logger.info("candidate answer appended | chars=%s", len(candidate_answer.strip()))

        prompt = self._build_prompt(candidate_answer, focus_skill)
        recent_history = self.sliding_history[-4:]
        if recent_history:
            messages.extend(recent_history)
        messages.append({"role": "user", "content": prompt})

        ai_reply = ""
        model_used = self.model_name if self.remote_enabled else "fallback"
        if self.remote_enabled:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=120,
                )
                ai_reply = (response.choices[0].message.content or "").strip()
                logger.info("model response received | model=%s | chars=%s", self.model_name, len(ai_reply))
            except Exception:
                logger.exception("model call failed in process_turn; switching this interview to local fallback mode")
                ai_reply = ""
                self.remote_enabled = False
                logger.warning("remote model disabled for remaining turns")
        else:
            logger.info("remote model skipped | using local fallback mode")

        if not ai_reply:
            ai_reply = self._fallback_question(focus_skill, candidate_answer)
            model_used = "fallback"
            logger.info("fallback question selected | focus_skill=%s", focus_skill)
        else:
            ai_reply = re.sub(r"\s+", " ", ai_reply)
            for header in ["Phase 1:", "Phase 2:", "Phase 3:", "Introduction:", "Opening:", "Interviewer:", "Rohan:"]:
                ai_reply = ai_reply.replace(header, "")
            ai_reply = ai_reply.strip('" ').strip()

        if candidate_answer is None and len(ai_reply) > 160:
            ai_reply = ai_reply[:157].rsplit(" ", 1)[0] + "..."

        model_turn = {"role": "assistant", "content": ai_reply}
        self.full_transcript.append(model_turn)
        self.sliding_history.append(model_turn)
        self.turn_count += 1
        logger.info(
            "process_turn complete | source=%s | reply_preview=%s",
            model_used,
            ai_reply[:120],
        )
        return ai_reply

    def _local_scorecard(self) -> Scorecard:
        transcript_text = " ".join(turn["content"] for turn in self.full_transcript)
        transcript_lower = transcript_text.lower()
        skills = self.job_profile.skills or self.candidate_profile.skills or ["Technical Fundamentals"]

        matrix: Dict[str, SkillAnalysis] = {}
        for skill in skills:
            jd_mentions = self.job_profile.mentions.get(skill, 0)
            resume_mentions = self.candidate_profile.mentions.get(skill, 0)
            transcript_mentions = len(re.findall(re.escape(skill.lower()), transcript_lower))
            score = min(100, 20 + jd_mentions * 12 + resume_mentions * 8 + transcript_mentions * 10)
            evidence = []
            if jd_mentions:
                evidence.append(f"JD prioritizes {skill}.")
            if resume_mentions:
                evidence.append(f"Resume mentions {skill}.")
            if transcript_mentions:
                evidence.append(f"Interview transcript references {skill}.")
            if not evidence:
                evidence.append(f"Limited explicit evidence for {skill}.")

            matrix[skill] = SkillAnalysis(
                percentage=score,
                justification=f"Based on JD emphasis, resume signals, and interview proof for {skill}.",
                evidence=evidence,
                gap="Needs stronger direct proof." if score < 55 else "",
            )

        overall = round(sum(item.percentage for item in matrix.values()) / len(matrix)) if matrix else 0
        strengths = [skill for skill, item in matrix.items() if item.percentage >= 70][:4]
        gaps = [skill for skill, item in matrix.items() if item.percentage < 55][:4]
        decision = "HIRE" if overall >= 68 and len(gaps) <= 1 else "NO HIRE"
        confidence = "High" if overall >= 75 else "Medium" if overall >= 55 else "Low"
        summary = (
            f"Overall fit is {overall}/100. Strongest areas are {', '.join(strengths) or 'limited'}; "
            f"main gaps are {', '.join(gaps) or 'none clearly detected'}."
        )

        return Scorecard(
            skills_matrix=matrix,
            confidence_level=confidence,
            hiring_decision=decision,
            summary=summary,
            overall_match_score=overall,
            strengths=strengths,
            gaps=gaps,
            recommendation="Proceed if these strengths are core to the role." if decision == "HIRE" else "Do not hire on current evidence.",
        )

    def compile_final_scorecard(self) -> Scorecard:
        transcript_str = ""
        for msg in self.full_transcript:
            role = "AI INTERVIEWER" if msg["role"] == "assistant" else "CANDIDATE"
            transcript_str += f"{role}: {msg['content']}\n"

        prompt = (
            f"Create a final technical hiring assessment for {self.company} hiring a {self.job_title}.\n"
            "Use the job description, candidate resume, and interview transcript. Be analytical, strict, and evidence-based.\n\n"
            f"JOB DESCRIPTION:\n{self.jd_text}\n\n"
            f"RESUME:\n{self.resume_text}\n\n"
            f"TRANSCRIPT:\n{transcript_str}\n\n"
            "Return JSON with skills_matrix, confidence_level, hiring_decision, summary, overall_match_score, strengths, gaps, and recommendation."
        )

        if not self.remote_enabled:
            logger.info("remote model skipped | using local fallback scorecard")
            return self._local_scorecard()

        try:
            logger.info(
                "compile_final_scorecard start | transcript_turns=%s | skill_count=%s",
                len(self.full_transcript),
                len(self.job_profile.skills or self.candidate_profile.skills or ["Technical Fundamentals"]),
            )
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            payload = _safe_json_loads(response.choices[0].message.content)
            scorecard = Scorecard.model_validate(payload)
            logger.info(
                "scorecard generated | verdict=%s | overall=%s | confidence=%s | skills=%s",
                scorecard.hiring_decision,
                scorecard.overall_match_score,
                scorecard.confidence_level,
                ",".join(scorecard.skills_matrix.keys()),
            )
            return scorecard
        except Exception:
            logger.exception("scorecard generation failed; using local fallback scorecard")
            return self._local_scorecard()
