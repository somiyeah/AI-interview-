from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

import pdfplumber


TECH_SKILL_KEYWORDS: Dict[str, List[str]] = {
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3", "tailwind", "bootstrap", "sass", "scss"],
    "JavaScript": ["javascript", "js", "ecmascript", "dom"],
    "TypeScript": ["typescript", "ts"],
    "React": ["react", "next.js", "nextjs", "jsx"],
    "Python": ["python", "py"],
    "SQL": ["sql", "postgres", "mysql", "sqlite", "query"],
    "APIs": ["api", "rest", "graphql", "microservice"],
    "System Design": ["system design", "scalability", "architecture"],
    "Testing": ["testing", "pytest", "jest", "unit test", "integration test"],
    "Git": ["git", "github", "version control"],
    "Cloud": ["aws", "azure", "gcp", "cloud"],
}


def extract_text_from_pdf(pdf_file) -> str:
    if hasattr(pdf_file, "seek"):
        pdf_file.seek(0)

    pages: List[str] = []
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text() or ""
            extracted = extracted.strip()
            if extracted:
                pages.append(extracted)

    text = "\n\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def extract_skill_mentions(text: str) -> Dict[str, int]:
    normalized = normalize_text(text)
    counts = Counter()
    for skill, keywords in TECH_SKILL_KEYWORDS.items():
        for keyword in keywords:
            if keyword in normalized:
                counts[skill] += normalized.count(keyword)
    return dict(counts)


def top_skills(text: str, limit: int = 8) -> List[str]:
    mentions = extract_skill_mentions(text)
    ordered = sorted(mentions.items(), key=lambda item: (-item[1], item[0]))
    return [skill for skill, _ in ordered[:limit]]


def extract_sentences(text: str, limit: int = 8) -> List[str]:
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()][:limit]


def limit_text(text: str, max_chars: int = 12000) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned

    truncated = cleaned[:max_chars]
    if "\n" in truncated:
        truncated = truncated.rsplit("\n", 1)[0]
    return truncated.rstrip() + "\n\n[truncated]"