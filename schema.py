from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SkillAnalysis(BaseModel):
    percentage: int = Field(ge=0, le=100, description="Proficiency match from 0 to 100 based on evidence.")
    justification: str = Field(description="Short breakdown explaining why the score was chosen.")
    evidence: List[str] = Field(default_factory=list, description="Concrete evidence used for the score.")
    gap: str = Field(default="", description="Main technical gap for this skill, if any.")


class Scorecard(BaseModel):
    skills_matrix: Dict[str, SkillAnalysis] = Field(description="Mapping of role-relevant skills to analysis.")
    confidence_level: str = Field(description="Calculated confidence: Low, Medium, or High.")
    hiring_decision: str = Field(description="Explicit final verdict: HIRE or NO HIRE.")
    summary: str = Field(description="Concise executive summary highlighting strengths and key gaps.")
    overall_match_score: int = Field(default=0, ge=0, le=100, description="Overall fit score from 0 to 100.")
    strengths: List[str] = Field(default_factory=list, description="Top strengths observed in the interview.")
    gaps: List[str] = Field(default_factory=list, description="Primary gaps observed in the interview.")
    recommendation: Optional[str] = Field(default=None, description="Short hiring recommendation rationale.")