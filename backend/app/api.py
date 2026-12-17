"""HTTP routes for resume and job-description analysis."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .llm import LLMConfigurationError, LLMServiceError, generate_feedback
from .parsing import ResumeParsingError, extract_resume_text
from .scoring import score_resume

router = APIRouter()
MAX_RESUME_BYTES = 5 * 1024 * 1024


class AnalysisResponse(BaseModel):
    """JSON payload returned by the analysis endpoint."""

    score: int
    matched_keywords: list[str]
    missing_keywords: list[str]
    fit_summary: str
    improvement_suggestions: list[str]
    interview_questions: list[str]


@router.post("/analyze", response_model=AnalysisResponse)
def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(...),
) -> AnalysisResponse:
    """Analyze one uploaded resume against a pasted job description."""
    content = resume.file.read(MAX_RESUME_BYTES + 1)
    if len(content) > MAX_RESUME_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Resume file is too large. The maximum upload size is 5 MB.",
        )

    try:
        resume_text = extract_resume_text(resume.filename or "", content)
    except ResumeParsingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        match = score_resume(resume_text, job_description)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        feedback = generate_feedback(resume_text, job_description)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return AnalysisResponse(
        score=match.score,
        matched_keywords=match.matched_keywords,
        missing_keywords=match.missing_keywords,
        fit_summary=feedback.fit_summary,
        improvement_suggestions=feedback.improvement_suggestions,
        interview_questions=feedback.interview_questions,
    )
