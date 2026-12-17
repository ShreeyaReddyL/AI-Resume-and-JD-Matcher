"""FastAPI application entry point for ResumeMatch AI."""

from fastapi import FastAPI

from .api import router

app = FastAPI(
    title="ResumeMatch AI",
    description="Compare a resume with a job description and get actionable feedback.",
    version="0.1.0",
)
app.include_router(router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "ok"}
