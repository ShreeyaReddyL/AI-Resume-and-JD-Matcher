"""TF-IDF scoring and job-description keyword comparison."""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class MatchResult:
    """Comparison results for one resume and one job description."""

    score: int
    matched_keywords: list[str]
    missing_keywords: list[str]


def score_resume(
    resume_text: str,
    job_description: str,
    *,
    keyword_limit: int = 15,
) -> MatchResult:
    """Compare resume and job description using TF-IDF cosine similarity.

    The score reflects similarity between the full texts. Keyword lists contain
    up to keyword_limit useful terms weighted by their importance in the JD.
    """
    resume = _normalize_input(resume_text, "Resume")
    job = _normalize_input(job_description, "Job description")
    if keyword_limit < 0:
        raise ValueError("keyword_limit cannot be negative.")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+#.]{1,}\b",
    )
    try:
        vectors = vectorizer.fit_transform([resume, job])
    except ValueError as exc:
        raise ValueError("Resume and job description contain no usable keywords.") from exc

    similarity = float(cosine_similarity(vectors[0], vectors[1])[0, 0])
    score = round(max(0.0, min(1.0, similarity)) * 100)
    if keyword_limit == 0:
        return MatchResult(score, [], [])

    feature_names = vectorizer.get_feature_names_out()
    resume_vector = vectors[0].toarray()[0]
    job_vector = vectors[1].toarray()[0]
    job_terms = [
        (feature_names[index], float(weight))
        for index, weight in enumerate(job_vector)
        if weight > 0
    ]
    job_terms.sort(key=lambda item: (-item[1], item[0]))

    matched: list[str] = []
    missing: list[str] = []
    for term, _ in job_terms:
        target = matched if resume_vector[vectorizer.vocabulary_[term]] > 0 else missing
        if len(target) < keyword_limit:
            target.append(term)

    return MatchResult(score, matched, missing)


def _normalize_input(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} text cannot be empty.")
    return " ".join(value.split())
