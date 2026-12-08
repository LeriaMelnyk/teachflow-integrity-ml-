from fastapi import FastAPI, HTTPException

from . import math_check
from .analysis import analyze
from .schemas import AnalyzeRequest, IntegrityReport, MathCheckRequest, MathCheckResponse

app = FastAPI(title="TeachFlow IntegrityService", version="1.0")

_REPORTS: dict[str, IntegrityReport] = {}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/math/check", response_model=MathCheckResponse)
def math_check_endpoint(req: MathCheckRequest):
    return math_check.check(req.expected, req.answer)


@app.post("/integrity/analyze", response_model=IntegrityReport)
def analyze_endpoint(req: AnalyzeRequest):
    if not req.attempts:
        raise HTTPException(400, "Немає спроб для аналізу")
    report = analyze(req)
    _REPORTS[req.quiz_id] = report
    return report


@app.get("/integrity/reports/{quiz_id}", response_model=IntegrityReport)
def get_report(quiz_id: str):
    if quiz_id not in _REPORTS:
        raise HTTPException(404, "Звіт ще не сформовано")
    return _REPORTS[quiz_id]
