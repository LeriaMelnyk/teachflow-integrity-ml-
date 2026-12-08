from fastapi.testclient import TestClient

from app.main import app
from integrity_ml.synthetic import CohortConfig, generate_cohort

client = TestClient(app)


def test_math_equivalent():
    cases = [("(x-1)*(x+1)", "x^2 - 1", True),
             ("2x + 3", "3 + 2*x", True),
             ("sin(x)^2 + cos(x)^2", "1", True),
             ("1/2", "0,5", True),
             ("x^2 - 1", "x^2 + 1", False),
             ("(x+1)^2", "x^2 + 1", False)]
    for exp, ans, ok in cases:
        r = client.post("/math/check", json={"expected": exp, "answer": ans}).json()
        assert r["equivalent"] is ok, (exp, ans, r)


def test_math_parse_error():
    r = client.post("/math/check", json={"expected": "x+1", "answer": "x++*"}).json()
    assert r["method"] == "parse_error" and r["equivalent"] is False


def test_analyze_synthetic():
    c = generate_cohort(CohortConfig(seed=1, n_students=120))
    attempts = []
    for aid, g in c.answers.groupby("attempt_id"):
        attempts.append({"attempt_id": aid, "student_id": g.student_id.iloc[0],
                         "answers": [{**{k: r[k] for k in ["question_id", "answer", "is_correct", "time_ms",
                                                           "n_blur", "blur_ms", "n_paste"]},
                                      "question_type": "math"} for r in g.to_dict("records")]})
    r = client.post("/integrity/analyze", json={"quiz_id": "q1", "attempts": attempts})
    assert r.status_code == 200
    rep = r.json()
    assert rep["n_attempts"] == 120
    assert sum(a["flagged"] for a in rep["attempts"]) == 12
    assert client.get("/integrity/reports/q1").status_code == 200
