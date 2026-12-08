from __future__ import annotations

import random
import re

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, standard_transformations)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_ALLOWED = {name: getattr(sp, name) for name in
            ["sin", "cos", "tan", "cot", "asin", "acos", "atan", "exp", "log", "ln", "sqrt",
             "Abs", "pi", "E", "factorial"]}
_ALLOWED["e"] = sp.E
_SAFE = re.compile(r"[0-9A-Za-z_+\-*/^().!\s]*")


def _clean(s: str) -> str:
    s = s.strip().replace("−", "-").replace("·", "*").replace("×", "*").replace("÷", "/")
    s = s.replace("√", "sqrt").replace("π", "pi").replace(",", ".")
    if len(s) > 300:
        raise ValueError("вираз задовгий")
    if not _SAFE.fullmatch(s) or "__" in s:
        raise ValueError("недопустимі символи у виразі")
    return s


def parse(s: str) -> sp.Expr:
    return parse_expr(_clean(s), local_dict=dict(_ALLOWED), transformations=_TRANSFORMS, evaluate=True)


def _numeric_equal(a: sp.Expr, b: sp.Expr, trials: int = 12, tol: float = 1e-8) -> bool:
    syms = sorted(a.free_symbols | b.free_symbols, key=str)
    fa, fb = sp.lambdify(syms, a, "math"), sp.lambdify(syms, b, "math")
    rnd = random.Random(42)
    ok = 0
    for _ in range(trials * 3):
        vals = [rnd.uniform(0.3, 3.0) for _ in syms]
        try:
            va, vb = complex(fa(*vals)), complex(fb(*vals))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            continue
        if abs(va - vb) > tol * max(1.0, abs(va), abs(vb)):
            return False
        ok += 1
        if ok >= trials:
            return True
    return False


def check(expected: str, answer: str) -> dict:
    try:
        e, a = parse(expected), parse(answer)
    except Exception as ex:
        return {"equivalent": False, "method": "parse_error", "error": str(ex)}
    out = {"expected_normalized": str(e), "answer_normalized": str(a)}
    try:
        if sp.simplify(e - a) == 0:
            return {"equivalent": True, "method": "symbolic", **out}
    except Exception:
        pass
    return {"equivalent": _numeric_equal(e, a), "method": "numeric", **out}
