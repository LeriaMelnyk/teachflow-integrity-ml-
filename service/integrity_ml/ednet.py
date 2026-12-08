from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

_USER = re.compile(r"(?:^|/)u(\d+)\.csv$")
_L2I = {"a": 0, "b": 1, "c": 2, "d": 3}
MAX_TIME_MS = 300_000


def find_archives(folder: str | Path) -> tuple[Path, Path]:
    folder = Path(folder)
    cands = list(folder.glob("*")) if folder.exists() else []
    kt2 = [p for p in cands if "kt2" in p.name.lower()]
    cont = [p for p in cands if "content" in p.name.lower()]
    if not kt2 or not cont:
        raise FileNotFoundError(
            f"У {folder} не знайдено архівів EdNet. Поклади туди EdNet-KT2.zip і EdNet-Contents.zip "
            f"(посилання на GitHub: github.com/riiid/ednet). Знайдено: {[p.name for p in cands]}")
    zips = lambda ps: sorted(ps, key=lambda p: (p.suffix != ".zip", p.name))[0]
    return zips(kt2), zips(cont)


def _open(path: Path):
    if path.is_file() and path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        names = z.namelist()
        return ([n for n in names if _USER.search(n)], z.read,
                lambda suffix: next((n for n in names if n.endswith(suffix)), None))
    files = [p.as_posix() for p in path.rglob("*.csv")]
    return ([f for f in files if _USER.search(f)], lambda n: Path(n).read_bytes(),
            lambda suffix: next((f for f in files if f.endswith(suffix)), None))


def load_questions(contents_path: str | Path) -> pd.DataFrame:
    _, read, find = _open(Path(contents_path))
    name = find("questions.csv")
    if name is None:
        raise FileNotFoundError("У Contents немає questions.csv")
    q = pd.read_csv(io.BytesIO(read(name)))
    q["question_id"] = pd.to_numeric(q["question_id"].astype(str).str.lstrip("q"), errors="coerce")
    q["correct_answer"] = q["correct_answer"].astype(str).str.lower().map(_L2I)
    q = q.dropna(subset=["question_id", "correct_answer"])
    q["question_id"] = q["question_id"].astype(int)
    q["correct_answer"] = q["correct_answer"].astype(int)
    return q[["question_id", "correct_answer", "part"]]


def actions_to_answers(act: pd.DataFrame) -> pd.DataFrame:
    act = act.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    act = act[act.action_type.isin(["enter", "respond", "submit"])]
    act["sess"] = (act.action_type == "enter").groupby(act.user_id).cumsum()
    act = act[act.sess > 0]
    act["dt"] = act.groupby(["user_id", "sess"])["timestamp"].diff().fillna(0)

    head = act[act.action_type == "enter"].groupby(["user_id", "sess"]).agg(
        source=("source", "first"), platform=("platform", "first"), t_enter=("timestamp", "first"))
    submitted = act[act.action_type == "submit"].groupby(["user_id", "sess"]).size().rename("n_submit")
    head = head.join(submitted, how="inner")

    resp = act[act.action_type == "respond"]
    ans = resp.groupby(["user_id", "sess", "item_id"]).agg(
        user_answer=("user_answer", "last"), n_resp=("user_answer", "size"),
        time_ms=("dt", "sum"), t_first=("timestamp", "first")).reset_index()
    ans = ans.join(head, on=["user_id", "sess"], how="inner")
    ans["n_changes"] = ans["n_resp"] - 1
    return ans


def _batch_answers(acts: list[pd.DataFrame], correct: pd.Series) -> pd.DataFrame:
    ans = actions_to_answers(pd.concat(acts, ignore_index=True))
    ans = ans[ans.source.astype(str) != "in_review"]
    ans["content_id"] = pd.to_numeric(ans["item_id"].astype(str).str.lstrip("q"), errors="coerce")
    ans["user_answer"] = ans["user_answer"].astype(str).str.lower().map(_L2I)
    ans = ans.dropna(subset=["content_id", "user_answer"])
    ans["content_id"] = ans["content_id"].astype(np.int32)
    ans = ans[ans.content_id.isin(correct.index)]
    ua = ans["user_answer"].astype(np.int8).to_numpy()
    return pd.DataFrame({
        "user_id": ans["user_id"].astype(np.int32).to_numpy(),
        "content_id": ans["content_id"].to_numpy(),
        "user_answer": ua,
        "answered_correctly": (ua == correct.loc[ans.content_id].to_numpy()).astype(np.int8),
        "elapsed_ms": ans["time_ms"].astype(np.float32).to_numpy(),
        "timestamp": ans["t_first"].to_numpy(),
        "n_changes": ans["n_changes"].astype(np.int16).to_numpy(),
        "platform": pd.Categorical(ans["platform"].astype(str)),
        "source": pd.Categorical(ans["source"].astype(str)),
    })


def load_kt2(kt2_path: str | Path, contents_path: str | Path, n_users: int | None = None,
             seed: int = 0, verbose: bool = True):
    questions = load_questions(contents_path)
    correct = questions.set_index("question_id")["correct_answer"]
    names, read, _ = _open(Path(kt2_path))
    rng = np.random.default_rng(seed)
    if n_users and len(names) > n_users:
        names = list(rng.choice(names, n_users, replace=False))
    if verbose:
        print(f"читаю {len(names)} студентів…")
    parts, batch = [], []
    for k, n in enumerate(names, 1):
        df = pd.read_csv(io.BytesIO(read(n)), usecols=["timestamp", "action_type", "item_id",
                                                        "source", "user_answer", "platform"])
        df["user_id"] = int(_USER.search(n).group(1))
        batch.append(df)
        if len(batch) == 2000 or k == len(names):
            parts.append(_batch_answers(batch, correct))
            batch = []
            if verbose and k % 20000 < 2000:
                print(f"  прочитано {k}/{len(names)}")
    fa = pd.concat(parts, ignore_index=True)
    for c in ("platform", "source"):
        fa[c] = fa[c].astype("category")
    fa = (fa.sort_values(["user_id", "timestamp"])
            .drop_duplicates(["user_id", "content_id"], keep="first").reset_index(drop=True))
    return fa, questions


def _choose_exam(fa, questions, max_questions, min_users, exclude_parts, verbose=True):
    from . import cohort

    keep = set(questions.loc[~questions.part.isin(exclude_parts), "question_id"])
    fa = fa[fa.content_id.isin(keep)]
    variants = {"diagnosis": fa[fa.source.astype(str) == "diagnosis"], "усі джерела": fa}
    paths, best = {}, None
    for name, src in variants.items():
        if src.empty:
            continue
        g = cohort.greedy_path(src, max_questions)
        k = cohort.pick_k(g["path"], min_users, max_questions)
        paths[name] = g["path"]
        if verbose:
            print(f"  {name}: при ≥{min_users} студентах можна взяти {k} питань")
        if best is None or k > best[1]:
            best = (name, k, g, src)
    name, k, g, src = best
    if k == 0:
        raise ValueError(f"Немає жодного питання, на яке відповіли ≥{min_users} студентів — зменш min_users")
    exam, users = cohort.exam_from_path(g, k)
    return name, exam, users, src, paths


def ensure_pool(folder: str | Path, n_users: int | None = None, max_questions: int = 30,
                min_users: int = 400, exclude_parts=(2,), force: bool = False,
                reread: bool = False, local_copy: str | Path | None = None):
    import shutil

    from . import cohort

    folder = Path(folder)
    pf, qf, inf = folder / "kt2_pool.pkl", folder / "kt2_qinfo.pkl", folder / "kt2_info.pkl"
    cf, qsf = folder / "kt2_candidates.pkl", folder / "kt2_questions.pkl"
    if pf.exists() and qf.exists() and not force and not reread:
        info = pd.read_pickle(inf) if inf.exists() else {}
        if "paths" in info:
            print(f"Беру готовий «тест» з {folder}")
            return pd.read_pickle(pf), pd.read_pickle(qf), info
        print("Знайдено «тест» старого формату — будую заново")
        reread = not (cf.exists() and qsf.exists())

    if cf.exists() and qsf.exists() and not reread:
        print("Беру кешовані відповіді з", cf.name)
        fa, questions = pd.read_pickle(cf), pd.read_pickle(qsf)
        n_read = int(fa.attrs.get("n_users_read", fa.user_id.nunique()))
    else:
        kt2, cont = find_archives(folder)
        if local_copy:
            local_copy = Path(local_copy)
            local_copy.mkdir(parents=True, exist_ok=True)
            for p in (kt2, cont):
                if p.is_file() and not (local_copy / p.name).exists():
                    print("копіюю", p.name, "на локальний диск…")
                    shutil.copy(p, local_copy / p.name)
            kt2 = local_copy / kt2.name if kt2.is_file() else kt2
            cont = local_copy / cont.name if cont.is_file() else cont
        print("KT2:", kt2.name, "| Contents:", cont.name)
        fa, questions = load_kt2(kt2, cont, n_users=n_users)
        n_read = int(fa.user_id.nunique())
        print(f"перших спроб: {len(fa)}, студентів: {n_read}")
        keep = set(questions.loc[~questions.part.isin(exclude_parts), "question_id"])
        f2 = fa[fa.content_id.isin(keep)]
        top = set(f2.content_id.value_counts().head(300).index) | \
              set(f2[f2.source.astype(str) == "diagnosis"].content_id.value_counts().head(300).index)
        fa = fa[fa.content_id.isin(top)].reset_index(drop=True)
        fa.attrs["n_users_read"] = n_read
        folder.mkdir(parents=True, exist_ok=True)
        fa.to_pickle(cf)
        questions.to_pickle(qsf)

    print("Вибір «тесту»:")
    mode, exam, users, src, paths = _choose_exam(fa, questions, max_questions, min_users, exclude_parts)
    pool, qinfo = cohort.build_pool(src, questions, exam, users)
    info = {"mode": mode, "n_questions": len(exam), "n_students": len(users), "n_users_read": n_read,
            "max_questions": max_questions, "min_users": min_users, "exclude_parts": list(exclude_parts),
            "paths": paths}
    pool.to_pickle(pf)
    qinfo.to_pickle(qf)
    pd.to_pickle(info, inf)
    print(f"«Тест» ({mode}): {len(exam)} питань, {len(users)} студентів. Збережено в {folder}")
    return pool, qinfo, info


def make_mock_ednet(folder: str | Path, n_users: int = 3000, n_questions: int = 400, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    b = rng.normal(0, 1, n_questions)
    part = rng.integers(1, 8, n_questions)
    corr = np.where(part == 2, rng.integers(0, 3, n_questions), rng.integers(0, 4, n_questions))
    with zipfile.ZipFile(folder / "EdNet-Contents.zip", "w") as z:
        qs = pd.DataFrame({"question_id": [f"q{i}" for i in range(n_questions)],
                           "bundle_id": [f"b{i}" for i in range(n_questions)],
                           "explanation_id": [f"e{i}" for i in range(n_questions)],
                           "correct_answer": ["abcd"[c] for c in corr], "part": part,
                           "tags": "1", "deployed_at": 0})
        z.writestr("contents/questions.csv", qs.to_csv(index=False))
    with zipfile.ZipFile(folder / "EdNet-KT2.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for u in range(n_users):
            th, tau = rng.normal(), rng.normal(0, 0.25)
            plat = "mobile" if rng.random() < 0.6 else "web"
            slow = 1.25 if plat == "mobile" else 1.0
            seq = [(q, "diagnosis") for q in range(30)] if rng.random() < 0.7 else []
            seq += [(int(q), "sprint") for q in rng.choice(np.arange(30, n_questions), int(rng.integers(10, 60)), replace=False)]
            if rng.random() < 0.3:
                seq += [(seq[0][0], "in_review")]
            ts, rows, k = 1_565_000_000_000, [], 0
            while k < len(seq):
                bundle = seq[k:k + int(rng.integers(1, 4))]
                src = bundle[0][1]
                rows.append((ts, "enter", f"b{bundle[0][0]}", src, "", plat))
                for q, _ in bundle:
                    nopt = 3 if part[q] == 2 else 4
                    if rng.random() < 1 / (1 + np.exp(-1.3 * (th - b[q]))):
                        a = corr[q]
                    else:
                        wrong = [x for x in range(nopt) if x != corr[q]]
                        a = wrong[0] if rng.random() < 0.5 else int(rng.choice(wrong))
                    t = np.exp(np.log(20000 * slow) + 0.3 * b[q] - tau + rng.normal(0, 0.35))
                    if rng.random() < 0.15:
                        ts += int(t * 0.6)
                        rows.append((ts, "respond", f"q{q}", src, "abcd"[(a + 1) % nopt], plat))
                        t *= 0.4
                    ts += int(t)
                    rows.append((ts, "respond", f"q{q}", src, "abcd"[a], plat))
                ts += int(rng.integers(300, 3000))
                if rng.random() > 0.01:
                    rows.append((ts, "submit", f"b{bundle[0][0]}", src, "", plat))
                ts += int(rng.integers(1000, 60000))
                k += len(bundle)
            z.writestr(f"KT2/u{u}.csv", pd.DataFrame(rows, columns=["timestamp", "action_type", "item_id",
                                                                     "source", "user_answer", "platform"]).to_csv(index=False))
    return folder
