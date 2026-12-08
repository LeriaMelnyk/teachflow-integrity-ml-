from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _ngrams(tokens, n=3):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def ngram_containment_matrix(texts: list[str], n: int = 3) -> np.ndarray:
    grams = [_ngrams(tokenize(t), n) for t in texts]
    k = len(texts)
    C = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j or not grams[i]:
                continue
            C[i, j] = len(grams[i] & grams[j]) / len(grams[i])
    return np.maximum(C, C.T)


def tfidf_word_matrix(texts: list[str]) -> np.ndarray:
    X = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    return cosine_similarity(X)


def tfidf_char_matrix(texts: list[str]) -> np.ndarray:
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(texts)
    return cosine_similarity(X)


_EMB_CACHE: dict = {}
DEFAULT_EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def embedding_matrix(texts: list[str], model_name: str = DEFAULT_EMB_MODEL) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    if model_name not in _EMB_CACHE:
        _EMB_CACHE[model_name] = SentenceTransformer(model_name)
    E = _EMB_CACHE[model_name].encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return E @ E.T


def embeddings_available() -> bool:
    try:
        import sentence_transformers
        return True
    except Exception:
        return False


UKR_EMB_MODEL = "lang-uk/ukr-paraphrase-multilingual-mpnet-base"


def ukr_embedding_matrix(texts: list[str]) -> np.ndarray:
    return embedding_matrix(texts, UKR_EMB_MODEL)


METHODS = {
    "3-gram containment": ngram_containment_matrix,
    "TF-IDF (слова)": tfidf_word_matrix,
    "TF-IDF (символи 3-5)": tfidf_char_matrix,
    "Ембедінги (MiniLM multilingual)": embedding_matrix,
    "Ембедінги (lang-uk mpnet)": ukr_embedding_matrix,
}


def similar_pairs(ids: list[str], texts: list[str], threshold: float = 0.59,
                  method: str = "TF-IDF (слова)"):
    if len(texts) < 2:
        return []
    S = METHODS[method](texts)
    out = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if S[i, j] >= threshold:
                out.append((ids[i], ids[j], float(S[i, j])))
    return sorted(out, key=lambda x: -x[2])


_CAT_MAP = {"cut": "cut", "near copy": "cut", "light": "light", "light revision": "light",
            "heavy": "heavy", "heavy revision": "heavy", "non": "non",
            "non-plagiarism": "non", "non plagiarism": "non", "orig": "orig"}


def _read_text(p: Path) -> str:
    raw = p.read_bytes()
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="ignore")


def load_clough(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    txt = {p.name: p for p in root.rglob("*.txt") if re.match(r"(g\d+p\w+|orig)_task\w\.txt$", p.name)}
    if not txt:
        raise FileNotFoundError(f"У {root} не знайдено файлів виду g0pA_taska.txt / orig_taska.txt")

    meta = None
    csvs = list(root.rglob("file_information.csv"))
    if csvs:
        meta = pd.read_csv(csvs[0])
    else:
        for x in list(root.rglob("corpus-final09.xls*")):
            try:
                sheets = pd.read_excel(x, sheet_name=None)
            except Exception as e:
                raise RuntimeError(f"Не вдалося прочитати {x}: {e}. Встанови: pip install xlrd") from e
            for df in sheets.values():
                cols = {c.lower().strip(): c for c in df.columns.astype(str)}
                if "category" in cols and "task" in cols:
                    meta = df.rename(columns={v: k for k, v in cols.items()})
                    break
            if meta is not None:
                break
    if meta is None:
        raise FileNotFoundError("Не знайдено файлу розмітки (file_information.csv або corpus-final09.xls)")

    meta.columns = [str(c).lower().strip() for c in meta.columns]
    if "file" not in meta.columns:
        if {"group", "person"} <= set(meta.columns):
            meta["file"] = [f"g{int(g)}p{p}_task{t}.txt" for g, p, t in
                            zip(meta["group"], meta["person"], meta["task"])]
        else:
            raise ValueError(f"Невідомий формат розмітки, колонки: {list(meta.columns)}")

    rows = []
    for f, t, c in zip(meta["file"], meta["task"], meta["category"]):
        f = str(f).strip()
        if f in txt:
            rows.append({"file": f, "task": str(t).strip().lower(),
                         "category": _CAT_MAP.get(str(c).strip().lower(), str(c).strip().lower()),
                         "text": _read_text(txt[f])})
    for name, p in txt.items():
        if name.startswith("orig") and name not in {r["file"] for r in rows}:
            rows.append({"file": name, "task": name.split("_task")[1][0], "category": "orig",
                         "text": _read_text(p)})
    df = pd.DataFrame(rows)
    df["task"] = df["task"].str.replace("task", "", regex=False)
    return df.sort_values(["task", "category", "file"]).reset_index(drop=True)


def make_mock_corpus(path: str | Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    vocab = ("algorithm data structure memory process network value function search "
             "method system node graph probability model rule class object state "
             "input output program compute result").split()
    syn = {w: w + "s" for w in vocab}
    rows = []
    for t in "abcde":
        topic = list(rng.choice(vocab, 8, replace=False))
        orig = " ".join(rng.choice(topic + vocab[:5], 120))
        (path / f"orig_task{t}.txt").write_text(orig)
        words = orig.split()
        for k in range(19):
            cat = ["cut", "light", "heavy", "non"][k % 4]
            if cat == "cut":
                txt = " ".join(words[:90])
            elif cat == "light":
                txt = " ".join(syn[w] if rng.random() < 0.15 else w for w in words[:90])
            elif cat == "heavy":
                ws = [syn[w] if rng.random() < 0.4 else w for w in words[:90]]
                rng.shuffle(ws[:45])
                txt = " ".join(ws)
            else:
                txt = " ".join(rng.choice(topic + vocab, 90))
            f = f"g{k // 5}p{'ABCDE'[k % 5]}_task{t}.txt"
            (path / f).write_text(txt)
            rows.append((f, t, cat))
    pd.DataFrame(rows, columns=["File", "Task", "Category"]).to_csv(path / "file_information.csv", index=False)
    return path
