from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd

LABELS = ["correct", "contradictory", "partially_correct_incomplete", "irrelevant", "non_domain"]


def load_scientsbank() -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset("nkazi/SciEntsBank")
    frames = []
    for split, d in ds.items():
        df = d.to_pandas()
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if np.issubdtype(df["label"].dtype, np.integer):
        df["label"] = df["label"].map(dict(enumerate(LABELS)))
    return df[["id", "question", "reference_answer", "student_answer", "label", "split"]]


def make_mock_scientsbank(n_questions: int = 12, per_q: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vocab = ("water salt evaporate heat dish crystal rock filter separate mixture liquid solid "
             "temperature energy light plant leaf grow sun air pressure volume mass").split()
    rows = []
    for q in range(n_questions):
        topic = list(rng.choice(vocab, 6, replace=False))
        for k in range(per_q):
            words = list(rng.choice(topic + ["the", "is", "and", "it", "we", "because"], int(rng.integers(6, 18))))
            rows.append({"id": f"Q{q}.{k}", "question": f"Question {q}?", "reference_answer": " ".join(topic),
                         "student_answer": " ".join(words).capitalize() + ".",
                         "label": rng.choice(LABELS), "split": "train"})
    return pd.DataFrame(rows)


_STOP = set("a an the is are was were be been of to in on at for and or but it its this that these those "
            "we i you he she they them our my your with by as from so because if then than there".split())


def light_edit(text: str, rng) -> str:
    t = text.strip()
    ops = rng.choice(["case", "punct", "typo"], size=2, replace=False)
    if "case" in ops and t:
        t = t[0].swapcase() + t[1:]
    if "punct" in ops:
        t = t.rstrip(".!?") if t.endswith((".", "!", "?")) else t + "."
    if "typo" in ops:
        ws = t.split()
        cand = [i for i, w in enumerate(ws) if len(w) > 4]
        if cand:
            i = int(rng.choice(cand))
            w = ws[i]
            j = int(rng.integers(1, len(w) - 2))
            ws[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
            t = " ".join(ws)
    return t


def _wordnet():
    try:
        import nltk
        from nltk.corpus import wordnet as wn
        try:
            wn.synsets("test")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        return wn
    except Exception:
        return None


def synonym_paraphrase(texts: list[str], share: float = 0.25, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    wn = _wordnet()
    out = []
    for t in texts:
        ws = re.findall(r"\w+|[^\w\s]", t)
        idx = [i for i, w in enumerate(ws) if w.isalpha() and w.lower() not in _STOP and len(w) > 2]
        n = max(1, int(round(share * len(idx)))) if idx else 0
        for i in rng.permutation(idx)[:n] if n else []:
            w = ws[i]
            if wn is not None:
                syns = {l.name().replace("_", " ") for s in wn.synsets(w.lower()) for l in s.lemmas()}
                syns = [x for x in syns if x.lower() != w.lower() and " " not in x]
                if syns:
                    ws[i] = str(rng.choice(sorted(syns)))
            elif i + 1 < len(ws) and ws[i + 1].isalpha():
                ws[i], ws[i + 1] = ws[i + 1], ws[i]
        s = " ".join(ws)
        out.append(re.sub(r"\s+([^\w\s])", r"\1", s))
    return out


_MT = {}


def back_translate(texts: list[str], pivot: str = "de", batch_size: int = 32) -> list[str] | None:
    try:
        import torch
        from transformers import MarianMTModel, MarianTokenizer
    except Exception:
        return None
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def run(src, tgt, xs):
        name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
        if name not in _MT:
            _MT[name] = (MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).to(dev))
        tok, model = _MT[name]
        res = []
        for k in range(0, len(xs), batch_size):
            b = tok(xs[k:k + batch_size], return_tensors="pt", padding=True, truncation=True).to(dev)
            with torch.no_grad():
                gen = model.generate(**b, num_beams=4, max_new_tokens=128, max_length=None, do_sample=False)
            res += tok.batch_decode(gen, skip_special_tokens=True)
        return res

    return run(pivot, "en", run("en", pivot, texts))


def heavy_fallback(texts: list[str], seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed + 1)
    out = []
    for t in synonym_paraphrase(texts, share=0.5, seed=seed + 1):
        parts = re.split(r",\s*|\s+because\s+|\s+and\s+", t.rstrip("."))
        if len(parts) > 1:
            parts = list(rng.permutation(parts))
        out.append(", ".join(p.strip() for p in parts if p.strip()) + ".")
    return out


def build_plagiarism_set(df: pd.DataFrame, sources_per_q: int = 3, min_words: int = 8,
                         max_neg_per_q: int = 300, min_answers: int = 15, seed: int = 0,
                         use_translation: bool = True, verbose: bool = True):
    rng = np.random.default_rng(seed)
    plan = []
    for q, sub in df.groupby("question"):
        answers = sub["student_answer"].astype(str).str.strip()
        answers = answers[answers.str.len() > 0].drop_duplicates().tolist()
        if len(answers) < min_answers:
            continue
        cands = [a for a in answers if len(a.split()) >= min_words]
        if not cands:
            continue
        srcs = list(rng.choice(cands, min(sources_per_q, len(cands)), replace=False))
        plan.append((q, answers, srcs))
    all_src = [s for _, _, srcs in plan for s in srcs]
    if verbose:
        print(f"питань: {len(plan)}, джерел для списування: {len(all_src)}")
    light = synonym_paraphrase(all_src, 0.25, seed)
    heavy = back_translate(all_src) if use_translation else None
    heavy_method = "зворотний переклад EN→DE→EN" if heavy is not None else "сильна заміна синонімів + перестановка"
    if heavy is None:
        heavy = heavy_fallback(all_src, seed)
    if verbose:
        print("heavy:", heavy_method)

    out, k = {}, 0
    order = {"cut": 0, "light": 1, "heavy": 2}
    for q, answers, srcs in plan:
        texts = list(answers)
        kind = ["real"] * len(texts)
        pairs = []
        for s in srcs:
            si = texts.index(s)
            copies = []
            for lvl, txt in (("cut", light_edit(s, rng)), ("light", light[k]), ("heavy", heavy[k])):
                texts.append(txt)
                kind.append(lvl)
                ci = len(texts) - 1
                pairs.append((si, ci, lvl))
                copies.append((ci, lvl))
            for (a, la), (b, lb) in itertools.combinations(copies, 2):
                pairs.append((a, b, max(la, lb, key=order.get)))
            k += 1
        real = [i for i, kd in enumerate(kind) if kd == "real"]
        neg = list(itertools.combinations(real, 2))
        if len(neg) > max_neg_per_q:
            neg = [neg[i] for i in rng.choice(len(neg), max_neg_per_q, replace=False)]
        pairs += [(i, j, "non") for i, j in neg]
        out[q] = {"texts": texts, "kind": kind, "pairs": pairs}
    n_pos = sum(1 for v in out.values() for p in v["pairs"] if p[2] != "non")
    n_neg = sum(1 for v in out.values() for p in v["pairs"] if p[2] == "non")
    info = {"questions": len(out), "positive_pairs": n_pos, "negative_pairs": n_neg, "heavy_method": heavy_method}
    return out, info


def examples(pairs_by_q, n: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for q in rng.permutation(list(pairs_by_q))[:n]:
        item = pairs_by_q[q]
        src_i = next(i for i, j, l in item["pairs"] if l == "cut")
        row = {"джерело": item["texts"][src_i]}
        for i, j, l in item["pairs"]:
            if i == src_i and l in ("cut", "light", "heavy"):
                row[l] = item["texts"][j]
        out.append(row)
    return pd.DataFrame(out)
