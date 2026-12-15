#!/usr/bin/env python3
"""Name That LLM — Fermi-Pauli & Forensic Stylometry Submission Pipeline.

Self-contained Kaggle GPU notebook script (Internet OFF, 2x T4 / P100).
Combines:
  1. Stage-1 LoRA readers (Qwen3-14B-Base, Qwen3-8B-Base, Qwen2.5-14B)
  2. Stage-1 Forensic Physics & N-gram Expert (zlib/bz2 Kolmogorov proxies,
     Unicode punctuation forensics, Shannon entropy, char 1-5 + word 1-2 TF-IDF)
  3. Prompt-cluster reconstruction via exact row-cached capped average linkage
     on Qwen3-Embedding-8B (or TF-IDF+SVD fallback)
  4. Stage-2 GroupKFold-calibrated multinomial stacker
  5. Common-mode prompt centering + purity-gated Pauli-exclusion assignment
"""

from __future__ import annotations

import bz2
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, hstack
from scipy.special import logsumexp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

T0 = time.time()
LABELS = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
L2I = {l: i for i, l in enumerate(LABELS)}


def find_comp_dir() -> str:
    cands = [
        os.path.dirname(p)
        for p in glob.glob("/kaggle/input/**/test.csv", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(p), "train.csv"))
    ]
    if cands:
        return sorted(cands, key=lambda d: ("name-that-llm" not in d, len(d)))[0]
    return "/kaggle/input/competitions/name-that-llm"


def find_one(pattern: str) -> str | None:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def find_model_dir(substrs: list[str]) -> str | None:
    for cfg in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)):
        low = cfg.lower()
        if all(s.lower() in low for s in substrs):
            return os.path.dirname(cfg)
    return None


def extract_forensic_features(texts) -> np.ndarray:
    feats = []
    for raw in texts:
        t = "" if raw is None else str(raw)
        n_char = max(len(t), 1)
        words = t.split()
        n_word = max(len(words), 1)
        sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        n_sent = max(len(sents), 1)

        b = t.encode("utf-8", errors="replace")
        nb = max(len(b), 1)
        zlib_ratio = len(zlib.compress(b, level=6)) / nb
        bz2_ratio = len(bz2.compress(b, compresslevel=6)) / nb

        scale = 100.0 / n_char
        em_dash = t.count("—") * scale
        en_dash = t.count("–") * scale
        hyphen = t.count("-") * scale
        curly_q = (t.count("“") + t.count("”") + t.count("’") + t.count("‘")) * scale
        straight_q = (t.count('"') + t.count("'")) * scale
        colon = t.count(":") * scale
        semi = t.count(";") * scale
        comma = t.count(",") * scale
        ellip_u = t.count("…") * scale
        ellip_a = t.count("...") * scale
        parens = (t.count("(") + t.count(")")) * scale
        newlines = t.count("\n") * scale
        digits = sum(ch.isdigit() for ch in t) * scale

        wlens = [len(w) for w in words] or [0]
        slens = [len(s.split()) for s in sents] or [0]
        w_mean, w_std = float(np.mean(wlens)), float(np.std(wlens))
        s_mean, s_std = float(np.mean(slens)), float(np.std(slens))

        low_words = [w.lower().strip(".,!?;:\"'()[]—–") for w in words]
        cnt = Counter(low_words)
        ttr = len(cnt) / n_word
        hapax = sum(1 for v in cnt.values() if v == 1) / n_word
        probs = np.array(list(cnt.values()), dtype=np.float64) / n_word
        shannon_h = float(-np.sum(probs * np.log2(probs + 1e-12)))
        cap_rate = sum(1 for w in words if w and w[0].isupper()) / n_word
        long_word_rate = sum(1 for w in words if len(w) >= 8) / n_word

        feats.append([
            np.log1p(n_char), np.log1p(n_word), np.log1p(n_sent),
            zlib_ratio, bz2_ratio, em_dash, en_dash, hyphen, curly_q, straight_q,
            colon, semi, comma, ellip_u, ellip_a, parens, newlines, digits,
            w_mean, w_std, s_mean, s_std, ttr, hapax, shannon_h, cap_rate, long_word_rate,
        ])
    return np.asarray(feats, dtype=np.float32)


def capped_average_linkage_cached(S: np.ndarray, cap: int = 18, thr: float = 0.65) -> np.ndarray:
    n = S.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int32)
    A = S.astype(np.float32, copy=True)
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, dtype=np.int32)
    alive = np.ones(n, dtype=bool)
    lab = np.arange(n, dtype=np.int32)

    row_best_j = np.argmax(A, axis=1)
    row_best_s = A[np.arange(n), row_best_j].copy()

    while True:
        best_i = int(np.argmax(row_best_s))
        best_s = float(row_best_s[best_i])
        if not np.isfinite(best_s) or best_s < thr:
            break
        best_j = int(row_best_j[best_i])
        if not (alive[best_i] and alive[best_j]) or best_i == best_j:
            row_best_s[best_i] = -np.inf
            continue
        if size[best_i] + size[best_j] > cap:
            A[best_i, best_j] = -np.inf
            A[best_j, best_i] = -np.inf
            valid = alive & (size + size[best_i] <= cap)
            valid[best_i] = False
            if np.any(valid):
                cand = np.where(valid, A[best_i], -np.inf)
                jn = int(np.argmax(cand))
                row_best_j[best_i] = jn
                row_best_s[best_i] = float(cand[jn])
            else:
                row_best_s[best_i] = -np.inf
            continue

        si, sj = int(size[best_i]), int(size[best_j])
        new_row = (si * A[best_i] + sj * A[best_j]) / (si + sj)
        A[best_i] = new_row
        A[:, best_i] = new_row
        A[best_i, best_i] = -np.inf
        A[best_j, :] = -np.inf
        A[:, best_j] = -np.inf
        size[best_i] = si + sj
        alive[best_j] = False
        row_best_s[best_j] = -np.inf
        lab[lab == best_j] = best_i

        for r in np.where(alive)[0]:
            if r == best_i or row_best_j[r] == best_i or row_best_j[r] == best_j or size[r] + size[best_i] > cap:
                valid = alive & (size + size[r] <= cap)
                valid[r] = False
                if np.any(valid):
                    cand = np.where(valid, A[r], -np.inf)
                    jn = int(np.argmax(cand))
                    row_best_j[r] = jn
                    row_best_s[r] = float(cand[jn])
                else:
                    row_best_s[r] = -np.inf
            elif A[r, best_i] > row_best_s[r]:
                row_best_j[r] = best_i
                row_best_s[r] = float(A[r, best_i])

    _, inv = np.unique(lab, return_inverse=True)
    return inv.astype(np.int32)


def common_mode_rejection(log_probs: np.ndarray, groups: np.ndarray, alpha: float = 0.7) -> np.ndarray:
    Z = np.asarray(log_probs, dtype=np.float64).copy()
    gmean = Z.mean(axis=0, keepdims=True)
    for g in np.unique(groups):
        m = groups == g
        if 2 <= int(m.sum()) <= 18:
            Z[m] = Z[m] - alpha * (Z[m].mean(axis=0, keepdims=True) - gmean)
    return Z


def soft_pauli_cluster(log_p: np.ndarray, n_iter: int = 20, strength: float = 0.85) -> np.ndarray:
    L = np.asarray(log_p, dtype=np.float64).copy()
    if L.shape[0] <= 1:
        return L - logsumexp(L, axis=1, keepdims=True)
    for _ in range(n_iter):
        L = L - logsumexp(L, axis=1, keepdims=True)
        col_sum = np.exp(logsumexp(L, axis=0))
        L = L - strength * np.log(np.maximum(col_sum, 1.0))[None, :]
    return L - logsumexp(L, axis=1, keepdims=True)


def purity_gated_pauli_assign(
    log_probs: np.ndarray,
    sim_matrix: np.ndarray | None,
    groups: np.ndarray,
    pure_thr: float = 0.62,
    soft_thr: float = 0.45,
) -> np.ndarray:
    preds = log_probs.argmax(axis=1).astype(np.int32)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        k = len(idx)
        if k <= 1 or k > 18:
            continue
        if sim_matrix is not None:
            sub_s = sim_matrix[np.ix_(idx, idx)]
            tri = sub_s[np.triu_indices(k, k=1)]
            purity = float(np.percentile(tri, 10)) if len(tri) > 0 else 0.0
        else:
            purity = 1.0
        if purity >= pure_thr:
            r, c = linear_sum_assignment(-log_probs[idx])
            preds[idx[r]] = c
        elif purity >= soft_thr:
            preds[idx] = soft_pauli_cluster(log_probs[idx]).argmax(axis=1)
    return preds


def run_forensic_expert(tr: pd.DataFrame, te: pd.DataFrame):
    print("[1/4] Training Forensic Physics & N-gram Expert...", flush=True)
    norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()
    tr_texts = tr["text"].fillna("").tolist()
    te_texts = te["text"].fillna("").tolist()
    y_tr = tr["model"].map(L2I).values

    # Optional Open Pool augmentation
    pool_path = find_one("ntl_open_pool.parquet")
    pool_texts, pool_y = [], []
    if pool_path is not None:
        try:
            op = pd.read_parquet(pool_path)
            op = op[op["model"].isin(LABELS)].copy()
            op["nt"] = op["text"].map(norm)
            seen = set(tr["text"].map(norm)) | set(te["text"].map(norm))
            op = op[~op["nt"].isin(seen)].drop_duplicates("nt")
            per = 50_000 // 18
            parts = []
            rng = np.random.default_rng(42)
            for _, grp in op.groupby("model"):
                w = grp["match_weight"].fillna(0).clip(lower=1e-6).values if "match_weight" in grp else np.ones(len(grp))
                k = min(per, len(grp))
                parts.append(grp.iloc[rng.choice(len(grp), size=k, replace=False, p=w / w.sum())])
            pool = pd.concat(parts)
            pool_texts = pool["text"].fillna("").tolist()
            pool_y = pool["model"].map(L2I).values
            print(f"  Loaded Open Pool sample: {len(pool_texts)} rows", flush=True)
        except Exception as e:
            print(f"  Open Pool skipped: {e}", flush=True)

    # 5-fold GroupKFold OOF on train.csv (plus pool in every fold if available)
    gkf = GroupKFold(n_splits=5)
    oof_for = np.zeros((len(tr), 18), dtype=np.float32)

    def fit_predict(fit_txt, fit_y, fit_w, pred_txt):
        vc = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True, lowercase=False, max_features=350_000, dtype=np.float32)
        vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=150_000, dtype=np.float32)
        sc = StandardScaler()
        Xc = vc.fit_transform(fit_txt)
        Xw = vw.fit_transform(fit_txt)
        Xf = csr_matrix((sc.fit_transform(extract_forensic_features(fit_txt)) * 0.08).astype(np.float32))
        X_fit = hstack([Xc, Xw, Xf]).tocsr()
        clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=None, random_state=42, n_jobs=4)
        clf.fit(X_fit, fit_y, sample_weight=fit_w)

        Xp = hstack([
            vc.transform(pred_txt),
            vw.transform(pred_txt),
            csr_matrix((sc.transform(extract_forensic_features(pred_txt)) * 0.08).astype(np.float32)),
        ]).tocsr()
        return clf.predict_log_proba(Xp).astype(np.float32)

    for fold, (ti, vi) in enumerate(gkf.split(tr, y_tr, tr["prompt_id"])):
        ft = pool_texts + [tr_texts[i] for i in ti]
        fy = np.concatenate([pool_y, y_tr[ti]]) if len(pool_y) else y_tr[ti]
        fw = np.concatenate([np.ones(len(pool_y)), np.full(len(ti), 8.0)]) if len(pool_y) else np.ones(len(ti))
        oof_for[vi] = fit_predict(ft, fy, fw, [tr_texts[i] for i in vi])

    # Full fit for test
    ft_all = pool_texts + tr_texts
    fy_all = np.concatenate([pool_y, y_tr]) if len(pool_y) else y_tr
    fw_all = np.concatenate([np.ones(len(pool_y)), np.full(len(tr_texts), 8.0)]) if len(pool_y) else np.ones(len(tr_texts))
    te_for = fit_predict(ft_all, fy_all, fw_all, te_texts)
    print(f"  Forensic Expert done in {(time.time() - T0)/60:.1f} min", flush=True)
    return oof_for, te_for


def compute_prompt_clusters(te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    print("[2/4] Reconstructing test prompt clusters...", flush=True)
    te_texts = te["text"].fillna("").tolist()
    n = len(te_texts)
    if n <= 1:
        return np.zeros(n, dtype=np.int32), np.ones((n, n), dtype=np.float32)

    # Try Qwen3-Embedding-8B in an isolated subprocess so 100% of GPU VRAM is freed afterwards
    emb_dir = find_model_dir(["qwen-3-embedding", "8b"])
    E = None
    if emb_dir is not None:
        emb_out = "/kaggle/working/te_emb.npy"
        if os.path.exists(emb_out):
            os.remove(emb_out)
        emb_code = f"""
import os, numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA")
te = pd.read_csv({os.path.join(find_comp_dir(), "test.csv")!r}, dtype={{"id": str}})
texts = te["text"].fillna("").tolist()
tok = AutoTokenizer.from_pretrained({emb_dir!r}, local_files_only=True)
mdl = AutoModel.from_pretrained({emb_dir!r}, local_files_only=True, torch_dtype=torch.float16, device_map="auto").eval()
dev = next(mdl.parameters()).device
vecs = []
with torch.inference_mode():
    for i in range(0, len(texts), 16):
        batch = texts[i:i + 16]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        hs = mdl(**enc, use_cache=False).last_hidden_state
        idx = enc["attention_mask"].sum(dim=1) - 1
        v = hs[torch.arange(len(batch), device=dev), idx].float()
        v = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
        vecs.append(v)
np.save({emb_out!r}, np.vstack(vecs).astype(np.float32))
"""
        try:
            print(f"  Using Qwen3-Embedding-8B (isolated subprocess) from {emb_dir}", flush=True)
            rc = subprocess.run([sys.executable, "-c", emb_code], timeout=1800).returncode
            if rc == 0 and os.path.exists(emb_out):
                E = np.load(emb_out)
                os.remove(emb_out)
        except Exception as e:
            print(f"  Qwen3-Embedding-8B failed ({e}), falling back to TF-IDF+SVD", flush=True)
            E = None

    if E is None:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
        X = vec.fit_transform(te_texts)
        n_comp = min(128, max(2, min(X.shape) - 1))
        E = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(X).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
        thr = 0.60
    else:
        thr = 0.70

    S = (E @ E.T).astype(np.float32)
    groups = capped_average_linkage_cached(S, cap=18, thr=thr)
    print(f"  Found {len(np.unique(groups))} prompt clusters (thr={thr})", flush=True)
    return groups, S


def run_gpu_readers(comp_dir: str, te: pd.DataFrame, groups: np.ndarray) -> dict[str, np.ndarray]:
    print("[3/4] Running GPU LoRA Readers...", flush=True)
    infer_script = find_one("infer_lora.py")
    if infer_script is None:
        print("  infer_lora.py not found in /kaggle/input; skipping GPU readers", flush=True)
        return {}

    try:
        import torch
        if not torch.cuda.is_available():
            print("  No CUDA GPU available; skipping GPU readers", flush=True)
            return {}
    except Exception:
        return {}

    # Remove incompatible preinstalled torchao 0.10.0 so transformers/peft load cleanly (works offline)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)

    # Stage infer_lora.py and run selected fast, high-accuracy readers
    work_dir = "/kaggle/working"
    os.makedirs(work_dir, exist_ok=True)
    local_infer = os.path.join(work_dir, "infer_lora.py")
    shutil.copyfile(infer_script, local_infer)

    # Save predicted groups as list-of-lists for set-reader (q14_seth)
    grp_lists = [np.where(groups == g)[0].tolist() for g in np.unique(groups)]
    with open(os.path.join(work_dir, "groups.json"), "w") as f:
        json.dump(grp_lists, f)

    readers = [
        ("q14_seth", ["qwen-3/", "14b-base"], "q14_seth__full.pt", "q14_seth__args.json"),
        ("q14_gfl", ["qwen-3/", "14b-base"], "q14_gfls1__full.pt", "q14_gfls1__args.json"),
        ("q8_mix", ["qwen-3/", "8b-base"], "q8_mixs1__full.pt", "q8_mixs1__args.json"),
        ("q25_v5e2", ["qwen2.5/", "14b/"], "q25_v5e2s1__full.pt", "q25_v5e2s1__args.json"),
    ]

    preds = {}
    test_csv = os.path.join(comp_dir, "test.csv")
    for name, model_keys, ckpt_name, args_name in readers:
        if (time.time() - T0) > 6.5 * 3600:
            print(f"  Time budget reached, skipping {name}", flush=True)
            break
        base_dir = find_model_dir(model_keys)
        ckpt_path = find_one(ckpt_name)
        args_path = find_one(args_name)
        if not (base_dir and ckpt_path and args_path):
            print(f"  Missing assets for {name} (base={bool(base_dir)}, ckpt={bool(ckpt_path)}, args={bool(args_path)})", flush=True)
            continue
        out_npy = os.path.join(work_dir, f"lp_{name}.npy")
        if os.path.exists(out_npy):
            os.remove(out_npy)
        member_cfg = {
            "name": name,
            "base": base_dir,
            "state": ckpt_path,
            "args": args_path,
            "bs": 16,
        }
        cmd = [
            sys.executable, "-u", local_infer,
            "--one", json.dumps(member_cfg), test_csv, "0",
        ]
        print(f"  Launching {name}...", flush=True)
        try:
            rc = subprocess.run(cmd, timeout=5400).returncode
            if rc == 0 and os.path.exists(out_npy):
                arr = np.load(out_npy)
                if arr.shape == (len(te), 18) and np.isfinite(arr).all():
                    preds[name] = arr.astype(np.float32)
                    print(f"  {name} succeeded: {arr.shape}", flush=True)
        except Exception as e:
            print(f"  {name} failed: {e}", flush=True)
    return preds


def main() -> None:
    comp_dir = find_comp_dir()
    tr = pd.read_csv(os.path.join(comp_dir, "train.csv"), dtype={"id": str})
    te = pd.read_csv(os.path.join(comp_dir, "test.csv"), dtype={"id": str})
    print(f"Loaded train={len(tr)}, test={len(te)} from {comp_dir}", flush=True)

    oof_for, te_for = run_forensic_expert(tr, te)
    groups, sim_mat = compute_prompt_clusters(te)
    gpu_preds = run_gpu_readers(comp_dir, te, groups)

    print("[4/4] Fitting Stage-2 Stacker & Fermi-Pauli Assignment...", flush=True)
    X_oof_parts = [oof_for]
    X_te_parts = [te_for]

    for name, te_arr in gpu_preds.items():
        oof_path = find_one(f"oof__{name}__stage1_on_train.npz")
        if oof_path is None:
            continue
        d = np.load(oof_path, allow_pickle=True)
        id_map = {str(i): idx for idx, i in enumerate(d["ids"])}
        if all(i in id_map for i in tr["id"]):
            oof_arr = d["lp"][[id_map[i] for i in tr["id"]]].astype(np.float32)
            X_oof_parts.append(oof_arr)
            X_te_parts.append(te_arr)
            print(f"  Included {name} in stacker", flush=True)

    X_oof = np.hstack(X_oof_parts)
    X_te = np.hstack(X_te_parts)
    y_tr = tr["model"].map(L2I).values

    clf = LogisticRegression(C=0.1, max_iter=2000)
    clf.fit(X_oof, y_tr)
    te_lp = clf.predict_log_proba(X_te)

    # Common-mode prompt centering + Purity-gated Pauli assignment
    te_centered = common_mode_rejection(te_lp, groups, alpha=0.7)
    pred_idx = purity_gated_pauli_assign(te_centered, sim_mat, groups, pure_thr=0.62, soft_thr=0.45)
    pred_labels = [LABELS[i] for i in pred_idx]

    sub = pd.DataFrame({"id": te["id"], "model": pred_labels})
    assert len(sub) == len(te)
    assert sub["model"].isin(LABELS).all()
    assert not sub.isna().any().any()

    out_path = "submission.parquet"
    sub.to_parquet(out_path, index=False)
    print(f"Wrote {out_path} ({len(sub)} rows) in {(time.time() - T0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
