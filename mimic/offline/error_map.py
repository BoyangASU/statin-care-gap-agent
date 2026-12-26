"""Error map: where, when and why the record-review pipeline fails, and how predictable its errors are.

Aggregate tables only (counts and rates per group), written next to the run:

  error_map_groups.csv       per patient group: error rate of the majority answer, severe errors, and what
                             the fixed rule and the learned critic automate (wrong / severe automated,
                             coverage), with the critic's mean predicted P(wrong) next to the observed rate.
                             Groups are either observable at decision time (majority answer, age, sex,
                             race, admissions, diagnosis codes, lipid panel available, contraindication
                             codes seen) or descriptive (reference category). Groups under --min-n
                             patients are suppressed.
  error_map_causes.csv       why: each wrong majority answer gets the one fact whose correction alone
                             would fix the category (missed contraindication code, ASCVD, on-statin
                             timing, ...), with who automated it
  error_map_stages.csv       when: per fact, runs whose error changes the category at the first attempt
                             and after the rule checker's retry
  error_map_calibration.csv  predictability: the critic's P(wrong) in bins against the observed error rate
  error_map_summary.json     AUROC of the critic for wrong and severe answers, share of errors in the top
                             5% / 10% of predicted risk, and the causes of errors the critic automated

Every learned quantity is out of fold (the same 5-fold split as baselines / paired_test).

Usage:  MIMIC_DATASET=full python -m mimic.offline.error_map --run qwen_k5_n5000
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from mimic.datasets import default_db, default_labels_dir
from mimic.guideline import Facts, classify

from .baselines import critic
from .dataset import FACTS, build

LABS = ["ldl", "total_chol", "hdl", "sbp"]
CAUSE = {("on_statin", None): "on-statin timing rule",
         ("statin_intolerance", "FN"): "missed contraindication code",
         ("statin_intolerance", "FP"): "contraindication read where none is coded",
         ("ascvd", "FN"): "missed ASCVD code", ("ascvd", "FP"): "ASCVD read where none is coded"}


# ------------------------------------------------------------------ helpers -----------------------------
def _cat(f: dict):
    try:
        return classify(Facts(**{k: f.get(k) for k in Facts.__dataclass_fields__}))[0]
    except Exception:
        return None


def _same(k, a, b) -> bool:
    if k in LABS:
        if a is None or b is None:
            return a is None and b is None
        try:
            return abs(float(a) - float(b)) < 0.6
        except (TypeError, ValueError):
            return False
    return a is not None and bool(a) == bool(b)


def _ref_facts(row) -> dict:
    return {k: (None if pd.isna(row[k]) else row[k]) for k in ["age", "sex", "race"] + FACTS}


def material_errors(facts: dict, ref: dict) -> list[tuple[str, str | None]]:
    """(fact, FN/FP) for every wrong fact whose correction alone changes the category."""
    base, out = _cat(facts), []
    for k in FACTS:
        if not _same(k, facts.get(k), ref[k]):
            g = dict(facts); g[k] = ref[k]
            if _cat(g) != base:
                out.append((k, None if k in LABS or k == "on_statin" else ("FN" if ref[k] else "FP")))
    return out


def cause_of(d: dict, ref: dict) -> str:
    """Most common single-fact cause among the samples that voted for the (wrong) majority answer."""
    votes = Counter()
    for s in d["samples"]:
        if s["final_category"] != d["category"] or not s.get("episodes"):
            continue
        f = s["episodes"][-1].get("facts") or {}
        if not f:
            votes["no decision submitted"] += 1
            continue
        errs = material_errors(f, ref)
        if errs:
            k, side = errs[0] if len(errs) == 1 else min(errs, key=lambda e: list(CAUSE).index(e)
                                                          if e in CAUSE else 99)
            votes[CAUSE.get((k, side), "lab or BP value" if k in LABS else "other coded fact")] += 1
        elif _cat(f) not in (None, s["final_category"]):
            votes["category does not follow the facts"] += 1
        else:
            votes["several facts together"] += 1
    return votes.most_common(1)[0][0] if votes else "no decision submitted"


def auroc(score, y) -> float:
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    r = pd.Series(score).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def record_context(db: str, labels: pd.DataFrame) -> pd.DataFrame:
    """Race (index admission) and number of admissions up to the index admission, per patient."""
    con = duckdb.connect(db, read_only=True)
    ids = labels[["patient_id", "index_hadm_id"]].assign(subject_id=lambda x: x.patient_id.astype(int))
    con.register("ids", ids)
    out = con.execute("""
        SELECT i.patient_id, ia.race,
               (SELECT count(*) FROM admissions a WHERE a.subject_id = i.subject_id
                                                    AND a.admittime <= ia.admittime) AS n_admissions
        FROM ids i JOIN admissions ia ON ia.hadm_id = i.index_hadm_id""").df()
    con.close()
    return out


def race_group(r) -> str:
    r = str(r or "").upper()
    for key, name in (("BLACK", "Black"), ("HISPANIC", "Hispanic/Latino"), ("LATINO", "Hispanic/Latino"),
                      ("ASIAN", "Asian"), ("WHITE", "White")):
        if key in r:
            return name
    return "Other / unknown"


def groups(df: pd.DataFrame) -> dict[str, tuple[bool, pd.Series]]:
    """dimension -> (observable at decision time, group label per patient)."""
    cut = lambda s, b, l: pd.cut(s, b, labels=l, right=False).astype(str)
    lip = df[["ldl", "total_chol", "hdl"]].notna().all(1).map({True: "complete", False: "missing"})
    return {
        "reference category": (False, df["label"]),
        "majority answer": (True, df["majority"]),
        "age": (True, cut(df["age"], [0, 50, 60, 70, 200], ["40-49", "50-59", "60-69", "70-80"])),
        "sex": (True, df["sex"].map({"M": "male", "F": "female"}).fillna(df["sex"].astype(str))),
        "race": (True, df["race_raw"].map(race_group)),
        "admissions up to index": (True, cut(df["n_admissions"], [0, 2, 4, 10, 10**6], ["1", "2-3", "4-9", "10+"])),
        "diagnosis codes in record": (True, cut(df["n_dx_codes"], [0, 10, 20, 40, 10**6], ["<10", "10-19", "20-39", "40+"])),
        "lipid panel in last year": (True, lip),
        "contraindication code seen": (True, df["intol_codes_seen"].map({1.0: "yes", 0.0: "no"})),
    }


# ------------------------------------------------------------------ main tables -------------------------
def error_map(dec: list[dict], labels: pd.DataFrame, ctx: pd.DataFrame, tau=0.8, c_wrong=5.0, c_severe=20.0,
              c_defer=0.3, eps_severe=0.01, min_n=20, seed=0):
    df = build(dec, labels, None, c_wrong, c_severe, c_defer)
    lab = labels.set_index("patient_id")
    df = df.merge(lab[["age", "sex"] + FACTS[7:]].reset_index(), on="patient_id", how="left")
    df = df.merge(ctx.rename(columns={"race": "race_raw"}), on="patient_id", how="left")
    P, q, _ = critic(df, c_wrong, c_severe, eps_severe, seed=seed)
    df["p_wrong"] = 1 - P[:, 0]
    df["p_severe"] = P[:, 2]
    df["fixed_accept"] = (df["agree"] >= tau) & (df["majority_verified"] == 1)
    df["critic_accept"] = q > df["r_defer"].to_numpy()
    wrong, sev = df["correct"] == 0, df["severe"] == 1

    rows = []
    for dim, (obs, g) in groups(df).items():
        for name, idx in df.groupby(g.values).groups.items():
            d = df.loc[idx]; w, s = d["correct"] == 0, d["severe"] == 1
            r = {"dimension": dim, "group": name, "observable": obs, "n": len(d)}
            if len(d) < min_n:
                rows.append({**r, "suppressed": True}); continue
            rows.append({**r, "suppressed": False, "error_rate": w.mean(), "severe": int(s.sum()),
                         "fixed_coverage": d["fixed_accept"].mean(),
                         "fixed_wrong_auto": int((w & d["fixed_accept"]).sum()),
                         "fixed_severe_auto": int((s & d["fixed_accept"]).sum()),
                         "critic_coverage": d["critic_accept"].mean(),
                         "critic_wrong_auto": int((w & d["critic_accept"]).sum()),
                         "critic_severe_auto": int((s & d["critic_accept"]).sum()),
                         "critic_pred_wrong": d["p_wrong"].mean(), "critic_pred_severe": d["p_severe"].mean()})
    grp = pd.DataFrame(rows)

    # why: one cause per wrong majority answer
    by_id = {str(d["patient_id"]): d for d in dec}
    df["cause"] = None
    for i in df.index[wrong]:
        pid = df.at[i, "patient_id"]
        df.at[i, "cause"] = cause_of(by_id[pid], _ref_facts(lab.loc[pid]))
    cz = df[wrong].groupby("cause").agg(
        wrong=("cause", "size"), severe=("severe", "sum"),
        fixed_automated=("fixed_accept", "sum"), critic_automated=("critic_accept", "sum"),
        critic_automated_severe=("severe", lambda s: int((s.astype(bool) & df.loc[s.index, "critic_accept"]).sum())),
    ).reset_index().sort_values("wrong", ascending=False)

    # when: material errors per fact at the first attempt and after the retry (runs, not patients)
    st = Counter()
    for d in dec:
        pid = str(d["patient_id"])
        if pid not in lab.index:
            continue
        ref = _ref_facts(lab.loc[pid])
        for s in d["samples"]:
            if not s.get("episodes"):
                continue
            for stage, ep in (("first_attempt", s["episodes"][0]), ("after_retry", s["episodes"][-1])):
                f = ep.get("facts") or {}
                st[(stage, "runs")] += 1
                for k, side in material_errors(f, ref) if f else []:
                    st[(stage, k if side is None else f"{k} ({side})")] += 1
    keys = sorted({k for (_, k) in st if k != "runs"})
    stages = pd.DataFrame([{"fact": k, "first_attempt": st[("first_attempt", k)], "after_retry": st[("after_retry", k)]}
                           for k in keys]).sort_values("first_attempt", ascending=False)
    stages["fixed_by_retry"] = 1 - stages["after_retry"] / stages["first_attempt"].replace(0, np.nan)
    stages.attrs["runs"] = st[("first_attempt", "runs")]

    # predictability
    edges = [0, .01, .02, .05, .1, .2, .5, 1.0001]
    b = pd.cut(df["p_wrong"], edges, right=False)
    cal = df.groupby(b, observed=False).agg(n=("p_wrong", "size"), predicted=("p_wrong", "mean"),
                                            observed=("correct", lambda c: 1 - c.mean() if len(c) else np.nan),
                                            wrong=("correct", lambda c: int((c == 0).sum())),
                                            severe=("severe", "sum")).reset_index()
    cal["bin"] = cal["p_wrong"].astype(str); cal = cal.drop(columns="p_wrong")
    order = np.argsort(-df["p_wrong"].to_numpy(), kind="stable")
    top = lambda frac, y: float(y.to_numpy()[order[:int(round(frac * len(df)))]].sum() / max(y.sum(), 1))
    summ = {"patients": len(df), "wrong": int(wrong.sum()), "severe": int(sev.sum()),
            "auroc_wrong": auroc(df["p_wrong"], wrong), "auroc_severe": auroc(df["p_severe"], sev),
            "share_wrong_in_top5pct_risk": top(.05, wrong), "share_wrong_in_top10pct_risk": top(.10, wrong),
            "share_severe_in_top5pct_risk": top(.05, sev), "share_severe_in_top10pct_risk": top(.10, sev),
            "critic_automated_wrong_by_cause": df[wrong & df["critic_accept"]]["cause"].value_counts().to_dict(),
            "critic_automated_wrong_by_answer": df[wrong & df["critic_accept"]]["majority"].value_counts().to_dict(),
            "runs": stages.attrs["runs"], "min_group_n": min_n}
    return df, grp, cz, stages, cal, summ


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--run", required=True)
    ap.add_argument("--db", default=default_db())
    ap.add_argument("--min-n", type=int, default=20, help="suppress groups with fewer patients")
    a = ap.parse_args()
    base = Path(a.labels_dir); run = base / "runs" / a.run
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = [json.loads(l) for l in (run / "decisions.jsonl").open() if l.strip()]
    ctx = record_context(a.db, labels)
    _, grp, cz, stages, cal, summ = error_map(dec, labels, ctx, min_n=a.min_n)
    grp.to_csv(run / "error_map_groups.csv", index=False)
    cz.to_csv(run / "error_map_causes.csv", index=False)
    stages.to_csv(run / "error_map_stages.csv", index=False)
    cal.to_csv(run / "error_map_calibration.csv", index=False)
    (run / "error_map_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
    print(grp.to_string(index=False), "\n"); print(cz.to_string(index=False), "\n")
    print(stages.to_string(index=False), "\n"); print(cal.to_string(index=False), "\n")
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
