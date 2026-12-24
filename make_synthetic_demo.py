# -*- coding: utf-8 -*-
"""Generate the public synthetic case bank for 小安 Demo.

The 500 cases written by this script are **synthetic**, not CHARLS respondents.
The aggregate parameters, residual quantiles, and reported metrics come from
the paper's real CHARLS 500-person hold-out analysis, stored in
``synthetic_meta.json``.

Run:
    python make_synthetic_demo.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
META_PATH = HERE / "synthetic_meta.json"
OUT_JSON = HERE / "demo_data.json"
OUT_JS = HERE / "data.js"
GROUPS = ["已婚同住", "丧偶非独居", "丧偶独居", "其他"]
TRANSITIONS = ["t1t2", "t2t3", "t3t4"]
GROUPS_COUNTS = {"已婚同住": 200, "丧偶非独居": 150, "丧偶独居": 100, "其他": 50}
K = 0.89
GAP = 2.19
SEED = 20261224


def clip(v, lo=0.0, hi=30.0):
    return float(min(hi, max(lo, v)))


def rule_path(params, group, y0):
    out = []
    p = float(y0)
    for tr in TRANSITIONS:
        q = params[tr][group]
        p = q["mu_n"] + q["b"] * (p - q["mu_t"])
        p = clip(p)
        out.append(round(p, 2))
    return out


def llm_path(params, group, y0):
    out = []
    p = float(y0)
    for tr in TRANSITIONS:
        q = params[tr][group]
        p = q["mu_n"] + K * (p - q["mu_t"]) + GAP
        p = clip(p)
        out.append(int(round(p)))
    return out


def make_series(rng, params, group):
    """Simulate a four-wave CES-D series from the aggregate two-parameter rule."""
    q1 = params["t1t2"][group]
    t1 = int(np.clip(round(rng.normal(q1["mu_t"], q1["sd_x"])), 0, 30))
    vals = [t1]
    for tr in TRANSITIONS:
        q = params[tr][group]
        p = q["mu_n"] + q["b"] * (vals[-1] - q["mu_t"]) + rng.normal(0, q["resid_sd"])
        vals.append(int(np.clip(round(p), 0, 30)))
    return vals


def make_recall(rng, params, group):
    q1 = params["t1t2"][group]
    vals = [int(np.clip(round(rng.normal(q1["mu_t"], q1["sd_x"])), 0, 10))]
    for tr in TRANSITIONS:
        q = params[tr][group]
        p = q["mu_n"] + q["b"] * (vals[-1] - q["mu_t"]) + rng.normal(0, q["resid_sd"])
        vals.append(int(np.clip(round(p), 0, 10)))
    return vals


def demographics(rng, group):
    age = int(rng.integers(45, 90))
    sex = rng.choice(["男", "女"], p=[0.48, 0.52])
    hukou = rng.choice(["农业", "非农业", "统一居民户口"], p=[0.55, 0.40, 0.05])
    edu = rng.choice(
        ["未上过学", "小学未毕业", "初中", "高中", "中专", "大专"],
        p=[0.22, 0.25, 0.30, 0.15, 0.04, 0.04],
    )
    family = int(rng.integers(1, 7))
    living = f"与 {family} 名家人同住"
    hhsize = family + 1

    if group == "已婚同住":
        marital = "已婚"
    elif group == "丧偶非独居":
        marital = "丧偶"
    elif group == "丧偶独居":
        marital = "丧偶"
        living = "独居"
        hhsize = 1
    else:
        marital = rng.choice(
            ["离异", "未婚", "已婚但暂未与配偶同住", "分居"],
            p=[0.30, 0.20, 0.35, 0.15],
        )
        if rng.random() < 0.45:
            living = "独居"
            hhsize = 1
    return {
        "age": age,
        "sex": str(sex),
        "hukou": str(hukou),
        "edu": str(edu),
        "marital": str(marital),
        "living": living,
        "hhsize": hhsize,
    }


def make_case(rng, params, recall_params, group, i, gaps):
    t = make_series(rng, params, group)
    rule = rule_path(params, group, t[0])
    if rng.random() < 0.05:
        recall = [None, None, None, None]
        recall_rule = None
    else:
        recall = make_recall(rng, recall_params, group)
        recall_rule = rule_path(recall_params, group, recall[0])
    demo = demographics(rng, group)

    def noisy_pred(gap):
        return int(np.clip(round(rule[0] + gap + rng.normal(0, 4.0)), 0, 30))

    return {
        "id": f"SYN{i:06d}",
        "group": group,
        "groupRaw": group,
        "age": demo["age"],
        "sex": demo["sex"],
        "hukou": demo["hukou"],
        "edu": demo["edu"],
        "marital": demo["marital"],
        "living": demo["living"],
        "hhsize": demo["hhsize"],
        "t": t,
        "rule": rule,
        "recall": recall,
        "recallRule": recall_rule,
        "ds2": noisy_pred(gaps["deepseek"]),
        "qwen2": noisy_pred(gaps["qwen"]),
        "glm2": noisy_pred(gaps["glm"]),
        "dsChain": llm_path(params, group, t[0]),
    }


def main():
    base = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta = base["meta"]
    params = base["params"]
    recall_params = base["recallParams"]
    metrics = base["metrics"]
    rng = np.random.default_rng(SEED)
    paper = metrics.get("paper", {})
    gaps = {
        "deepseek": paper.get("ds_gap", 2.19),
        "qwen": paper.get("qwen_gap", 2.33),
        "glm": paper.get("glm_gap", 2.52),
    }

    cases = []
    n = 1
    for group in GROUPS:
        for _ in range(GROUPS_COUNTS[group]):
            cases.append(make_case(rng, params, recall_params, group, n, gaps))
            n += 1

    meta["default_id"] = cases[0]["id"]
    meta["case_count"] = len(cases)
    metrics["synthetic_cases"] = True
    metrics["source_note"] = "Metrics and parameters are from the paper's real CHARLS 500-person hold-out; case-level values are synthetic."

    demo = {
        "meta": meta,
        "params": params,
        "recallParams": recall_params,
        "metrics": metrics,
        "cases": cases,
    }
    OUT_JSON.write_text(json.dumps(demo, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_JS.write_text(
        "window.DEMO_DATA = " + json.dumps(demo, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT_JSON} and {OUT_JS}: {len(cases)} synthetic cases")
    print("group counts:", {g: sum(1 for c in cases if c["group"] == g) for g in GROUPS})


if __name__ == "__main__":
    main()
