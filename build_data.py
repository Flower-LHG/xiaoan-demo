# -*- coding: utf-8 -*-
"""构建「小安 · 纵向推演 Demo」的数据文件。

读取：
  - 数据/CHARLS文档/CHARLS真数据/panel_v1.csv（真实 CHARLS 四波面板）
  - 实验/实验10_真实数据500人/pilot500.json（留出 500 人）
  - 实验 10/11/13/15 的模型预测 jsonl

输出：
  - demo_data.json
  - data.js（window.DEMO_DATA = ...，供 index.html 直接双击打开）

运行：
  python xiaoan_demo/build_data.py
"""
from __future__ import annotations

import json
import math
import sys
import io
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent

PANEL = ROOT / "数据" / "CHARLS文档" / "CHARLS真数据" / "panel_v1.csv"
PILOT = ROOT / "实验" / "实验10_真实数据500人" / "pilot500.json"
DS_T2 = ROOT / "实验" / "实验10_真实数据500人" / "exp500_deepseek_hist.jsonl"
QWEN_T2 = ROOT / "实验" / "实验10_真实数据500人" / "exp500_qwen_hist.jsonl"
GLM_T2 = ROOT / "实验" / "实验15_GLM第三家" / "glm_hist.jsonl"
DS_ROLLOUT = ROOT / "实验" / "实验11_回灌实验" / "rollout500_deepseek.jsonl"
DS_STEP3 = ROOT / "实验" / "实验13_第三步与认知" / "step3_deepseek.jsonl"

GROUPS = ["已婚同住", "丧偶非独居", "丧偶独居", "其他"]
MAJOR = {"已婚同住", "丧偶非独居", "丧偶独居"}
TRANSITIONS = [
    ("t1t2", "r1cesd10", "r2cesd10", "2011 → 2013"),
    ("t2t3", "r2cesd10", "r3cesd10", "2013 → 2015"),
    ("t3t4", "r3cesd10", "r4cesd10", "2015 → 2018"),
]
RECALL_TRANSITIONS = [
    ("t1t2", "r1imrc", "r2imrc"),
    ("t2t3", "r2imrc", "r3imrc"),
    ("t3t4", "r3imrc", "r4imrc"),
]
Q_GRID = np.linspace(0.0, 1.0, 101)
DEFAULT_ID = None  # None -> use the first case; set to a valid respondent ID if desired

# 论文（最新版2）表 III 给出的训练集组内参数：2011→2013。
# Demo 的第一段转移直接采用论文参数，因此可精确复现 500 人留出集 MAE = 3.99。
PAPER_T1 = {
    "已婚同住": {"mu_t": 8.04, "mu_n": 7.75, "b": 0.461},
    "丧偶非独居": {"mu_t": 10.73, "mu_n": 9.30, "b": 0.440},
    "丧偶独居": {"mu_t": 10.18, "mu_n": 8.88, "b": 0.417},
    "其他": {"mu_t": 9.74, "mu_n": 8.42, "b": 0.417},
}


def canon(group: str) -> str:
    return group if group in MAJOR else "其他"


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def qlist(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.quantile(values, Q_GRID)]


def fit_group(df: pd.DataFrame, xcol: str, ycol: str, fixed: dict | None = None) -> dict:
    """按组估计两参数规则，并保存残差的经验分位数。"""
    out = {}
    for g in GROUPS:
        sub = df[df["group"] == g]
        x = sub[xcol].to_numpy(float)
        y = sub[ycol].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if fixed is not None:
            mu_t = fixed[g]["mu_t"]
            mu_n = fixed[g]["mu_n"]
            b = fixed[g]["b"]
            source = "论文表 III（训练集）"
        else:
            mu_t = float(x.mean())
            mu_n = float(y.mean())
            b = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
            source = "demo 训练集复估（剔除 500 人）"
        pred = mu_n + b * (x - mu_t)
        resid = y - pred
        out[g] = {
            "n": int(len(x)),
            "mu_t": round(mu_t, 4),
            "mu_n": round(mu_n, 4),
            "b": round(b, 4),
            "sd_x": round(float(x.std(ddof=0)), 4),
            "sd_y": round(float(y.std(ddof=0)), 4),
            "resid_sd": round(float(resid.std(ddof=0)), 4),
            "resid_median": round(float(np.median(resid)), 4),
            "q": qlist(resid),
            "source": source,
        }
    return out


def rank_auc(y_bin: np.ndarray, score: np.ndarray) -> float | None:
    """Mann–Whitney AUC，带并列平均秩。"""
    y_bin = np.asarray(y_bin, int)
    score = np.asarray(score, float)
    n1 = int((y_bin == 1).sum())
    n0 = int((y_bin == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = pd.Series(score).rank().to_numpy()
    return float((r[y_bin == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def corr(a, b) -> float:
    return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


def predict_rule(params: dict, series: str, group: str, y0: float, steps: int = 3) -> list[float]:
    """规则闭卷链：只用上一步自己的预测。series = 'cesd' 或 'recall'。"""
    p = float(np.clip(y0, 0, 30 if series == "cesd" else 10))
    out = []
    for j in range(steps):
        key = ["t1t2", "t2t3", "t3t4"][j]
        par = params[key][group]
        p = par["mu_n"] + par["b"] * (p - par["mu_t"])
        p = float(np.clip(p, 0, 30 if series == "cesd" else 10))
        out.append(round(p, 2))
    return out


def main() -> None:
    panel = pd.read_csv(PANEL, dtype={"ID": str})
    panel["group"] = panel["组"].map(canon)
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))
    for p in pilot:
        p["id"] = str(p["id"])
        p["group_c"] = canon(p["group"])
    pids = {p["id"] for p in pilot}

    train = panel[~panel["ID"].isin(pids)].copy()
    test = panel[panel["ID"].isin(pids)].copy()
    assert len(test) == len(pilot) == 500, (len(test), len(pilot))

    # ---------- 1. CES-D 参数（三段转移） ----------
    params = {}
    for key, xcol, ycol, label in TRANSITIONS:
        fixed = PAPER_T1 if key == "t1t2" else None
        params[key] = fit_group(train, xcol, ycol, fixed)
        params[key]["_label"] = label

    # ---------- 2. 词语记忆参数 ----------
    recall_params = {}
    for key, xcol, ycol in RECALL_TRANSITIONS:
        recall_params[key] = fit_group(train, xcol, ycol, None)

    # ---------- 3. LLM 预测 ----------
    ds_t2 = {str(x["id"]): x["pred"] for x in read_jsonl(DS_T2)}
    qwen_t2 = {str(x["id"]): x["pred"] for x in read_jsonl(QWEN_T2)}
    glm_t2 = {str(x["id"]): x["pred"] for x in read_jsonl(GLM_T2)}
    ds_roll = {str(x["id"]): x for x in read_jsonl(DS_ROLLOUT)}
    ds_step3 = {str(x["id"]): x for x in read_jsonl(DS_STEP3)}

    # 真实记忆分（可能缺失）
    recall_actual = {
        str(row["ID"]): [None if pd.isna(row[c]) else int(row[c]) for c in ["r1imrc", "r2imrc", "r3imrc", "r4imrc"]]
        for _, row in test.iterrows()
    }

    # ---------- 4. 组装 500 个真实案例 ----------
    cases = []
    for p in pilot:
        cid = p["id"]
        t = [float(p["t1"]), float(p["t2"]), float(p["t3"]), float(p["t4"])]
        g = p["group_c"]
        rule = predict_rule(params, "cesd", g, t[0], 3)
        rec = recall_actual.get(cid, [None, None, None, None])
        recall_rule = predict_rule(recall_params, "recall", g, rec[0], 3) if rec[0] is not None else None
        ds2 = ds_t2.get(cid)
        r3 = ds_roll.get(cid, {})
        s3 = ds_step3.get(cid, {})
        # DeepSeek 闭卷链：t1 真值 → 单步猜 t2 → 用自己 t2 猜 t3 → 用自己 t3 猜 t4
        ds_chain = [
            int(t[0]),
            int(ds2) if ds2 is not None else None,
            int(r3.get("free")) if r3.get("free") is not None else None,
            int(s3.get("free3")) if s3.get("free3") is not None else None,
        ]
        cases.append({
            "id": cid,
            "group": g,
            "groupRaw": p["group"],
            "age": p.get("age"),
            "sex": p.get("sex"),
            "hukou": p.get("hukou"),
            "edu": p.get("edu"),
            "marital": p.get("marital"),
            "living": p.get("living"),
            "hhsize": p.get("hhsize"),
            "t": [int(x) for x in t],
            "rule": rule,
            "recall": rec,
            "recallRule": recall_rule,
            "ds2": None if ds2 is None else int(ds2),
            "qwen2": int(qwen_t2[cid]) if cid in qwen_t2 else None,
            "glm2": int(glm_t2[cid]) if cid in glm_t2 else None,
            "dsChain": ds_chain,
        })

    # ---------- 5. 指标 ----------
    y1 = np.array([c["t"][0] for c in cases], float)
    y2 = np.array([c["t"][1] for c in cases], float)
    y3 = np.array([c["t"][2] for c in cases], float)
    y4 = np.array([c["t"][3] for c in cases], float)
    grp = [c["group"] for c in cases]
    rule2 = np.array([params["t1t2"][g]["mu_n"] + params["t1t2"][g]["b"] * (y1[i] - params["t1t2"][g]["mu_t"]) for i, g in enumerate(grp)])
    rule2 = np.clip(rule2, 0, 30)
    mean2 = np.array([params["t1t2"][g]["mu_n"] for g in grp])
    dtrue = y2 - y1
    dpred = rule2 - y1

    z = dtrue != 0
    auc_rule = rank_auc((dtrue[z] > 0).astype(int), dpred[z])
    ds_preds = np.array([c["ds2"] for c in cases], float)
    qw_preds = np.array([c["qwen2"] for c in cases], float)
    glm_preds = np.array([c["glm2"] for c in cases], float)
    auc_ds = rank_auc((dtrue > 0).astype(int), ds_preds - y1)
    auc_qw = rank_auc((dtrue > 0).astype(int), qw_preds - y1)
    auc_glm = rank_auc((dtrue > 0).astype(int), glm_preds - y1)

    acc = {}
    for th in (1, 3, 7):
        m = np.abs(dtrue) >= th
        acc[str(th)] = round(float(np.mean((dpred[m] > 0) == (dtrue[m] > 0))), 4)

    # 各步误差：规则闭卷链、DeepSeek 闭卷链、LOCF（每步用真实上一期）
    def step_metrics(preds_by_wave):
        out = {}
        for k, actual in zip(["t2", "t3", "t4"], [y2, y3, y4]):
            p = np.array([c[k] for c in cases], float)
            out[k] = round(mae(actual, p), 3)
        return out

    rule_steps = {"t2": round(mae(y2, [c["rule"][0] for c in cases]), 3),
                  "t3": round(mae(y3, [c["rule"][1] for c in cases]), 3),
                  "t4": round(mae(y4, [c["rule"][2] for c in cases]), 3)}
    ds_steps = {"t2": round(mae(y2, [c["dsChain"][1] for c in cases]), 3),
                "t3": round(mae(y3, [c["dsChain"][2] for c in cases]), 3),
                "t4": round(mae(y4, [c["dsChain"][3] for c in cases]), 3)}
    locf_steps = {"t2": round(mae(y2, y1), 3), "t3": round(mae(y3, y2), 3), "t4": round(mae(y4, y3), 3)}
    # 真正闭卷的“照抄上期”：之后拿不到新测量，只能一直用 2011 年的分数
    locf_closed_steps = {"t2": round(mae(y2, y1), 3), "t3": round(mae(y3, y1), 3), "t4": round(mae(y4, y1), 3)}
    # 闭卷照抄：只用自己的上一步预测（即永远停在 2011 年的分数）
    locf_closed_steps = {"t2": round(mae(y2, y1), 3), "t3": round(mae(y3, y1), 3), "t4": round(mae(y4, y1), 3)}

    # 分组指标
    by_group = {}
    for g in GROUPS:
        idx = [i for i, x in enumerate(grp) if x == g]
        if not idx:
            continue
        yt = y2[idx]
        yp = rule2[idx]
        yp_ds = ds_preds[idx]
        by_group[g] = {
            "n": len(idx),
            "y1_mean": round(float(y1[idx].mean()), 2),
            "y2_mean": round(float(yt.mean()), 2),
            "rule_mae": round(mae(yt, yp), 3),
            "locf_mae": round(mae(yt, y1[idx]), 3),
            "ds_mae": round(mae(yt, yp_ds), 3),
            "ds_gap": round(float(yp_ds.mean() - yt.mean()), 2),
            "rule_pred_mean": round(float(yp.mean()), 2),
        }

    # 记忆指标（仅在有真实值的样本上）
    rec_pairs = [(c["recall"][j + 1], c["recallRule"][j]) for c in cases for j in range(3)
                 if c["recall"][j + 1] is not None and c["recallRule"] is not None]
    rec_mae = round(mae([a for a, _ in rec_pairs], [b for _, b in rec_pairs]), 3) if rec_pairs else None

    metrics = {
        "n_test": len(cases),
        "n_train": len(train),
        "single_step": {
            "rule": {"mae": round(mae(y2, rule2), 3), "rmse": round(rmse(y2, rule2), 3), "r": round(corr(y2, rule2), 3)},
            "locf": {"mae": round(mae(y2, y1), 3), "rmse": round(rmse(y2, y1), 3), "r": round(corr(y2, y1), 3)},
            "group_mean": {"mae": round(mae(y2, mean2), 3), "rmse": round(rmse(y2, mean2), 3)},
            "deepseek": {"mae": round(mae(y2, ds_preds), 3), "gap": round(float(ds_preds.mean() - y2.mean()), 2), "r": round(corr(y2, ds_preds), 3)},
            "qwen": {"mae": round(mae(y2, qw_preds), 3), "gap": round(float(qw_preds.mean() - y2.mean()), 2), "r": round(corr(y2, qw_preds), 3)},
            "glm": {"mae": round(mae(y2, glm_preds), 3), "gap": round(float(glm_preds.mean() - y2.mean()), 2), "r": round(corr(y2, glm_preds), 3)},
        },
        "direction": {
            "rule_auc": round(auc_rule, 4) if auc_rule is not None else None,
            "rule_auc_n": int(z.sum()),
            "ds_auc": round(auc_ds, 4) if auc_ds is not None else None,
            "qwen_auc": round(auc_qw, 4) if auc_qw is not None else None,
            "glm_auc": round(auc_glm, 4) if auc_glm is not None else None,
            "rule_acc": acc,
        },
        "by_group": by_group,
        "steps": {"rule": rule_steps, "deepseek": ds_steps, "locf": locf_steps, "locf_closed": locf_closed_steps},
        "recall_rule_mae_demo": rec_mae,
        "paper": {
            "rule_mae": 3.99,
            "locf_mae": 4.79,
            "group_mean_mae": 4.80,
            "ds_mae": 5.02,
            "qwen_mae": 5.28,
            "glm_mae": 5.16,
            "rule_auc": 0.800,
            "ds_auc": 0.584,
            "qwen_auc": 0.394,
            "glm_auc": 0.565,
            "acc_1": 0.72,
            "acc_3": 0.78,
            "acc_7": 0.89,
            "ds_k": 0.890,
            "qwen_k": 1.062,
            "same_input_beta": 0.432,
            "ds_kb": 1.91,
            "qwen_kb": 2.21,
            "glm_kb": 1.74,
            "ds_gap": 2.19,
            "qwen_gap": 2.33,
            "glm_gap": 2.52,
        },
    }

    # 清理参数里的内部 key
    for key in params:
        params[key].pop("_label", None)

    data = {
        "meta": {
            "title": "小安 · 纵向推演 Demo",
            "generated": "2026-12-15",
            "default_id": DEFAULT_ID or cases[0]["id"],
            "groups": GROUPS,
            "threshold": 15,
            "waves": ["2011", "2013", "2015", "2018"],
            "train_n": int(len(train)),
            "test_n": 500,
            "panel_n": int(len(panel)),
            "note": "第一段转移（2011→2013）采用论文表 III 的训练集参数；第二、三段转移与词语记忆参数用剔除 500 人后的 9,292 人训练集复估。",
        },
        "params": params,
        "recallParams": recall_params,
        "metrics": metrics,
        "cases": cases,
    }

    (DEMO_DIR / "demo_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    js = "window.DEMO_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (DEMO_DIR / "data.js").write_text(js, encoding="utf-8")

    print("=== demo 数据生成完成 ===")
    print(f"panel={len(panel)}  train={len(train)}  test={len(cases)}")
    print("单步 2011→2013：", json.dumps(metrics["single_step"], ensure_ascii=False))
    print("方向：", json.dumps(metrics["direction"], ensure_ascii=False))
    print("分组：", json.dumps(metrics["by_group"], ensure_ascii=False))
    print("各步：", json.dumps(metrics["steps"], ensure_ascii=False))
    print("记忆规则 MAE（demo 复算）:", rec_mae)
    print("参数：")
    for key in ["t1t2", "t2t3", "t3t4"]:
        print(" ", key)
        for g in GROUPS:
            v = params[key][g]
            print(f"    {g}: n={v['n']} mu_t={v['mu_t']} mu_n={v['mu_n']} b={v['b']} resid_sd={v['resid_sd']}")
    print("recall params:")
    for key in ["t1t2", "t2t3", "t3t4"]:
        print(" ", key, {g: (recall_params[key][g]["n"], recall_params[key][g]["mu_t"], recall_params[key][g]["mu_n"], recall_params[key][g]["b"]) for g in GROUPS})
    print("默认案例：", next(c for c in cases if c["id"] == (DEFAULT_ID or cases[0]["id"])))


if __name__ == "__main__":
    main()


