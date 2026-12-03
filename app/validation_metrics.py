"""제안서 9~10쪽 성능평가 산식(혼동행렬, ROC·AUC, RMSE·R², 신뢰구간, 맥니마 검정)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

MODELS = ["키워드 일치", "SBERT 다국어", "multilingual-E5", "BGE-M3"]
TARGETS = {
    "판정 정확도": 0.90,
    "재현율": 0.85,
    "다중 매핑 F1": 0.80,
    "ROC·AUC": 0.85,
    "진단 일치율": 0.80,
    "RMSE": 0.15,
    "R²": 0.70,
    "소요시간 감소율": 0.30,
}


def predict(scores: np.ndarray, model: str, threshold: float) -> np.ndarray:
    # 키워드 일치는 사전 일치 여부(1/0)만 있으므로 기준값과 무관하다
    return scores >= (0.5 if model == "키워드 일치" else threshold)


def confusion(labels: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    labels = labels.astype(bool)
    return {
        "TP": int((predicted & labels).sum()),
        "FN": int((~predicted & labels).sum()),
        "FP": int((predicted & ~labels).sum()),
        "TN": int((~predicted & ~labels).sum()),
    }


def scores_from_confusion(cm: dict[str, int]) -> dict[str, float]:
    total = sum(cm.values())
    precision = cm["TP"] / (cm["TP"] + cm["FP"]) if cm["TP"] + cm["FP"] else 0.0
    recall = cm["TP"] / (cm["TP"] + cm["FN"]) if cm["TP"] + cm["FN"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "판정 정확도": (cm["TP"] + cm["TN"]) / total if total else 0.0,
        "정밀도": precision,
        "재현율": recall,
        "다중 매핑 F1": f1,
        "오연결률": cm["FP"] / (cm["FP"] + cm["TN"]) if cm["FP"] + cm["TN"] else 0.0,
    }


def roc_curve(labels: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-scores, kind="stable")
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    distinct = np.r_[np.where(np.diff(sorted_scores))[0], len(sorted_scores) - 1]
    tps = np.cumsum(sorted_labels)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0.0, tps / max(labels.sum(), 1)]
    fpr = np.r_[0.0, fps / max((1 - labels).sum(), 1)]
    thresholds = np.r_[1.0, sorted_scores[distinct]]
    return pd.DataFrame({"FPR": fpr, "TPR": tpr, "기준값": thresholds})


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    curve = roc_curve(labels, scores)
    return float(np.trapezoid(curve["TPR"], curve["FPR"]))


def model_scores(sample: pd.DataFrame, model: str, threshold: float) -> dict[str, float]:
    labels = sample["label"].to_numpy()
    scores = sample[model].to_numpy()
    result = scores_from_confusion(confusion(labels, predict(scores, model, threshold)))
    result["ROC·AUC"] = auc(labels, scores)
    return result


def bootstrap_ci(sample: pd.DataFrame, model: str, threshold: float, reps: int = 300, seed: int = 7) -> dict[str, tuple[float, float]]:
    """데이터 단위(같은 데이터의 후보 쌍을 묶어) 재표본추출한 95% 신뢰구간."""
    rng = np.random.default_rng(seed)
    groups = sample.groupby("sample_id").indices
    keys = list(groups)
    values: dict[str, list[float]] = {name: [] for name in ["판정 정확도", "재현율", "다중 매핑 F1", "ROC·AUC"]}
    labels_all = sample["label"].to_numpy()
    scores_all = sample[model].to_numpy()
    for _ in range(reps):
        picked = rng.choice(len(keys), size=len(keys), replace=True)
        index = np.concatenate([groups[keys[i]] for i in picked])
        labels, scores = labels_all[index], scores_all[index]
        result = scores_from_confusion(confusion(labels, predict(scores, model, threshold)))
        for name in ["판정 정확도", "재현율", "다중 매핑 F1"]:
            values[name].append(result[name])
        values["ROC·AUC"].append(auc(labels, scores))
    return {name: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for name, v in values.items()}


def mcnemar_p(sample: pd.DataFrame, model: str, baseline: str, threshold: float) -> float:
    """키워드 일치 대비 맥니마 검정(연속성 보정) p값."""
    labels = sample["label"].to_numpy().astype(bool)
    correct_model = predict(sample[model].to_numpy(), model, threshold) == labels
    correct_base = predict(sample[baseline].to_numpy(), baseline, threshold) == labels
    b = int((correct_model & ~correct_base).sum())
    c = int((~correct_model & correct_base).sum())
    if b + c == 0:
        return 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return float(math.erfc(math.sqrt(chi2 / 2)))


def diagnosis_scores(check: pd.DataFrame) -> dict[str, float]:
    estimated = check["first_gap"].to_numpy(dtype=float)
    confirmed = check["confirmed_gap"].to_numpy(dtype=float)
    rmse = float(np.sqrt(np.mean((estimated - confirmed) ** 2)))
    total = float(np.sum((confirmed - confirmed.mean()) ** 2))
    r2 = 1 - float(np.sum((confirmed - estimated) ** 2)) / total if total else 0.0
    agreement = float((check["first_status"] == check["confirmed_status"]).mean())
    return {"진단 일치율": agreement, "RMSE": rmse, "R²": r2}
