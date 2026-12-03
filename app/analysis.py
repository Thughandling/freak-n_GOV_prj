"""화면과 분석 에이전트가 함께 쓰는 진단 계산·지도 생성 함수."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from category_map import Cell, full_map_svg, issue_zoom_svg
from data_access import STATUS_COLORS

CITIES = ["구리시", "양산시", "보령시", "순천시"]
ALL_CITIES = "4개 시 전체"
ALL_ISSUES = "전체 이슈"
HEAT_COLORS = ["#052b57", "#346fb2", "#bacbde", "#e6e8ea"]
SELECTED_DATA_COLOR = "#c78500"
TOP_PRIORITY_COLOR = "#ab2b36"
SELECTED_CATEGORY_COLOR = "#228738"
STATUS_HEX = {name: "#%02x%02x%02x" % tuple(rgba[:3]) for name, rgba in STATUS_COLORS.items()}
STATUS_TEXT = {"충족": "#FFFFFF", "보강 필요": "#131416", "확보 검토": "#131416"}
GROUP_COLORS = {"즉시 확보": "#228738", "협의 후 확보": "#c78500", "연계 검토": "#0b78cb", "중장기 검토": "#8a949e"}
IMPORTANCE_SCORE = {"상": 3, "중": 2, "하": 1}
BASE_THRESHOLD = 0.60  # 필요 데이터(KSA 지표) 보유 판정 기준값(가정)
BASE_RATIO = 0.67


def heat_cell(count: int, multiplier: int) -> Cell:
    if count >= 30 * multiplier:
        return Cell(HEAT_COLORS[0], f"{count:,}건", "#FFFFFF")
    if count >= 15 * multiplier:
        return Cell(HEAT_COLORS[1], f"{count:,}건", "#FFFFFF")
    if count >= 1:
        return Cell(HEAT_COLORS[2], f"{count:,}건", "#131416")
    return Cell(HEAT_COLORS[3], "0건", "#58616a")


def status_cell(row: pd.Series) -> Cell:
    status = str(row["status"])
    text = f"{status} {int(row['held_count'])}/{int(row['need_count'])}" if "held_count" in row else ("충족" if status == "충족" else f"{status} {row['gap_index']:.2f}")
    return Cell(STATUS_HEX[status], text, STATUS_TEXT[status])


def status_map(diagnosis_city: pd.DataFrame, top_keys: list[tuple[str, str]], selected: tuple[str, str] | None, notes: bool = False) -> str:
    cells = {(row.goal, row.issue): status_cell(pd.Series(row._asdict())) for row in diagnosis_city.itertuples()}
    goal_notes = issue_notes = None
    if notes:  # 머리 박스에 목표별·이슈별 충족 카테고리 수
        ok = diagnosis_city.assign(_ok=diagnosis_city["status"].eq("충족"))
        goal_notes = {g: f"충족 {int(v.sum())}/{len(v)}" for g, v in ok.groupby("goal")["_ok"]}
        issue_notes = {i: f"{int(v.sum())}/{len(v)}" for i, v in ok.groupby("issue")["_ok"]}
    outlines = {key: (TOP_PRIORITY_COLOR, 4) for key in top_keys}
    if selected is not None:
        outlines[selected] = (SELECTED_CATEGORY_COLOR, 7)
    return full_map_svg(
        cells,
        outlines,
        highlight_goal=selected[0] if selected else None,
        highlight_issue=selected[1] if selected else None,
        goal_notes=goal_notes,
        issue_notes=issue_notes,
    )


def status_zoom(diagnosis_city: pd.DataFrame, needs_city: pd.DataFrame, issue: str, selected_goal: str | None) -> str:
    cells: dict[str, Cell] = {}
    for row in diagnosis_city[diagnosis_city["issue"].eq(issue)].itertuples():
        base = status_cell(pd.Series(row._asdict()))
        lines = [f"필요 {row.need_count}종 중 {row.held_count}종 보유 · 중요도 {row.importance}"]
        subset = needs_city[needs_city["goal"].eq(row.goal) & needs_city["issue"].eq(issue)]
        for need in subset.itertuples():
            mark = "보유" if need.held else "없음"
            lines.append(f"{mark} · {need.need_name}")
        cells[str(row.goal)] = Cell(base.fill, base.text, base.text_color, lines)
    outlines = {selected_goal: (SELECTED_CATEGORY_COLOR, 7)} if selected_goal else {}
    return issue_zoom_svg(issue, cells, outlines, "카드 색상: 진단 상태 · 목록: 자문 확정 필요 데이터와 보유 여부(KSA 지표 기준, 유사도 0.60 이상 가정)")


def score_bar_data(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "지수": ["공백지수", "보유 비율", "정책 중요도", "우선순위 점수"],
            "점수": [
                row["gap_index"] * 100,
                row["held_ratio"] * 100,
                IMPORTANCE_SCORE[str(row["importance"])] / 3 * 100,
                row["priority_score"] / 3 * 100,
            ],
        }
    )


def ranked_diagnosis(diagnosis: pd.DataFrame, city: str) -> pd.DataFrame:
    scope = diagnosis if city == ALL_CITIES else diagnosis[diagnosis["city"].eq(city)]
    scope = scope.copy()
    scope["label"] = (scope["city"] + " " + scope["category"]) if city == ALL_CITIES else scope["category"]
    gap = scope[scope["gap_index"].gt(0)].sort_values(
        ["priority_score", "importance_score", "gap_index", "missing_count", "city"],
        ascending=[False, False, False, False, True],
        kind="stable",
    )
    rest = scope[~scope.index.isin(gap.index)]
    ordered = pd.concat([gap, rest], ignore_index=True)
    ordered["rank"] = 0
    ordered.loc[: len(gap) - 1, "rank"] = np.arange(1, len(gap) + 1)
    if city != ALL_CITIES:
        ordered["rank"] = ordered["priority_rank"]
    return ordered


def scenario_calculation(
    needs: pd.DataFrame,
    diagnosis: pd.DataFrame,
    secure_rate: int,
    ratio: float,
    threshold: float,
) -> pd.DataFrame:
    result = needs.merge(diagnosis[["city", "category", "priority_group"]], how="left", on=["city", "category"])
    result["scenario_held"] = result["match_similarity"].round(2).ge(round(threshold, 2) - 1e-9)
    immediate = result["priority_group"].eq("즉시 확보")
    if secure_rate > 0:
        for _, part in result[immediate & ~result["scenario_held"]].groupby(["city", "category"]):
            take = math.ceil(len(part) * secure_rate / 100)
            chosen = part.sort_values("match_similarity", ascending=False).index[:take]
            result.loc[chosen, "scenario_held"] = True
    per_category = result.groupby(["city", "category"]).agg(
        need_count=("need_name", "size"),
        held_count=("scenario_held", "sum"),
    )
    per_category["held_ratio"] = per_category["held_count"] / per_category["need_count"]
    per_category["gap_index"] = 1 - per_category["held_ratio"]
    per_category["status"] = np.where(
        per_category["held_count"].eq(0),
        "확보 검토",
        np.where(per_category["held_ratio"] + 1e-9 >= round(ratio, 2) - 0.005, "충족", "보강 필요"),
    )
    return per_category.reset_index()


