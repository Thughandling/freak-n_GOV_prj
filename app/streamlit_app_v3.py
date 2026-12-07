from __future__ import annotations

import base64
from pathlib import Path
import datetime as dt
import html
import json
import re
import time
import zlib

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from agent_engine import AgentAnswer, AgentEngine
from analysis import (
    ALL_CITIES,
    ALL_ISSUES,
    BASE_RATIO,
    BASE_THRESHOLD,
    CITIES,
    GROUP_COLORS,
    HEAT_COLORS,
    SELECTED_CATEGORY_COLOR,
    SELECTED_DATA_COLOR,
    STATUS_HEX,
    TOP_PRIORITY_COLOR,
    heat_cell,
    ranked_diagnosis,
    scenario_calculation,
    score_bar_data,
    status_cell,
    status_map,
    status_zoom,
)
from category_map import Cell, city_grid_svg, full_map_svg, issue_zoom_svg
from data_access import (
    DATA_DIR,
    GOALS,
    ISSUES,
    PRIORITY_GROUPS,
    STATUS_ORDER,
    SUMMARY_PATH,
    load_dashboard_data,
    validate_sources,
)
from validation_metrics import (
    MODELS,
    TARGETS,
    bootstrap_ci,
    confusion,
    diagnosis_scores,
    mcnemar_p,
    model_scores,
    predict,
    roc_curve,
)
from xlsx_export import to_xlsx
from city_compare import render_compare_page
from upload_page import render_upload_panel


st.set_page_config(
    page_title="지속가능발전 데이터 분류·진단 — B 디자인 데이터 포털형",
    page_icon=":material/dataset:",
    layout="wide",
)
# 브라우저 자동 번역 차단(12-07): 페이지 언어가 영어로 표시돼 있어 Chrome·Edge 번역이 켜지면 사용자가 친 질문과 도우미 답 글이 화면에서 바뀌어 보인다
# (예: 「뭔데」 → 「무슨데」). 서버가 받은 질문은 그대로이지만 화면 글이 달라지면 안 되므로 페이지를 한국어 · 번역 금지로 표시한다.
import streamlit.components.v1 as _stc  # noqa: E402
_stc.html("""<script>(function(){try{var d=window.parent.document;d.documentElement.lang='ko';d.documentElement.setAttribute('translate','no');
d.documentElement.classList.add('notranslate');if(!d.querySelector('meta[name="google"]')){var m=d.createElement('meta');m.name='google';m.content='notranslate';d.head.appendChild(m);}}catch(e){}})();</script>""", height=0)

try:  # 로컬 전용 모듈(공개 저장소에는 없음)
    import access_guard  # noqa: E402
except ImportError:
    access_guard = None
if access_guard is not None:
    access_guard.enforce()
elif __import__("os").environ.get("KLID_EXTERNAL") == "1":  # 로컬 모듈 없이 이 모드로 띄우면 열지 않는다
    st.error("이 화면을 열 수 없습니다(로컬 설정 모듈 없음).")
    st.stop()

CAPTURE_MODE = st.query_params.get("capture") == "1"

if CAPTURE_MODE:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"], [data-testid="stHeader"] { display: none; }
        [data-testid="stAppViewContainer"] > .stMain { margin-left: 0; }
        .stMainBlockContainer {
            max-width: 100%;
            padding: 0.35rem 0.7rem 0.4rem 0.7rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

NAV_ITEMS = ["종합 현황", "데이터 분류 현황", "공백 진단·확보 우선순위", "모델 검증", "진단 기준 시나리오", "산출물 점검", "자치시 비교", "데이터 업로드·반영"]
NAV_ICONS = {
    "종합 현황": ":material/dashboard: 종합 현황",
    "데이터 분류 현황": ":material/grid_view: 데이터 분류 현황",
    "공백 진단·확보 우선순위": ":material/troubleshoot: 공백 진단·확보 우선순위",
    "모델 검증": ":material/verified: 모델 검증",
    "진단 기준 시나리오": ":material/tune: 진단 기준 시나리오",
    "산출물 점검": ":material/fact_check: 산출물 점검",
    "자치시 비교": ":material/location_city: 자치시 비교",
    "데이터 업로드·반영": ":material/upload_file: 데이터 업로드·반영",
}
CHART_BLUE = "#1c589c"
CHART_ORANGE = "#c78500"
CHART_PURPLE = "#ab2b36"
ACCENT = "#8a5c00"
MODEL_COLORS = {"키워드 일치": "#8a949e", "SBERT 다국어": "#0b78cb", "multilingual-E5": "#1c589c", "BGE-M3": "#ab2b36"}
RESULT_COLORS = {"연결": "#1c589c", "검수 대상": "#c78500", "검수 후 연결": "#ffb114", "검수 후 제외": "#b1b8be", "제외": "#cdd1d5"}
DOMAIN_ORDER = ["인구·가구", "복지·돌봄", "보건·의료", "교육·문화", "환경·자원", "교통·이동", "안전", "기타"]
GOAL_LABEL_EXPR = (
    "datum.label == '환경보전 및 개선' ? ['환경보전 및', '개선'] : "
    "datum.label == '책임있는 자원 사용' ? ['책임있는', '자원 사용'] : datum.label"
)
VILLAGE_LEGEND = [
    ("충족 · 충족 인정 비율 이상", STATUS_HEX["충족"]),
    ("보강 필요 · 일부 보유", STATUS_HEX["보강 필요"]),
    ("확보 검토 · 보유 0종", STATUS_HEX["확보 검토"]),
    ("확보 우선 상위", TOP_PRIORITY_COLOR),
    ("선택 카테고리", SELECTED_CATEGORY_COLOR),
]


MACHINE_READABLE = ["CSV", "XLSX", "JSON", "XML", "API", "DB"]
# 자료 형태 3구분(12-02 「기계판독」 → 담당자가 아는 말과 기준으로): 표 형식 / 문서 형식 / 형식 정보 없음
FORM_GROUPS = [("표 형식 · 내려받아 바로 집계", "#1c589c"), ("문서 형식 · 표로 다시 옮겨야 함", "#c78500"), ("형식 정보 없음", "#b1b8be")]
FORM_RULE = ("표 형식 = CSV·엑셀(XLSX)·JSON·XML·API·DB, KOSIS 통계표(CSV·엑셀로 내려받기 가능) · "
             "문서 형식 = HWP·PDF · 형식 정보 없음 = 목록에 자료 형식이 「기타」이거나 비어 있음")


def form_chart(inventory: pd.DataFrame, height: int = 220) -> None:
    """자료 형태 막대: 형식별 건수 + 3구분 색. KOSIS 목록의 「기타」는 KOSIS 통계표로 표시."""
    f = inventory["form"].replace("", "미기재").where(~(inventory["source"].eq("KOSIS") & inventory["form"].isin(["기타", ""])), "KOSIS 통계표")
    form = f.value_counts().rename_axis("form").reset_index(name="데이터_건")
    form["구분"] = np.select([form["form"].isin(MACHINE_READABLE + ["KOSIS 통계표"]), form["form"].isin(["HWP", "PDF"])], [FORM_GROUPS[0][0], FORM_GROUPS[1][0]], FORM_GROUPS[2][0])
    order = list(form.sort_values("데이터_건", ascending=False)["form"])
    bars = alt.Chart(form).mark_bar(cornerRadiusEnd=4, height=14).encode(
        y=alt.Y("form:N", sort=order, title=None, axis=alt.Axis(labelLimit=170)),
        x=alt.X("데이터_건:Q", title=None),
        color=alt.Color("구분:N", scale=alt.Scale(domain=[g for g, _ in FORM_GROUPS], range=[c for _, c in FORM_GROUPS]), legend=alt.Legend(orient="top", title=None, labelLimit=260)),
        tooltip=[alt.Tooltip("form:N", title="자료 형식"), "데이터_건:Q", "구분:N"],
    )
    labels = alt.Chart(form).mark_text(align="left", dx=4, fontSize=11, color="#131416").encode(y=alt.Y("form:N", sort=order), x="데이터_건:Q", text="데이터_건:Q")
    st.altair_chart((bars + labels).properties(height=height))
    st.caption(FORM_RULE)


HELP_IMPORTANCE = "정책 중요도(가정, KSA와 확정 예정): KSA K-CSI 지표 매트릭스에서 이 카테고리에 '핵심' 지표가 하나라도 있으면 상(3점), 보조 지표만 있으면 중(2점), 지표가 없으면 하(1점)"
REASON_LABEL = {  # 분류되지 않은 사유: 옛 이름 → 담당자가 읽는 말
    "이슈 어휘 근거 없음": "주제를 알 수 있는 말이 없음",
    "어휘 근거는 있으나 의미 순위가 낮음": "주제가 분명하지 않음",
    "재정 일반(KSA 지표 근거로만 사용)": "예산·재정 자료",
    "업소 인허가 명부(주제 근거 약함)": "업소 인허가 목록",
}
REASON_NOTE = {
    "주제를 알 수 있는 말이 없음": "데이터명·설명·항목명만으로는 어느 분야 데이터인지 알 수 없습니다. 설명이나 항목명을 보완하면 다시 분류될 수 있습니다.",
    "주제가 분명하지 않음": "관련된 말은 있지만 내용이 어느 분야에 가까운지 하나로 정하기 어려워 분류하지 않았습니다.",
    "예산·재정 자료": "예산·세입·세출 같은 재정 자료는 특정 분야로 나누지 않고, 재정자립도처럼 필요한 데이터를 확인할 때만 씁니다(KSA 확인 전 시험 방침).",
    "업소 인허가 목록": "음식점·미용업 같은 업소 목록은 데이터명에 분야가 분명히 드러날 때만 분류합니다.",
}
HELP_GROUP ="확보 구분 = 정책 중요도 × 확보 가능성. 상·높음 → 즉시 확보, 상·낮음 → 협의 후 확보, 중·하·높음 → 연계 검토, 중·하·낮음 → 중장기 검토"
HELP_FEAS = "확보 가능성(가정): 공공데이터포털에 개방 목록이 있는 시 73곳 중 이 카테고리 데이터를 개방한 시가 50% 이상이면 높음(다른 시가 이미 개방해 확보 경로가 있음), 미만이면 낮음"
CRITERIA_MD = """
| 항목 | 기준 | 비고 |
|---|---|---|
| **필요 데이터** | 카테고리별 KSA K-CSI 지표(최대 5개). 지표가 없는 17개 카테고리는 「카테고리에 연결되는 데이터 1종」 | 핵심 지표 / 보조 지표 구분 |
| **분류(③)** | 이슈를 먼저 고르고 그 안에서 목표를 고름. 이슈는 **어휘 근거**(데이터명 · 항목명 · 설명의 이슈 어휘)가 있고 **의미 점수 순위**가 상위일 때만 연결(근거 없이 연결은 의미 1위 · 0.55 이상일 때만) | 이슈 어휘집 v0.2(ISO 37101 이슈 설명 근거) |
| **목표 선택** | 데이터명 · 항목명에 목표 단서어(ISO 목표 정의 근거)가 있으면 그 목표, 없으면 칸 질문과 의미가 가장 가까운 목표 1개 | 목표 단서어 v0.1 |
| **보유 여부** | **보유**: 지표 핵심어가 같은 이슈 행에 분류된 데이터의 데이터명 · 항목명에 있음, 또는 데이터명이 KSA 지표를 직접 가리킴 / **보유 추정**: 설명 문장에만 있거나 의미 유사도 0.60 이상(항목 확인 필요) | 진단 상태는 「보유」만 셈 |
| **진단 상태** | 보유 0종 → 확보 검토 · 보유 비율 2/3 이상 → 충족 · 그 사이 → 보강 필요(보유 추정은 세지 않음) | 충족 인정 비율은 가정 |
| **공백지수** | 1 − (보유 종 수 ÷ 필요 종 수) | 0 = 다 보유, 1 = 하나도 없음 |
| **정책 중요도** | 핵심 지표가 있으면 상(3) · 보조 지표만 있으면 중(2) · 지표가 없으면 하(1) | KSA 지표 매트릭스 기준(가정) |
| **확보 가능성** | 시 73곳 중 이 카테고리 데이터를 개방한 시 비율 50% 이상 → 높음, 미만 → 낮음 | 다른 시가 이미 개방하면 확보 경로가 있다고 봄 |
| **우선점수** | 공백지수 × 정책 중요도 점수(최대 3) | 순위: 우선점수 → 중요도 → 공백지수 → 미보유 수 |
| **확보 구분** | 상·높음 = 즉시 확보 · 상·낮음 = 협의 후 확보 · 중/하·높음 = 연계 검토 · 중/하·낮음 = 중장기 검토 | 공백 0이면 현행 유지 |

모든 기준값(0.60, 2/3, 50%)과 중요도 구분은 시험용 가정이며, KSA 자문과 주관기관 협의로 확정합니다.
"""


def grid_legend(multiplier: int) -> list[tuple[str, str]]:
    high, mid = 30 * multiplier, 15 * multiplier
    return [
        (f"연결 {high}건 이상", HEAT_COLORS[0]),
        (f"{mid}~{high - 1}건", HEAT_COLORS[1]),
        (f"1~{mid - 1}건", HEAT_COLORS[2]),
        ("연결 없음", HEAT_COLORS[3]),
        ("선택 데이터 연결 카테고리", SELECTED_DATA_COLOR),
        ("선택 카테고리", SELECTED_CATEGORY_COLOR),
    ]


st.html(
    """
    <style>
    .cmap-frame {width:100%; overflow:hidden; border-radius:10px 10px 0 0; background:#ffffff;}
    .cmap-frame img {display:block; width:100%; height:auto; object-fit:contain;}
    .cmap-meta {display:grid; grid-template-columns:minmax(210px,.8fr) minmax(260px,1.2fr); gap:12px;
      padding:10px 12px; border:1px solid #d6e0eb; border-top:0; border-radius:0 0 10px 10px; background:#ffffff;}
    .cmap-legend, .cmap-card {padding:8px 10px; border:1px solid #d6e0eb; border-radius:8px; background:#fff;
      color:#131416; font-size:12px; line-height:1.35;}
    .cmap-legend strong, .cmap-card strong {display:block; margin-bottom:6px; color:#1c589c; font-size:13px;}
    .cmap-legend-items {display:flex; flex-wrap:wrap; gap:6px 12px;}
    .cmap-legend-item {display:flex; align-items:center; gap:5px; white-space:nowrap;}
    .cmap-swatch {display:inline-block; width:13px; height:13px; border:1px solid rgba(31,41,51,.24); border-radius:3px;}
    .cmap-card strong {display:block; margin-bottom:5px; color:#1c589c; font-size:14px;}
    .cmap-card table {width:100%; border-collapse:collapse;}
    .cmap-card td {padding:2px 0; border:0;}
    .cmap-card td:last-child {text-align:right; font-weight:650;}
    .cmap-caption {margin-top:7px; color:#58616a; font-size:12px; text-align:center;}
    .ev-card {border:1px solid #d6e0eb; border-radius:10px; padding:10px 12px; background:#fff; font-size:13px; line-height:1.5; color:#131416;}
    .ev-card .ev-title {font-weight:700; color:#1c589c; font-size:14px; margin-bottom:4px;}
    .ev-card .ev-tag {display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; font-weight:650; color:#fff; margin-left:6px;}
    .ev-card .ev-bar {height:7px; border-radius:6px; background:#e6e8ea; margin:6px 0 8px 0; overflow:hidden;}
    .ev-card .ev-bar span {display:block; height:100%; border-radius:6px;}
    .ev-card .ev-row {display:flex; gap:8px;}
    .ev-card .ev-row b {min-width:62px; color:#58616a; font-weight:600;}
    div[role="dialog"] {width:min(94vw,1500px) !important; max-width:1500px !important;}
    div[role="dialog"] [data-testid="stDialog"] {width:100% !important; max-width:none !important;}
    .cmap-meta.solo {border-top:1px solid #d6e0eb; border-radius:10px;}
    .mn-card {border:1px solid #d6e0eb; border-radius:10px; padding:10px 12px; background:#fff; font-size:13px; line-height:1.5; color:#131416;}
    .mn-card .mn-title {font-weight:700; color:#1c589c; font-size:14px; margin-bottom:4px;}
    .mn-card ul {margin:0 0 6px 0; padding-left:0; list-style:none;}
    .mn-card li {padding:3px 0; border-bottom:1px dashed #e6e8ea;}
    .mn-card li:last-child {border-bottom:0;}
    .mn-card .mn-tag {display:inline-block; min-width:34px; margin-right:6px; padding:0 6px; border-radius:999px; background:#ab2b36; color:#fff; font-size:11px; font-weight:700; text-align:center;}
    .mn-card .mn-tag.sub {background:#8a949e;}
    .mn-card .mn-none {color:#228738; font-weight:650;}
    .mn-card .mn-act {color:#58616a; font-size:12px;}
    .mn-card .mn-act b {color:#131416; margin-right:4px;}
    @media (max-width:900px) {.cmap-meta {grid-template-columns:1fr;}}
    </style>
    """
)


def read_summary() -> dict:
    with SUMMARY_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fmt_pct(value: float) -> str:
    return f"{value * 100:,.0f}%"


def svg_data_uri(svg: str) -> str:
    payload = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{payload}"


def jitter(text: str, spread: float) -> float:
    return ((zlib.crc32(text.encode("utf-8")) % 1000) / 1000 - 0.5) * spread


def scope_frame(frame: pd.DataFrame, city: str) -> pd.DataFrame:
    return frame[frame["city"].isin(CITIES)] if city == ALL_CITIES else frame[frame["city"].eq(city)]


# 72개 카테고리 지도를 누를 수 있게 하는 컴포넌트: 칸(data-cell)·이슈 머리(data-issue)를 누르면 값을 Python으로 돌려준다.
CLICK_MAP_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  let root = parentElement.querySelector('.cmap-click');
  if (!root) { root = document.createElement('div'); root.className = 'cmap-click'; parentElement.appendChild(root); }
  if (root.dataset.svg !== data.svg) { root.innerHTML = data.svg; root.dataset.svg = data.svg; }
  root.querySelectorAll('[data-cell],[data-issue]').forEach((el) => {
    el.onclick = () => {
      const cell = el.getAttribute('data-cell');
      setTriggerValue('clicked', cell ? 'cell:' + cell : 'issue:' + el.getAttribute('data-issue'));
    };
  });
}
"""
CLICK_MAP_CSS = """
.cmap-click {width:100%; overflow:hidden; border-radius:10px; background:#ffffff;}
.cmap-click svg {display:block; width:100%; height:auto; max-height:80vh;}
.cmap-click [data-cell], .cmap-click [data-issue] {cursor:pointer;}
.cmap-click [data-cell]:hover > rect:first-child {opacity:.78;}
.cmap-click [data-issue]:hover > rect {opacity:.85;}
"""
CLICK_MAP = st.components.v2.component("klid_click_map", js=CLICK_MAP_JS, css=CLICK_MAP_CSS)

# 확보 우선순위 목록: 행 하나하나가 버튼(체크칸 없음). 누르면 "goal|issue"를 Python으로 돌려준다(12-02 사용자 지시).
ROW_LIST_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  let root = parentElement.querySelector('.prl');
  if (!root) { root = document.createElement('div'); root.className = 'prl'; parentElement.appendChild(root); }
  if (root.dataset.html !== data.html) { root.innerHTML = data.html; root.dataset.html = data.html; }
  root.querySelectorAll('button[data-row]').forEach((el) => { el.onclick = () => setTriggerValue('clicked', el.getAttribute('data-row')); });
  const on = root.querySelector('button.on'); const body = root.querySelector('.prl-body');
  if (on && body) { const t = on.offsetTop - body.offsetTop; if (t < body.scrollTop || t + on.offsetHeight > body.scrollTop + body.clientHeight) body.scrollTop = Math.max(t - 4, 0); }
}
"""
ROW_LIST_CSS = """
.prl {font-size:13.5px; color:#131416; border:1px solid #e6e8ea; border-radius:8px; overflow:hidden; background:#fff;}
.prl-head, .prl button {display:grid; grid-template-columns:var(--prl-cols, 44px minmax(0,1fr) 64px 50px 92px); align-items:center; gap:0 6px; padding:0 12px;}
.prl-head {height:34px; background:#f4f5f6; color:#58616a; font-size:12.5px; border-bottom:1px solid #e6e8ea;}
.prl-head span {cursor:help;}
.prl-body {max-height:var(--prl-h, 230px); overflow-y:auto;}
.prl button {width:100%; height:38px; border:0; border-bottom:1px solid #f0f1f2; background:#fff; font:inherit; color:inherit; text-align:left; cursor:pointer;}
.prl button:hover {background:#eef4fb;}
.prl button:focus-visible {outline:2px solid #131416; outline-offset:-2px;}
.prl button.on {background:#e3edf8; box-shadow:inset 4px 0 0 #131416; font-weight:700;}
.prl .n {text-align:center; font-weight:700;}
.prl .c {white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.prl .g {text-align:right; font-variant-numeric:tabular-nums;}
.prl .m {text-align:center;}
"""
ROW_LIST = st.components.v2.component("klid_row_list", js=ROW_LIST_JS, css=ROW_LIST_CSS)


def v3_row_list(rows: pd.DataFrame, sel: tuple[str, str], key: str, height: int = 230) -> tuple[str, str] | None:
    """확보 우선순위를 행 버튼 목록으로 그린다. 누른 행의 (목표, 이슈)를 돌려준다."""
    e = html.escape
    head = ('<div class="prl-head"><span class="n">순위</span><span>카테고리</span>'
            '<span class="g" title="1.00 = 필요 데이터가 하나도 없음, 0 = 모두 보유 (1 − 보유 종 수 ÷ 필요 종 수)">공백지수</span>'
            f'<span class="m" title="{e(HELP_IMPORTANCE)}">중요도</span><span title="{e(HELP_GROUP)} 확보 주체는 기관(담당 부서)입니다.">확보 구분</span></div>')
    body = "".join(
        f'<button type="button" data-row="{e(str(r.goal))}|{e(str(r.issue))}" class="{"on" if (str(r.goal), str(r.issue)) == tuple(sel) else ""}" '
        f'title="{e(str(r.category))} 상세 보기"><span class="n">{int(r.rank)}</span><span class="c">{e(str(r.category))}</span>'
        f'<span class="g">{float(r.gap_index):.2f}</span><span class="m">{e(str(r.importance))}</span><span>{e(str(r.priority_group))}</span></button>'
        for r in rows.itertuples())
    res = ROW_LIST(data={"html": f'<div style="--prl-h:{height}px">{head}<div class="prl-body">{body}</div></div>'}, key=key, on_clicked_change=lambda: None)
    clicked = str(getattr(res, "clicked", None) or "")
    if "|" in clicked:
        goal, issue = clicked.split("|", 1)
        return goal, issue
    return None


def v3_click_rows(headers: list[tuple[str, str, str]], rows: list[tuple[tuple[str, str], list[str]]], sel: tuple[str, str], cols: str,
                  key: str, height: int = 230) -> tuple[str, str] | None:
    """행 자체가 버튼인 목록(일반형). headers = [(제목, 정렬 n|c|g|m|'', 도움말)], rows = [((목표, 이슈), [칸 값…])], cols = CSS grid 열 너비."""
    e = html.escape
    head = '<div class="prl-head">' + "".join(f'<span class="{a}" title="{e(t)}">{e(h)}</span>' for h, a, t in headers) + "</div>"
    body = "".join(
        f'<button type="button" data-row="{e(g)}|{e(i)}" class="{"on" if (g, i) == tuple(sel) else ""}" title="{e(g)} × {e(i)} 상세 보기">'
        + "".join(f'<span class="{a}">{e(str(v))}</span>' for (_, a, _), v in zip(headers, vals)) + "</button>"
        for (g, i), vals in rows)
    res = ROW_LIST(data={"html": f'<div style="--prl-h:{height}px;--prl-cols:{cols}">{head}<div class="prl-body">{body}</div></div>'}, key=key, on_clicked_change=lambda: None)
    clicked = str(getattr(res, "clicked", None) or "")
    if "|" in clicked:
        goal, issue = clicked.split("|", 1)
        return goal, issue
    return None


def render_map_click(
    svg: str,
    key: str,
    caption: str,
    card_title: str,
    card_rows: list[tuple[str, str]],
    legend_title: str,
    legend_items: list[tuple[str, str]],
) -> tuple[str, str] | None:
    """누를 수 있는 72개 카테고리 지도 + 범례·선택 카드. 누른 결과를 ('cell'|'issue', 값)으로 돌려준다."""
    result = CLICK_MAP(data={"svg": svg}, key=key, on_clicked_change=lambda: None)
    rows = "".join(f"<tr><td>{html.escape(label)}</td><td>{html.escape(value)}</td></tr>" for label, value in card_rows)
    legend = "".join(
        f'<span class="cmap-legend-item"><span class="cmap-swatch" style="background:{color}"></span>{html.escape(label)}</span>'
        for label, color in legend_items
    )
    st.html(
        f"""
        <div class="cmap-meta solo">
          <div class="cmap-legend"><strong>{html.escape(legend_title)}</strong><div class="cmap-legend-items">{legend}</div></div>
          <div class="cmap-card"><strong>{html.escape(card_title)}</strong><table>{rows}</table></div>
        </div>
        <div class="cmap-caption">{html.escape(caption)}</div>
        """
    )
    clicked = getattr(result, "clicked", None)
    if not clicked or ":" not in str(clicked):
        return None
    kind, value = str(clicked).split(":", 1)
    return kind, value


def missing_need_card(row: pd.Series, missing_core: pd.DataFrame, missing_sub: pd.DataFrame) -> str:
    """미보유 핵심·보조 데이터 이름을 안내하는 카드(확보 우선순위 화면)."""
    def items(frame: pd.DataFrame, tag: str) -> str:
        out = []
        for need in frame.itertuples():
            name = str(need.need_name)
            if name.endswith("연결 데이터"):  # KSA 지표가 없는 카테고리: 카테고리에 연결되는 데이터 1종을 필요 데이터로 본다
                name = f"{row['category']}에 연결되는 데이터(KSA 지표 없음)"
            out.append(f'<li><span class="mn-tag {"sub" if tag == "보조" else ""}">{tag}</span>{html.escape(name)}</li>')
        return "".join(out)
    body = items(missing_core, "핵심") + items(missing_sub, "보조")
    if not body:
        body = '<li class="mn-none">필요 데이터를 모두 보유하고 있습니다.</li>'
    action = html.escape(str(row.get("action", "") or ""))
    return f"""
    <div class="mn-card">
      <div class="mn-title">미보유 데이터 · {html.escape(str(row['category']))}</div>
      <ul>{body}</ul>
      <div class="mn-act"><b>확보 조치</b> {action}</div>
    </div>"""


def go_issue(issue: str) -> None:
    """이슈 머리를 누르면 그 이슈 확대 화면으로 이동(위젯 생성 전에 적용되도록 다음 실행에 넘긴다)."""
    if issue in ISSUES:
        st.session_state["pending_nav"] = {"diag_issue": issue}
        st.rerun()


def render_map_image(
    svg: str,
    caption: str,
    card_title: str,
    card_rows: list[tuple[str, str]],
    legend_title: str,
    legend_items: list[tuple[str, str]],
) -> None:
    uri = svg_data_uri(svg)
    rows = "".join(
        f"<tr><td>{html.escape(label)}</td><td>{html.escape(value)}</td></tr>"
        for label, value in card_rows
    )
    legend = "".join(
        f'<span class="cmap-legend-item"><span class="cmap-swatch" style="background:{color}"></span>{html.escape(label)}</span>'
        for label, color in legend_items
    )
    st.html(
        f"""
        <div class="cmap-frame">
          <img src="{uri}" alt="{html.escape(caption)}" />
        </div>
        <div class="cmap-meta">
          <div class="cmap-legend"><strong>{html.escape(legend_title)}</strong><div class="cmap-legend-items">{legend}</div></div>
          <div class="cmap-card"><strong>{html.escape(card_title)}</strong><table>{rows}</table></div>
        </div>
        <div class="cmap-caption">{html.escape(caption)}</div>
        """
    )


def horizontal_score_chart(frame: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=5, height=18, color=CHART_BLUE)
        .encode(
            x=alt.X("점수:Q", scale=alt.Scale(domain=[0, 100]), title=None),
            y=alt.Y("지수:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
            tooltip=[alt.Tooltip("지수:N"), alt.Tooltip("점수:Q", format=".1f")],
        )
        .properties(height=155)
    )


def simple_bar(
    frame: pd.DataFrame,
    category: str,
    value: str,
    color: str = CHART_BLUE,
    sort: list[str] | None = None,
    height: int = 220,
    fmt: str = ",.0f",
    domain: list[float] | None = None,
    x_title: str | None = None,
) -> alt.LayerChart:
    scale = alt.Scale(domain=domain) if domain else alt.Undefined
    base = alt.Chart(frame).encode(
        y=alt.Y(f"{category}:N", sort=sort or "-x", title=None, axis=alt.Axis(labelLimit=170, labelOverlap=False)),
        x=alt.X(f"{value}:Q", title=x_title, scale=scale),
        tooltip=[alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=14, color=color)
    labels = base.mark_text(align="left", dx=4, fontSize=11, color="#131416").encode(text=alt.Text(f"{value}:Q", format=fmt))
    return (bars + labels).properties(height=height)


def render_header() -> str:
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.markdown("## :material/dataset: 지속가능발전 데이터 분류·진단 POC · 업로드 반영판")
        st.caption("메타정보 CSV 연계 · ISO 37101 72개 카테고리 · 인코더 유사도 · 보유 비율 진단 · 분석 단계별 시각화")
    requested_view = st.query_params.get("view")
    default_view = requested_view if requested_view in NAV_ITEMS else NAV_ITEMS[0]
    selected = st.segmented_control(
        "분석 화면",
        NAV_ITEMS,
        default=default_view,
        format_func=lambda item: NAV_ICONS[item],
        required=True,
        key="view",
        bind="query-params",
        width="stretch",
        label_visibility="collapsed",
    )
    return str(selected)


def render_sidebar(inventory: pd.DataFrame) -> tuple[str, str, float, bool]:
    with st.sidebar:
        st.header(":material/filter_alt: 공통 필터")
        city_options = [ALL_CITIES, *sorted(inventory["city"].dropna().unique().tolist())]
        preferred_city = "구리시" if "구리시" in city_options else city_options[1]
        requested_city = st.query_params.get("city_filter")
        city_index = city_options.index(requested_city) if requested_city in city_options else city_options.index(preferred_city)
        city = st.selectbox("지방정부", city_options, index=city_index, key="city_filter", bind="query-params")
        if city == ALL_CITIES:
            issue_options = [ALL_ISSUES]
        else:
            issue_options = [ALL_ISSUES, *ISSUES]
        requested_issue = st.query_params.get("issue_filter")
        if requested_issue in issue_options:
            issue_index = issue_options.index(requested_issue)
        elif False and "이동성(이동서비스)" in issue_options:
            issue_index = issue_options.index("이동성(이동서비스)")
        else:
            issue_index = 0
        issue = st.selectbox("12대 이슈", issue_options, index=issue_index, key="issue_filter", bind="query-params")
        min_similarity = st.slider("최소 유사도", 0.0, 1.0, 0.0, 0.05, key="min_similarity")
        linked_only = st.toggle("연결 데이터만 보기", value=True, key="linked_only")
        st.divider()
        st.markdown("**POC 데이터 기준**")
        st.caption("4개 주관기관의 실제 개방 메타정보(공공데이터포털 시 명의·KOSIS 지자체 기본통계·경기데이터드림)를 72개 카테고리로 시험 분류한 결과입니다. 데이터 값은 사용하지 않았습니다.")
        st.badge("수집 2026-11-28", color="blue")
        st.badge("정답 표본 확정 전 시험 분류", color="orange")
        st.badge("현업 확인 전", color="gray")
    return city, issue, min_similarity, linked_only


# ---------------------------------------------------------------------------- 종합 현황
def interactive_category_map(diag_scope: pd.DataFrame, city: str, default_key: tuple[str, str], key: str) -> tuple[str, str]:
    """72개 카테고리 상태 지도. 카테고리를 누르면 오른쪽에 근거 카드를 표시한다."""
    selected_key = default_key
    try:
        previous = st.session_state[key]["selection"]["cell"]
        if previous:
            selected_key = (str(previous[0]["goal"]), str(previous[0]["issue"]))
    except (KeyError, TypeError):
        pass
    if city == ALL_CITIES:
        frame = diag_scope.pivot_table(index=["goal", "issue", "category"], columns="city", values="status", aggfunc="first").reset_index()
        frame.columns.name = None
        frame["충족 시 수"] = (frame[CITIES] == "충족").sum(axis=1)
        color = alt.Color(
            "충족 시 수:O",
            scale=alt.Scale(domain=[0, 1, 2, 3, 4], range=["#e6e8ea", "#bacbde", "#90b0d5", "#346fb2", "#1c589c"]),
            legend=alt.Legend(title="충족한 시 수(공통 공백 = 0)", orient="bottom"),
        )
        tooltip = [alt.Tooltip("category:N", title="카테고리"), *[alt.Tooltip(f"{c}:N") for c in CITIES], alt.Tooltip("충족 시 수:Q")]
    else:
        frame = diag_scope[["goal", "issue", "category", "status", "gap_index", "need_count", "held_count", "importance", "priority_group", "linked_count"]]
        color = alt.Color(
            "status:N",
            scale=alt.Scale(domain=STATUS_ORDER, range=[STATUS_HEX[s] for s in STATUS_ORDER]),
            legend=alt.Legend(title=None, orient="bottom"),
        )
        tooltip = [
            alt.Tooltip("category:N", title="카테고리"),
            alt.Tooltip("status:N", title="상태"),
            alt.Tooltip("gap_index:Q", title="공백지수", format=".2f"),
            alt.Tooltip("held_count:Q", title="보유 종"),
            alt.Tooltip("need_count:Q", title="필요 종"),
            alt.Tooltip("importance:N", title="정책 중요도"),
            alt.Tooltip("linked_count:Q", title="연결 데이터"),
        ]
    frame = frame.copy()
    frame["선택"] = frame["goal"].eq(selected_key[0]) & frame["issue"].eq(selected_key[1])
    select = alt.selection_point(name="cell", fields=["goal", "issue"], on="click", empty=False)
    chart = (
        alt.Chart(frame)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X("goal:N", sort=GOALS, title=None, axis=alt.Axis(orient="top", labelAngle=0, labelExpr=GOAL_LABEL_EXPR, labelFontSize=12, labelFontWeight="bold", domain=False, ticks=False)),
            y=alt.Y("issue:N", sort=ISSUES, title=None, axis=alt.Axis(labelLimit=180, labelFontSize=12, domain=False, ticks=False)),
            color=color,
            stroke=alt.condition(alt.datum["선택"], alt.value(SELECTED_CATEGORY_COLOR), alt.value("#FFFFFF")),
            strokeWidth=alt.condition(alt.datum["선택"], alt.value(5), alt.value(2)),
            tooltip=tooltip,
        )
        .add_params(select)
        .properties(height=520)
    )
    event = st.altair_chart(chart, on_select="rerun", selection_mode="cell", key=key)
    picked: list = []
    try:
        picked = event["selection"]["cell"]  # type: ignore[index]
    except (KeyError, TypeError):
        picked = []
    if picked:
        return str(picked[0]["goal"]), str(picked[0]["issue"])
    return selected_key


def render_category_cards(data: dict[str, object], city: str, key: tuple[str, str]) -> None:
    diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
    needs: pd.DataFrame = data["needs"]  # type: ignore[assignment]
    pairs: pd.DataFrame = data["pairs"]  # type: ignore[assignment]
    duplicates: pd.DataFrame = data["duplicates"]  # type: ignore[assignment]
    categories: pd.DataFrame = data["categories"]  # type: ignore[assignment]
    goal, issue = key
    category = f"{goal} × {issue}"
    statement = categories.loc[categories["category"].eq(category), "statement"].iloc[0]
    st.markdown(f"**{category}**")
    if city == ALL_CITIES:
        part = diagnosis[diagnosis["category"].eq(category)]
        secured = int(part["status"].eq("충족").sum())
        st.caption(f"4개 시 비교 · 확보 {secured}개 시" + (" · 공통 공백" if secured == 0 else ""))
        table = part[["city", "status", "gap_index", "held_count", "need_count", "priority_group"]].copy()
        table.columns = ["지방정부", "상태", "공백지수", "보유", "필요", "확보 구분"]
        st.dataframe(table, hide_index=True, column_config={"공백지수": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        st.markdown("**판정문**")
        st.caption(statement)
        return
    row = diagnosis[diagnosis["city"].eq(city) & diagnosis["category"].eq(category)].iloc[0]
    with st.container(horizontal=True):
        st.metric("진단 상태", str(row["status"]))
        st.metric("공백지수", f"{row['gap_index']:.2f}")
        st.metric("정책 중요도", str(row["importance"]), help=HELP_IMPORTANCE)
        st.metric("확보 구분", str(row["priority_group"]), help=HELP_GROUP + " / " + HELP_FEAS)
    st.markdown("**진단 카드 · 필요 데이터와 보유 여부**")
    detail = needs[needs["city"].eq(city) & needs["category"].eq(category)][["need_name", "core", "held", "best_match", "match_similarity"]].copy()
    detail["core"] = np.where(detail["core"].eq(1), "핵심", "")
    detail["held"] = np.where(detail["held"].eq(1), "보유", "없음")
    detail.columns = ["필요 데이터", "구분", "보유", "대조 데이터", "유사도"]
    st.dataframe(
        detail,
        hide_index=True,
        height=38 * (len(detail) + 1) + 3,
        column_config={"유사도": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
    )
    st.caption(f"확보 조치: {row['action']}")
    st.markdown("**분류 근거 카드 · 연결 데이터와 판정문**")
    linked = pairs[pairs["city"].eq(city) & pairs["category"].eq(category) & pairs["linked"].eq(1)].sort_values("similarity", ascending=False)
    if linked.empty:
        st.caption("이 카테고리에 분류된 데이터가 없어 필요 데이터를 모두 미보유로 판정했습니다.")
    else:
        evidence = linked[["name", "dept", "evidence", "similarity", "result"]].head(5).copy()
        evidence.columns = ["데이터명", "관리부서", "근거 항목", "유사도", "결과"]
        st.dataframe(evidence, hide_index=True, column_config={"유사도": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        st.caption(f"연결 {len(linked)}건 중 유사도 상위 5건")
    st.caption(f"판정문: {statement}")
    dup = duplicates[duplicates["city"].eq(city) & (duplicates["data_id_a"].isin(linked["data_id"]) | duplicates["data_id_b"].isin(linked["data_id"]))]
    st.markdown("**부서 간 중복 후보**")
    if dup.empty:
        st.caption("이 카테고리 연결 데이터에 대한 중복 후보가 없습니다.")
    else:
        view = dup[["name_a", "dept_a", "name_b", "dept_b", "similarity", "status"]].copy()
        view.columns = ["데이터 A", "부서 A", "데이터 B", "부서 B", "유사도", "상태"]
        st.dataframe(view, hide_index=True)


def render_overview_page(data: dict[str, object], city: str, issue: str) -> None:
    inventory = scope_frame(data["inventory"], city)  # type: ignore[arg-type]
    diagnosis = scope_frame(data["diagnosis"], city)  # type: ignore[arg-type]
    pairs: pd.DataFrame = scope_frame(data["pairs"], city)  # type: ignore[arg-type]
    links = pairs[pairs["linked"].eq(1)]
    counts = diagnosis["status"].value_counts()
    total = len(diagnosis)
    source = inventory["source"].value_counts()

    st.subheader(f"{city} 데이터 분류·진단 결과")
    st.caption("제안서 시각화 방안의 종합 현황 대시보드 · 현황분석, 분류 매핑, 진단 결과를 한 화면에서 확인(실제 개방 메타정보, 시험 분류)")
    kpi_col, donut_col = st.columns([1.3, 1])
    with kpi_col:
        r1, r2 = st.columns(2), st.columns(2)  # KPI도 한 줄 2개
        r1[0].metric("수집 데이터", f"{len(inventory):,}건", f"포털 {source.get('공공데이터포털', 0)} · KOSIS {source.get('KOSIS', 0)} · 시·도 개방포털 {source.get('시·도 개방포털', 0)}", delta_color="off", delta_arrow="off", border=True)
        r1[1].metric("72개 카테고리 연결", f"{len(links):,}건", f"수집 데이터 1건당 카테고리 연결 {len(links) / max(len(inventory), 1):.1f}개", delta_color="off", delta_arrow="off", border=True,
                     help="한 데이터가 여러 카테고리에 연결될 수 있어(다중 분류) 연결 건수는 수집 데이터 수보다 많을 수 있습니다.")
        r2[0].metric("데이터 충족도", fmt_pct(counts.get("충족", 0) / total), f"충족 {counts.get('충족', 0)}개 카테고리", delta_color="off", delta_arrow="off", border=True)
        r2[1].metric("보강 필요·확보 검토", f"{counts.get('보강 필요', 0) + counts.get('확보 검토', 0)}개", f"보강 필요 {counts.get('보강 필요', 0)} · 확보 검토 {counts.get('확보 검토', 0)}", delta_color="off", delta_arrow="off", border=True)
    with donut_col:
        with st.container(border=True):
            st.markdown("**72개 카테고리 데이터 충족도**")
            donut = pd.DataFrame({"상태": STATUS_ORDER, "카테고리": [int(counts.get(s, 0)) for s in STATUS_ORDER]})
            arc = alt.Chart(donut).mark_arc(innerRadius=58, outerRadius=92, cornerRadius=3).encode(
                theta=alt.Theta("카테고리:Q", stack=True),
                color=alt.Color("상태:N", scale=alt.Scale(domain=STATUS_ORDER, range=[STATUS_HEX[s] for s in STATUS_ORDER]), legend=alt.Legend(orient="right", title=None, labelFontSize=13)),
                order=alt.Order("상태:N", sort="descending"),
                tooltip=["상태:N", "카테고리:Q"],
            )
            center = alt.Chart(pd.DataFrame({"t": [fmt_pct(counts.get("충족", 0) / total)]})).mark_text(fontSize=28, fontWeight="bold", color=CHART_BLUE).encode(text="t:N")
            st.altair_chart((arc + center).properties(height=200))
            st.caption("충족: 필요 데이터 보유 비율이 충족 인정 비율(2/3) 이상")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, height=380):
            st.markdown("**분야별 데이터 보유(건)**")
            domain = inventory.groupby(["domain", "city"]).size().rename("데이터_건").reset_index()
            bars = alt.Chart(domain).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("domain:N", sort=DOMAIN_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '·')", labelFontSize=12)),
                y=alt.Y("sum(데이터_건):Q", title=None),
                color=(alt.Color("city:N", scale=alt.Scale(domain=CITIES, range=["#1c589c", "#0b78cb", "#90b0d5", "#ab2b36"]), legend=alt.Legend(orient="top", title=None))
                       if city == ALL_CITIES else alt.value("#90b0d5")),
                tooltip=["domain:N", "city:N", "데이터_건:Q"],
            )
            totals = alt.Chart(domain).mark_text(dy=-7, fontSize=12, color="#131416").encode(
                x=alt.X("domain:N", sort=DOMAIN_ORDER), y=alt.Y("sum(데이터_건):Q"), text=alt.Text("sum(데이터_건):Q")
            )
            st.altair_chart((bars + totals).properties(height=290))
    with c2:
        with st.container(border=True, height=380):
            st.markdown("**6대 목표별 연결 데이터(건)**")
            goal_links = links.groupby("goal").size().reindex(GOALS, fill_value=0).rename("연결_건").reset_index()
            low = goal_links.loc[goal_links["연결_건"].idxmin(), "goal"]
            base = alt.Chart(goal_links).encode(
                y=alt.Y("goal:N", sort=GOALS, title=None, axis=alt.Axis(labelLimit=180, labelFontSize=13)),
                x=alt.X("연결_건:Q", title=None),
                tooltip=["goal:N", "연결_건:Q"],
            )
            bars = base.mark_bar(cornerRadiusEnd=4, height=24).encode(
                color=alt.condition(alt.datum.goal == low, alt.value(ACCENT), alt.value(CHART_BLUE))
            )
            labels = base.mark_text(align="left", dx=4, fontSize=13, color="#131416").encode(text="연결_건:Q")
            st.altair_chart((bars + labels).properties(height=270))
            st.caption(f"연결이 가장 적은 목표: {low} · 같은 데이터가 여러 목표에 연결될 수 있음")

    ranked = ranked_diagnosis(data["diagnosis"], city)  # type: ignore[arg-type]
    if issue != ALL_ISSUES:
        default_row = ranked[ranked["issue"].eq(issue)].iloc[0]
    else:
        default_row = ranked.iloc[0]
    default_key = (str(default_row["goal"]), str(default_row["issue"]))
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True, height=680):
            st.markdown("**72개 카테고리 상태 지도 · 칸을 누르면 오른쪽에 근거 표시**")
            if city == ALL_CITIES:
                st.caption("열: 6대 목표 · 행: 12대 이슈 · 색: 4개 시 중 확보한 시 수")
                selected_key = interactive_category_map(diagnosis, city, default_key, key=f"overview_map_{city}")
            else:
                ov = st.session_state.get("ov_pick")
                selected_key = default_key
                if ov and ov.get("city") == city and (issue == ALL_ISSUES or ov["issue"] == issue):
                    selected_key = (ov["goal"], ov["issue"])
                sel = diagnosis[diagnosis["goal"].eq(selected_key[0]) & diagnosis["issue"].eq(selected_key[1])]
                sel_row = sel.iloc[0] if not sel.empty else None
                clicked = render_map_click(
                    status_map(diagnosis, [], selected_key),
                    "overview_map",
                    f"상태 지도 · {city} · 칸을 누르면 오른쪽에 근거, 이슈 이름을 누르면 이슈 확대",
                    f"{selected_key[0]} × {selected_key[1]}",
                    [("진단 상태", str(sel_row["status"])), ("필요 · 보유", f"{int(sel_row['need_count'])}종 · {int(sel_row['held_count'])}종")] if sel_row is not None else [],
                    "진단 상태",
                    VILLAGE_LEGEND[:3] + VILLAGE_LEGEND[4:],
                )
                if clicked:
                    kind, value = clicked
                    if kind == "issue":
                        go_issue(value)
                    else:
                        goal_, issue_ = value.split("|")[-2:]
                        st.session_state["ov_pick"] = {"city": city, "goal": goal_, "issue": issue_}
                        st.rerun()
    with right:
        with st.container(border=True, height=680):
            render_category_cards(data, city, selected_key)

    st.markdown("**현황 분석(EDA) · 관리 목록의 종류·관리부서·자료 형태·갱신주기·공간단위 분포**")
    e1, e2 = st.columns(2)  # 한 줄 최대 2개
    with e1:
        with st.container(border=True, height=330):
            st.markdown("관리부서(상위 8)")
            dept = inventory.groupby("dept").size().nlargest(8).rename("데이터_건").reset_index()
            st.altair_chart(simple_bar(dept, "dept", "데이터_건", height=230))
    with e2:
        with st.container(border=True, height=330):
            st.markdown("자료 형태")
            form_chart(inventory, 200)
    e3, e4 = st.columns(2)
    with e3:
        with st.container(border=True, height=330):
            st.markdown("갱신주기")
            cycle = inventory.groupby("update_cycle").size().rename("데이터_건").reset_index()
            st.altair_chart(simple_bar(cycle, "update_cycle", "데이터_건", color="#0b78cb", sort=["수시", "월", "분기", "반기", "연", "미기재"], height=230))
    with e4:
        with st.container(border=True, height=330):
            st.markdown("공간단위")
            spatial = inventory.groupby("spatial_unit").size().rename("데이터_건").reset_index()
            st.altair_chart(simple_bar(spatial, "spatial_unit", "데이터_건", color=CHART_PURPLE, sort=["시", "읍면동", "좌표(주소)", "시설 단위", "미기재"], height=230))


# ---------------------------------------------------------------------------- 데이터 분류 현황
def render_evidence_section(data_pairs: pd.DataFrame, row: pd.Series) -> None:
    with st.container(border=True):
        st.markdown("**의미 비교 · 분류 근거 카드(이 카테고리에 연결된 이유)**")
        st.caption(f"입력 문장: {row['name']} + {row['overview'] or '개요 미기재'} + {row['items'] or '항목명 미기재'}")
        if data_pairs.empty:
            st.info("설명과 항목명이 모두 비어 분류 보류된 데이터입니다. 담당부서 보완 후 재처리합니다.")
            return
        frame = data_pairs[["category", "similarity", "result", "dict_match", "evidence"]].copy()
        band = alt.Chart(pd.DataFrame({"x0": [0.43], "x1": [0.53]})).mark_rect(color="#fff3db").encode(x="x0:Q", x2="x1:Q")
        bars = alt.Chart(frame).mark_bar(height=16, cornerRadiusEnd=4).encode(
            x=alt.X("similarity:Q", scale=alt.Scale(domain=[0, 1]), title="점수(코사인 유사도 + 용어 사전 가점, 연결 기준값 0.53 · 미만은 검수 대상)"),
            y=alt.Y("category:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.Color("result:N", scale=alt.Scale(domain=list(RESULT_COLORS), range=list(RESULT_COLORS.values())), legend=alt.Legend(orient="right", title=None)),
            tooltip=["category:N", alt.Tooltip("similarity:Q", format=".2f"), "result:N", "dict_match:N", "evidence:N"],
        )
        labels = alt.Chart(frame).mark_text(align="left", dx=4, fontSize=12, color="#131416").encode(
            x="similarity:Q", y=alt.Y("category:N", sort="-x"), text=alt.Text("similarity:Q", format=".2f")
        )
        rule = alt.Chart(pd.DataFrame({"x": [BASE_THRESHOLD]})).mark_rule(color=TOP_PRIORITY_COLOR, strokeDash=[5, 3], size=2).encode(x="x:Q")
        st.altair_chart((band + bars + labels + rule).properties(height=46 * len(frame) + 40))
        top3 = list(data_pairs.head(3).itertuples())
        cards = [c for _ in range(0, len(top3), 2) for c in st.columns(2)]  # 한 줄 최대 2개
        for column, pair in zip(cards, top3):
            color = RESULT_COLORS.get(pair.result, "#b1b8be")
            tag_color = color if pair.result != "제외" else "#8a949e"
            with column:
                st.html(
                    f"""
                    <div class="ev-card">
                      <div class="ev-title">{html.escape(pair.category)}<span class="ev-tag" style="background:{tag_color}">{html.escape(pair.result)}</span></div>
                      <div class="ev-bar"><span style="width:{pair.similarity * 100:.0f}%; background:{color}"></span></div>
                      <div class="ev-row"><b>유사도</b><span>{pair.similarity:.2f}</span></div>
                      <div class="ev-row"><b>용어 사전</b><span>{html.escape(pair.dict_match)}</span></div>
                      <div class="ev-row"><b>근거 항목</b><span>{html.escape(pair.evidence)}</span></div>
                      <div class="ev-row"><b>판정문</b><span>{html.escape(str(pair.statement))}</span></div>
                    </div>
                    """
                )


def render_classification_page(
    data: dict[str, object],
    city: str,
    issue: str,
    min_similarity: float,
    linked_only: bool,
) -> None:
    inventory: pd.DataFrame = data["inventory"]  # type: ignore[assignment]
    pairs: pd.DataFrame = data["pairs"]  # type: ignore[assignment]
    scope_pairs = pairs if city == ALL_CITIES else pairs[pairs["city"].eq(city)]
    rows = inventory if city == ALL_CITIES else inventory[inventory["city"].eq(city)]
    if issue != ALL_ISSUES:
        scope_pairs = scope_pairs[scope_pairs["issue"].eq(issue)]
        rows = rows[rows["data_id"].isin(scope_pairs["data_id"])]
    linked_pairs = scope_pairs[scope_pairs["linked"].eq(1)]
    link_stats = linked_pairs.groupby("data_id").size().rename("scope_links")
    best_stats = scope_pairs.groupby("data_id")["similarity"].max().rename("scope_best")
    filtered = rows.join(link_stats, on="data_id").join(best_stats, on="data_id")
    filtered["scope_links"] = filtered["scope_links"].fillna(0).astype(int)
    filtered["scope_best"] = filtered["scope_best"].fillna(0.0)
    filtered = filtered[filtered["scope_best"].ge(min_similarity - 1e-9)].copy()
    if linked_only:
        filtered = filtered[filtered["scope_links"].gt(0)]

    scope_label = ALL_CITIES if city == ALL_CITIES else city
    if issue != ALL_ISSUES:
        scope_label = f"{city} {issue}"
    st.subheader("데이터 분류 현황")
    st.caption(f"{scope_label} · 데이터 1건을 근거 있는 여러 카테고리에 연결한 결과를 한 화면에서 조회")
    if filtered.empty:
        st.warning("현재 필터에 해당하는 데이터가 없습니다. 최소 유사도나 연결 데이터 필터를 조정해 주세요.")
        return

    shown_pairs = scope_pairs[scope_pairs["data_id"].isin(filtered["data_id"])]
    shown_links = shown_pairs[shown_pairs["linked"].eq(1)]
    with st.container(horizontal=True):
        st.metric("표시 데이터", f"{len(filtered):,}건", border=True)
        st.metric("카테고리 연결", f"{len(shown_links):,}건", border=True)
        st.metric("1건당 카테고리 연결", f"{len(shown_links) / len(filtered):,.1f}개", border=True, help="수집 데이터 1건이 평균 몇 개 카테고리에 연결되었는지(다중 분류)")
        st.metric("검수 대상", f"{shown_pairs['result'].str.startswith('검수').sum():,}건", border=True)

    filtered["linked_flag"] = filtered["scope_links"].gt(0)
    top_options = filtered.sort_values(["linked_flag", "scope_best"], ascending=False).head(2_000)
    # 지도 칸을 누르면 그 카테고리에 연결된 데이터만 상세 목록에 남긴다(같은 칸을 다시 누르면 해제)
    ev_pick = st.session_state.get("evid_pick")
    if ev_pick and (issue == ALL_ISSUES or ev_pick["issue"] == issue):
        cat_links = shown_links[shown_links["goal"].eq(ev_pick["goal"]) & shown_links["issue"].eq(ev_pick["issue"])]
        cat_links = cat_links.sort_values("similarity", ascending=False).drop_duplicates("data_id")
        picked = filtered.set_index("data_id").loc[[d for d in cat_links["data_id"] if d in set(filtered["data_id"])]].reset_index()
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"선택 카테고리: **{ev_pick['goal']} × {ev_pick['issue']}** · 연결 데이터 {len(picked):,}건(유사도 순)")
            if st.button("선택 해제", key="evid_pick_clear", icon=":material/close:", type="tertiary"):
                st.session_state.pop("evid_pick", None)
                st.rerun()
        if picked.empty:
            st.info("선택한 카테고리에 연결된 데이터가 없습니다. 다른 칸을 누르거나 선택을 해제해 주세요.")
        else:
            top_options = picked
    else:
        ev_pick = None
    # 데이터 목록: 관리번호 목록 상자 대신 이름·부서·출처가 보이는 표에서 행을 눌러 고른다(기본: 유사도 1위)
    list_df = top_options[["data_id", "name", "dept", "source", "scope_links", "scope_best"]].copy().reset_index(drop=True)
    if ev_pick is not None and top_options is picked:
        list_df["cat_sim"] = list_df["data_id"].map(cat_links.set_index("data_id")["similarity"])
    view = list_df.drop(columns="data_id").rename(columns={
        "name": "데이터명", "dept": "관리부서", "source": "출처", "scope_links": "연결 카테고리",
        "scope_best": "최고 유사도", "cat_sim": "선택 칸 유사도"})
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.markdown(f"**데이터 목록 {len(view):,}건** · 행을 누르면 지도와 오른쪽에 그 데이터의 분류 근거를 표시합니다")
        with st.popover(":material/bar_chart: 분포 차트"):
            domain = (
                filtered.groupby("domain", as_index=False)["data_id"]
                .count()
                .rename(columns={"data_id": "데이터_건"})
            )
            st.bar_chart(domain, x="domain", y="데이터_건", color=CHART_BLUE, height=250)
            hist = (
                alt.Chart(filtered)
                .mark_bar(color=CHART_ORANGE)
                .encode(
                    x=alt.X("scope_best:Q", bin=alt.Bin(step=0.05), title="최고 유사도"),
                    y=alt.Y("count():Q", title="데이터 수"),
                )
                .properties(height=220)
            )
            st.altair_chart(hist)
    event = st.dataframe(
        view,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="evid_table_" + (f"{ev_pick['goal']}_{ev_pick['issue']}" if ev_pick else "all"),
        height=36 * (min(len(view), 6) + 1) + 3,
        width="stretch",
        column_config={
            "데이터명": st.column_config.TextColumn(width="large"),
            "연결 카테고리": st.column_config.NumberColumn(format="%d개", width="small"),
            "최고 유사도": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1, width="small"),
            "선택 칸 유사도": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1, width="small"),
        },
    )
    sel_rows = list(event.selection.rows) if event is not None else []
    selected_id = str(list_df.iloc[sel_rows[0]]["data_id"]) if sel_rows and sel_rows[0] < len(list_df) else str(list_df.iloc[0]["data_id"])

    selected = filtered[filtered["data_id"].eq(selected_id)]
    if selected.empty:
        selected = top_options.iloc[[0]]
        selected_id = str(selected.iloc[0]["data_id"])
    row = selected.iloc[0]
    data_pairs = pairs[pairs["data_id"].eq(selected_id)].sort_values("similarity", ascending=False)
    data_links = data_pairs[data_pairs["linked"].eq(1)]
    reviewed = data_links[data_links["result"].eq("검수 후 연결")]
    excluded = data_pairs[data_pairs["linked"].eq(0)]

    multiplier = 4 if city == ALL_CITIES else 1
    left, right = st.columns([1.22, 1.0])
    with left:
        with st.container(border=True, height=600):
            st.markdown("**72개 카테고리 연결 지도**")
            if issue != ALL_ISSUES:
                counts = shown_links.groupby("goal").size().to_dict()
                tops = {
                    goal: shown_links[shown_links["goal"].eq(goal)].sort_values("similarity", ascending=False)["name"].head(4).tolist()
                    for goal in GOALS
                }
                zoom_cells = {}
                for goal in GOALS:
                    base = heat_cell(int(counts.get(goal, 0)), multiplier)
                    lines = [f"{name}" for name in tops[goal]] or ["연결 데이터 없음"]
                    zoom_cells[goal] = Cell(base.fill, f"연결 {int(counts.get(goal, 0)):,}건", base.text_color, lines)
                outline_goals = {link.goal: (SELECTED_DATA_COLOR, 7) for link in data_links.itertuples() if link.issue == issue}
                if ev_pick:
                    outline_goals[ev_pick["goal"]] = (SELECTED_CATEGORY_COLOR, 7)
                map_svg = issue_zoom_svg(issue, zoom_cells, outline_goals, "카드 색상: 연결 데이터 건수 · 목록: 유사도 상위 연결 데이터")
                map_caption = f"카테고리 지도 · {city} {issue} 6대 목표별 연결 확대"
            else:
                counts = shown_links.groupby(["goal", "issue"]).size().to_dict()
                cells = {(goal, iss): heat_cell(int(counts.get((goal, iss), 0)), multiplier) for goal in GOALS for iss in ISSUES}
                outlines = {(link.goal, link.issue): (SELECTED_DATA_COLOR, 6) for link in data_links.itertuples()}
                if ev_pick:
                    outlines[(ev_pick["goal"], ev_pick["issue"])] = (SELECTED_CATEGORY_COLOR, 7)
                map_svg = full_map_svg(cells, outlines, highlight_goal=ev_pick["goal"] if ev_pick else None, highlight_issue=ev_pick["issue"] if ev_pick else None)
                map_caption = (
                    "카테고리 지도 · 4개 시 합계 72개 카테고리 연결 건수"
                    if city == ALL_CITIES
                    else f"카테고리 지도 · {city} 72개 카테고리 연결 건수"
                )
            first_link = data_links.iloc[0] if not data_links.empty else None
            clicked = render_map_click(
                map_svg,
                "evid_map",
                map_caption,
                f"선택 데이터 · {row['name']}",
                [
                    ("지방정부", str(row["city"])),
                    ("관리부서", str(row["dept"])),
                    ("데이터명", str(row["name"])),
                    (
                        "최고 유사도",
                        f"{first_link['similarity']:.2f} · {first_link['result']}" if first_link is not None else "연결 없음",
                    ),
                    (
                        "연결 카테고리",
                        (str(first_link["category"]) + (f" 외 {len(data_links) - 1}개" if len(data_links) > 1 else ""))
                        if first_link is not None
                        else "없음",
                    ),
                    (
                        "검수 후 연결",
                        f"{reviewed.iloc[0]['category']} {reviewed.iloc[0]['similarity']:.2f}" if not reviewed.empty else "없음",
                    ),
                    (
                        "제외 후보",
                        f"{excluded.iloc[0]['category']} {excluded.iloc[0]['similarity']:.2f}" if not excluded.empty else "없음",
                    ),
                    ("근거 항목", str(first_link["evidence"]) if first_link is not None else "설명·항목명 보완 필요"),
                ],
                "색 = 그 칸에 분류된 데이터 건수(진단 상태 아님)",
                grid_legend(multiplier),
            )
            st.caption("칸을 누르면 그 카테고리의 연결 데이터만 조회(다시 누르면 해제) · 이슈 이름을 누르면 이슈 확대 · 주황 테두리: 선택 데이터의 연결 카테고리 · 녹색 테두리: 선택 카테고리")
            if clicked:
                kind, value = clicked
                if kind == "issue":
                    go_issue(value)
                else:
                    goal_, issue_ = value.split("|")[-2:]
                    same = ev_pick is not None and ev_pick["goal"] == goal_ and ev_pick["issue"] == issue_
                    if same:
                        st.session_state.pop("evid_pick", None)
                    else:
                        st.session_state["evid_pick"] = {"goal": goal_, "issue": issue_}
                    st.rerun()
    with right:
        with st.container(border=True, height=600):
            st.markdown(f"**선택 데이터 · {row['name']}**")
            st.caption(f"{row['city']} · {row['dept']} · {row['link_label']} · {row['source']} 데이터")
            with st.container(horizontal=True):
                st.metric("최고 유사도", f"{row['top_similarity']:.2f}")
                st.metric("연결 카테고리", f"{int(row['link_count'])}개")
            st.progress(int(round(row["top_similarity"] * 100)), text="카테고리 판정 유사도")
            fill_percent = int(np.clip(round(row["meta_fill_ratio"] * 100), 0, 100))
            st.progress(fill_percent, text=f"메타정보 기재율 {row['meta_fill_ratio'] * 100:.1f}%")
            dict_ratio = data_pairs["dict_match"].ne("일치 없음").mean() if not data_pairs.empty else 0.0
            st.progress(int(np.clip(round(dict_ratio * 100), 0, 100)), text="용어 사전 일치 비율")
            st.table(
                {
                    "지방정부": str(row["city"]),
                    "관리부서": str(row["dept"]),
                    "도메인": str(row["domain"]),
                    "자료 형태": str(row["form"]),
                    "갱신주기": str(row["update_cycle"]),
                    "공간단위": str(row["spatial_unit"]),
                    "항목명": str(row["items"]) or "미기재",
                },
                border="horizontal",
                width="stretch",
            )
    render_evidence_section(data_pairs, row)


# ---------------------------------------------------------------------------- 공백 진단·확보 우선순위
@st.cache_data(show_spinner=False)
def build_excel(city: str, _data_key: str, diagnosis: pd.DataFrame, needs: pd.DataFrame, inventory: pd.DataFrame, pairs: pd.DataFrame, duplicates: pd.DataFrame) -> bytes:
    diag = scope_frame(diagnosis, city)[
        ["city", "category", "status", "need_count", "held_count", "gap_index", "importance", "feasibility", "priority_score", "priority_rank", "priority_group", "missing_core", "action", "linked_count"]
    ].copy()
    diag.columns = ["지방정부", "카테고리", "상태", "필요 종", "보유 종", "공백지수", "정책 중요도", "확보 가능성", "우선점수", "확보 순위", "확보 구분", "미보유 핵심", "확보 조치", "연결 데이터"]
    need = scope_frame(needs, city)[["city", "category", "need_name", "core", "held", "best_match", "match_similarity"]].copy()
    need.columns = ["지방정부", "카테고리", "필요 데이터", "핵심", "보유", "대조 데이터", "유사도"]
    inv = scope_frame(inventory, city)[["data_id", "city", "dept", "domain", "name", "overview", "items", "form", "update_cycle", "spatial_unit", "source", "link_count", "top_similarity"]].copy()
    inv.columns = ["번호", "지방정부", "관리부서", "도메인", "데이터명", "개요", "항목명", "자료 형태", "갱신주기", "공간단위", "원천", "연결 수", "최고 유사도"]
    pair = scope_frame(pairs, city)[["data_id", "name", "category", "similarity", "dict_match", "result", "evidence"]].copy()
    pair.columns = ["번호", "데이터명", "카테고리", "유사도", "용어 사전", "결과", "근거 항목"]
    dup = scope_frame(duplicates, city)[["city", "name_a", "dept_a", "name_b", "dept_b", "similarity", "status"]].copy()
    dup.columns = ["지방정부", "데이터 A", "부서 A", "데이터 B", "부서 B", "유사도", "상태"]
    return to_xlsx({"카테고리 진단": diag, "필요 데이터 대조": need, "데이터 관리 목록": inv, "카테고리 판정": pair, "부서 간 중복 후보": dup})


def build_report_html(city: str, diagnosis: pd.DataFrame, inventory: pd.DataFrame, duplicates: pd.DataFrame, map_svg: str) -> str:
    diag = scope_frame(diagnosis, city)
    inv = scope_frame(inventory, city)
    counts = diag["status"].value_counts()
    ranked = ranked_diagnosis(diagnosis, city)
    top = ranked[ranked["rank"].gt(0)].head(10)[["rank", "label", "status", "gap_index", "importance", "priority_group", "action"]]
    top.columns = ["순위", "카테고리", "상태", "공백지수", "중요도", "확보 구분", "확보 조치"]
    dup = scope_frame(duplicates, city)[["name_a", "dept_a", "name_b", "dept_b", "similarity", "status"]]
    dup.columns = ["데이터 A", "부서 A", "데이터 B", "부서 B", "유사도", "상태"]
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{city} 데이터 분류·진단 보고서</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;color:#131416;margin:28px;}}h1{{color:#1c589c;font-size:22px;}}h2{{color:#1c589c;font-size:16px;margin-top:24px;}}
table{{border-collapse:collapse;width:100%;font-size:12px;}}th{{background:#1c589c;color:#fff;padding:5px;}}td{{border-bottom:1px solid #d6e0eb;padding:4px 5px;}}
.kpi{{display:flex;gap:12px;}}.kpi div{{border:1px solid #d6e0eb;border-radius:8px;padding:8px 12px;flex:1;}}.kpi b{{display:block;font-size:20px;color:#1c589c;}}
svg{{width:100%;height:auto;}}@media print{{body{{margin:10mm;}}}}</style></head><body>
<h1>{city} 데이터 분류·진단 결과 보고서(개방 메타정보 시험 분류)</h1><p>지속가능발전 데이터 분류·진단 POC · 수집 2026-11-28 · 인쇄 메뉴에서 PDF로 저장할 수 있습니다.</p>
<div class="kpi"><div>수집 데이터<b>{len(inv):,}건</b></div><div>데이터 충족도<b>{counts.get('충족', 0) / len(diag) * 100:.0f}%</b></div>
<div>충족·보강 필요·확보 검토<b>{counts.get('충족', 0)} · {counts.get('보강 필요', 0)} · {counts.get('확보 검토', 0)}</b></div></div>
<h2>72개 카테고리 상태 지도</h2>{map_svg}
<h2>확보 우선순위 상위 10</h2>{top.to_html(index=False, float_format=lambda v: f'{v:.2f}')}
<h2>부서 간 중복 관리 후보</h2>{dup.to_html(index=False)}
</body></html>"""


def render_priority_matrix(scope: pd.DataFrame, focus_labels: list[str], selected_label: str) -> None:
    frame = scope[scope["gap_index"].gt(0)].copy()
    frame["x"] = np.where(frame["feasibility"].eq("높음"), 0.75, 0.25) + frame["label"].map(lambda t: jitter(t, 0.36))
    frame["y"] = frame["importance_score"] + frame["label"].map(lambda t: jitter(t + "y", 0.5))
    frame["강조"] = np.where(frame["label"].eq(selected_label), "선택", np.where(frame["label"].isin(focus_labels), "상위", "기타"))
    points = alt.Chart(frame).mark_circle(opacity=0.85, stroke="#FFFFFF", strokeWidth=1).encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[0, 1]), title="확보 가능성(가정: 시 75곳 보유 비율 50% 기준)  낮음 ◀  ▶ 높음", axis=alt.Axis(labels=False, ticks=False, grid=False)),
        y=alt.Y("y:Q", scale=alt.Scale(domain=[0.6, 3.4]), title="정책 중요도", axis=alt.Axis(values=[1, 2, 3], labelExpr="datum.value == 3 ? '상' : datum.value == 2 ? '중' : '하'", grid=False)),
        size=alt.Size("gap_index:Q", scale=alt.Scale(domain=[0, 1], range=[30, 420]), legend=alt.Legend(title="공백지수", orient="bottom")),
        color=alt.Color("priority_group:N", scale=alt.Scale(domain=PRIORITY_GROUPS, range=[GROUP_COLORS[g] for g in PRIORITY_GROUPS]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("label:N", title="카테고리"), alt.Tooltip("status:N", title="상태"), alt.Tooltip("gap_index:Q", title="공백지수", format=".2f"), alt.Tooltip("importance:N", title="중요도"), alt.Tooltip("feasibility:N", title="확보 가능성"), alt.Tooltip("priority_group:N", title="확보 구분")],
    )
    ring = alt.Chart(frame[frame["강조"].ne("기타")]).mark_circle(fillOpacity=0, strokeWidth=3, size=600).encode(
        x="x:Q", y="y:Q", stroke=alt.Stroke("강조:N", scale=alt.Scale(domain=["상위", "선택"], range=[TOP_PRIORITY_COLOR, SELECTED_CATEGORY_COLOR]), legend=None)
    )
    show = set(focus_labels[:5]) | {selected_label}
    marked = frame[frame["label"].isin(show)].sort_values("x").reset_index(drop=True)
    upper = alt.Chart(marked.iloc[::2]).mark_text(dy=-20, fontSize=11, fontWeight="bold", color="#131416").encode(x="x:Q", y="y:Q", text="label:N")
    lower = alt.Chart(marked.iloc[1::2]).mark_text(dy=22, fontSize=11, fontWeight="bold", color="#131416").encode(x="x:Q", y="y:Q", text="label:N")
    names = upper + lower
    quadrant = pd.DataFrame(
        {"x": [0.03, 0.97, 0.03, 0.97], "y": [3.32, 3.32, 0.68, 0.68], "t": ["협의 후 확보", "즉시 확보", "중장기 검토", "연계 검토"], "a": ["left", "right", "left", "right"]}
    )
    labels_left = alt.Chart(quadrant[quadrant["a"].eq("left")]).mark_text(align="left", fontSize=13, fontWeight="bold", color="#58616a").encode(x="x:Q", y="y:Q", text="t:N")
    labels_right = alt.Chart(quadrant[quadrant["a"].eq("right")]).mark_text(align="right", fontSize=13, fontWeight="bold", color="#58616a").encode(x="x:Q", y="y:Q", text="t:N")
    vrule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(color="#b1b8be", strokeDash=[4, 4]).encode(x="x:Q")
    hrule = alt.Chart(pd.DataFrame({"y": [2.5]})).mark_rule(color="#b1b8be", strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart((vrule + hrule + labels_left + labels_right + points + ring + names).properties(height=380))


def render_diagnosis_detail(data: dict[str, object], city: str, focus: pd.DataFrame, row: pd.Series, scope_all: pd.DataFrame) -> None:
    diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
    inventory: pd.DataFrame = data["inventory"]  # type: ignore[assignment]
    duplicates: pd.DataFrame = data["duplicates"]  # type: ignore[assignment]
    st.markdown("**진단·우선순위 상세 · 확보 우선순위 매트릭스, 공백지수 목록, 보강 참고, 부서 간 중복 후보**")
    m1, m2 = st.columns([1.2, 1])
    with m1:
        with st.container(border=True, height=470):
            st.markdown("**확보 우선순위 매트릭스(정책 중요도 × 확보 가능성)**")
            render_priority_matrix(scope_all, focus["label"].head(10).tolist(), str(row["label"]))
            if len(focus) > 10:
                st.caption("테두리는 상위 10개, 이름은 상위 5개와 선택 카테고리만 표시(나머지는 점에 마우스를 올리면 표시)")
    with m2:
        with st.container(border=True, height=470):
            st.markdown("**공백지수 목록 · 확보 우선 검토(공백지수 × 정책 중요도 순)**")
            gap_list = scope_all[scope_all["rank"].gt(0)].sort_values("rank").head(30)[["rank", "label", "gap_index", "importance", "priority_group", "action"]].copy()
            gap_list.columns = ["순위", "카테고리", "공백지수", "중요도", "확보 구분", "확보 조치"]
            st.dataframe(
                gap_list,
                hide_index=True,
                height=395,
                column_config={
                    "순위": st.column_config.NumberColumn(width="small"),
                    "카테고리": st.column_config.TextColumn(pinned=True),
                    "공백지수": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                },
            )
    q1, q3 = st.columns([1, 1.25])  # 한 줄 최대 2개
    q2 = st.container()  # 중복 후보 표는 아래 전체 폭
    with q1:
        with st.container(border=True, height=400):
            inv = scope_frame(inventory, city)
            st.markdown("**보강 참고 · 메타정보 기재 현황**")
            frame = pd.DataFrame({"항목": ["설명·키워드(항목명) 기재", "갱신주기 기재", "읍면동 이하 공간단위"], "비율": [inv["required_ok"].mean() * 100, inv["cycle_ok"].mean() * 100, inv["spatial_unit"].isin(["읍면동", "좌표(주소)", "시설 단위"]).mean() * 100]})
            st.altair_chart(simple_bar(frame, "항목", "비율", sort=list(frame["항목"]), height=170, fmt=".0f", domain=[0, 100]))
            st.caption("데이터 값은 보지 않습니다. 갱신 시점이 없거나 시 전체 단위뿐인 목록은 「보강 필요」의 활용성 부족 유형으로 안내합니다.")
    with q2:
        with st.container(border=True, height=400):
            dup = scope_frame(duplicates, city)
            st.markdown(f"**부서 간 중복 후보 {len(dup)}쌍(담당자 결정 대기 {int(dup['status'].eq('담당자 결정 대기').sum())})**")
            view = dup[["city", "name_a", "dept_a", "name_b", "dept_b", "similarity", "status"]].copy()
            view.columns = ["지방정부", "데이터 A", "부서 A", "데이터 B", "부서 B", "유사도", "상태"]
            st.dataframe(view, hide_index=True, height=290, width="stretch", column_config={"유사도": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
            st.caption("같은 시, 서로 다른 부서의 메타정보 유사도 기준값 이상 쌍 · 최종 결정은 담당자")
    with q3:
        with st.container(border=True, height=400):
            st.markdown("**목표별·이슈별 충족도 비교**")
            diag = scope_frame(diagnosis, city)
            tab_goal, tab_issue, tab_city = st.tabs(["6대 목표별", "12대 이슈별", "4개 시 비교"])
            with tab_goal:
                goal = diag.groupby("goal")["status"].apply(lambda s: s.eq("충족").mean() * 100).reindex(GOALS).rename("충족도").reset_index()
                st.altair_chart(simple_bar(goal, "goal", "충족도", sort=GOALS, height=250, fmt=".0f", domain=[0, 100], x_title="충족도(%)"))
            with tab_issue:
                issue = diag.groupby("issue")["status"].apply(lambda s: s.eq("충족").mean() * 100).reindex(ISSUES).rename("충족도").reset_index()
                st.altair_chart(simple_bar(issue, "issue", "충족도", color="#0b78cb", sort=ISSUES, height=270, fmt=".0f", domain=[0, 100], x_title="충족도(%)"))
            with tab_city:
                grid = diagnosis.groupby(["city", "goal"])["status"].apply(lambda s: s.eq("충족").mean() * 100).rename("충족도").reset_index()
                heat = alt.Chart(grid).encode(
                    x=alt.X("goal:N", sort=GOALS, title=None, axis=alt.Axis(labelAngle=0, labelExpr=GOAL_LABEL_EXPR)),
                    y=alt.Y("city:N", title=None),
                )
                rect = heat.mark_rect(cornerRadius=3).encode(color=alt.Color("충족도:Q", scale=alt.Scale(domain=[0, 100], range=["#eef2f7", "#1c589c"]), legend=None), tooltip=["city:N", "goal:N", alt.Tooltip("충족도:Q", format=".0f")])
                text = heat.mark_text(fontSize=12, fontWeight="bold").encode(
                    text=alt.Text("충족도:Q", format=".0f"), color=alt.condition(alt.datum["충족도"] > 50, alt.value("#FFFFFF"), alt.value("#131416"))
                )
                st.altair_chart((rect + text).properties(height=240))
                st.caption("4개 시 비교표는 행정안전부를 거쳐 각 시에 공유(공통 공백과 시별 고유 공백 확인)")

    with st.container(border=True):
        st.markdown("**비교·내려받기**")
        diag_city = diagnosis if city == ALL_CITIES else diagnosis[diagnosis["city"].eq(city)]
        if city == ALL_CITIES:
            map_svg = city_grid_svg(
                {name: {(r.goal, r.issue): status_cell(pd.Series(r._asdict())) for r in diagnosis[diagnosis["city"].eq(name)].itertuples()} for name in CITIES},
                {name: f"{name} · 데이터 충족도 {fmt_pct(diagnosis[diagnosis['city'].eq(name)]['status'].eq('충족').mean())}" for name in CITIES},
            )
        else:
            map_svg = status_map(diag_city, [(r.goal, r.issue) for r in focus.itertuples()], None)
        file_tag = "4개시" if city == ALL_CITIES else city
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                ":material/table_view: 분석결과 엑셀 내려받기",
                build_excel(city, "v1", diagnosis, data["needs"], inventory, data["pairs"], duplicates),  # type: ignore[arg-type]
                file_name=f"{file_tag}_데이터분류진단_분석결과.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        with d2:
            st.download_button(
                ":material/image: 72개 카테고리 지도 이미지(SVG)",
                map_svg.encode("utf-8"),
                file_name=f"{file_tag}_72개카테고리_상태지도.svg",
                mime="image/svg+xml",
                width="stretch",
            )
        with d3:
            st.download_button(
                ":material/description: 진단 보고서(HTML, 인쇄 시 PDF)",
                build_report_html(city, diagnosis, inventory, duplicates, map_svg).encode("utf-8"),
                file_name=f"{file_tag}_데이터분류진단_보고서.html",
                mime="text/html",
                width="stretch",
            )
        st.caption("엑셀: 카테고리 진단·필요 데이터 대조·데이터 관리 목록·카테고리 판정·부서 간 중복 후보 5개 시트 · 화면 구성은 행정안전부와 주관기관 요구로 확정")


def render_diagnosis_page(data: dict[str, object], city: str, issue: str) -> None:
    diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
    needs: pd.DataFrame = data["needs"]  # type: ignore[assignment]
    ranked = ranked_diagnosis(diagnosis, city)
    scope = ranked if issue == ALL_ISSUES else ranked[ranked["issue"].eq(issue)].copy()
    eligible = scope.reset_index(drop=True)

    st.subheader("공백 진단·확보 우선순위")
    st.caption("확보 우선순위가 매겨진 카테고리를 순위대로 지도와 표에서 확인(표시 개수 선택: 상위 3·5·10·20·50·전체)")
    with st.expander(":material/help: 진단·우선순위 기준(정책 중요도 · 확보 가능성 · 확보 구분은 어떻게 정하나요?)"):
        st.markdown(CRITERIA_MD)
    if issue != ALL_ISSUES:
        candidate_count = 1
        st.caption(f"분석 범위: {city} {issue} · 선택 이슈 상세 진단")
    else:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            n_gap = int(eligible["gap_index"].gt(0).sum())
            candidate_count = st.segmented_control(
                "표시 카테고리 수",
                [3, 5, 10, 20, 50, "전체"],
                default=3,
                format_func=lambda value: f"전체({n_gap}개)" if value == "전체" else f"상위 {value}개",
                required=True,
                key="candidate_n",
            )
            _g = eligible[eligible["gap_index"].gt(0)]["status"].value_counts()
            st.caption(f"분석 범위: {city} · 우선순위 대상 {n_gap}개(확보 검토 {int(_g.get('확보 검토', 0))} · 보강 필요 {int(_g.get('보강 필요', 0))} · 충족이나 필요 데이터 일부 미보유 {int(_g.get('충족', 0))})")
            candidate_count = n_gap if candidate_count == "전체" else min(int(candidate_count), max(n_gap, 1))

    if issue != ALL_ISSUES:
        focus = eligible.head(1).copy()
    else:  # 우선순위 대상(보강 필요·확보 검토)만, 없으면 1위 행
        focus = eligible[eligible["gap_index"].gt(0)].head(int(candidate_count)).copy()
        if focus.empty:
            focus = eligible.head(1).copy()

    with st.container(horizontal=True):
        st.metric("표시 카테고리", f"{len(focus)}개", border=True)
        st.metric("필요 데이터", f"{int(focus['need_count'].sum())}종", border=True)
        st.metric("보유 데이터", f"{int(focus['held_count'].sum()):,}종", border=True)
        st.metric("추가 확보 필요", f"{int(focus['missing_count'].sum())}종", border=True)

    # 선택 카테고리: 목록 상자 대신 지도 칸을 눌러 고른다(기본값은 확보 순위 1위)
    pick = st.session_state.get("prio_pick")
    row = focus.iloc[0]
    if pick:
        hit = ranked[ranked["goal"].eq(pick["goal"]) & ranked["issue"].eq(pick["issue"]) & ranked["city"].eq(pick["city"])]
        in_scope = (city == ALL_CITIES or pick["city"] == city) and (issue == ALL_ISSUES or pick["issue"] == issue)
        if in_scope and not hit.empty:
            row = hit.iloc[0]
    row_needs = needs[needs["city"].eq(row["city"]) & needs["category"].eq(row["category"])]

    map_col, rank_col = st.columns([1.3, 1])  # 한 줄 최대 2개
    summary_col = st.container()
    with map_col:
        with st.container(border=True, height=760):
            map_title = "카테고리 상태 지도 · 선택 이슈 확대" if issue != ALL_ISSUES else "72개 카테고리 상태 지도"
            st.markdown(f"**{map_title}**")
            if issue != ALL_ISSUES:
                diagnosis_city = diagnosis[diagnosis["city"].eq(city)]
                map_svg = status_zoom(diagnosis_city, needs[needs["city"].eq(city)], issue, str(row["goal"]))
                map_caption = f"상태 지도 · {city} {issue} · 선택 카테고리 {row['goal']}"
            elif city == ALL_CITIES:
                city_cells = {
                    name: {(r.goal, r.issue): status_cell(pd.Series(r._asdict())) for r in diagnosis[diagnosis["city"].eq(name)].itertuples()}
                    for name in CITIES
                }
                titles = {
                    name: f"{name} · 데이터 충족도 {fmt_pct(diagnosis[diagnosis['city'].eq(name)]['status'].eq('충족').mean())}"
                    for name in CITIES
                }
                outlines = {(r.city, r.goal, r.issue): (TOP_PRIORITY_COLOR, 3) for r in focus.itertuples()}
                outlines[(row["city"], row["goal"], row["issue"])] = (SELECTED_CATEGORY_COLOR, 4)
                map_svg = city_grid_svg(city_cells, titles, outlines)
                map_caption = "상태 지도 · 4개 시 72개 카테고리 비교"
            else:
                diagnosis_city = diagnosis[diagnosis["city"].eq(city)]
                top_keys = [(r.goal, r.issue) for r in focus.head(10).itertuples()]  # 많이 고르면 지도가 테두리로 덮이므로 10개까지
                map_svg = status_map(diagnosis_city, top_keys, (str(row["goal"]), str(row["issue"])))
                map_caption = f"상태 지도 · {city} 확보 우선 상위 {len(focus)}개 카테고리" + (" (적색 테두리는 상위 10개)" if len(focus) > 10 else "")
            card_rows = [
                (("[핵심] " if need.core else "") + str(need.need_name), f"{'보유' if need.held else '없음'} {need.match_similarity:.2f}")
                for need in row_needs.itertuples()
            ]
            card_rows += [
                ("상태 · 공백지수", f"{row['status']} · {row['gap_index']:.2f}"),
                ("확보 구분", str(row["priority_group"])),
            ]
            clicked = render_map_click(
                map_svg,
                "prio_map",
                map_caption,
                str(row["label"]),
                card_rows,
                "진단 상태",
                VILLAGE_LEGEND,
            )
            if issue != ALL_ISSUES:
                st.caption("카드를 누르면 해당 카테고리 조회 · 카드 색상: 진단 상태 · 녹색 테두리: 선택 카테고리 · 숫자: 필요 데이터와 대조한 유사도")
            else:
                st.caption("칸을 누르면 해당 카테고리 조회 · 이슈 이름을 누르면 이슈 확대 · 적색 테두리: 확보 우선 상위 · 녹색 테두리: 선택 카테고리")
            if clicked:
                kind, value = clicked
                if kind == "issue":
                    go_issue(value)
                else:
                    parts = value.split("|")
                    target_city = parts[0] if len(parts) == 3 else str(row["city"])
                    goal_, issue_ = parts[-2], parts[-1]
                    st.session_state["prio_pick"] = {"city": target_city, "goal": goal_, "issue": issue_}
                    st.rerun()

    with rank_col:
        with st.container(border=True, height=760):
            st.markdown("**확보 우선순위**")
            table = focus[["rank", "label", "gap_index", "importance", "held_ratio", "priority_score", "priority_group"]].copy()
            table["held_ratio"] = table["held_ratio"] * 100
            table.columns = ["순위", "카테고리", "공백지수", "중요도", "보유율", "우선점수", "구분"]
            st.dataframe(
                table,
                hide_index=True,
                height=36 * (min(len(table), 6) + 1) + 3,  # 6행 넘으면 표 안에서 스크롤
                column_config={
                    "순위": st.column_config.NumberColumn(width="small"),
                    "카테고리": st.column_config.TextColumn(pinned=True),
                    "공백지수": st.column_config.NumberColumn(format="%.2f", help="1 − 보유 종 수 ÷ 필요 종 수"),
                    "중요도": st.column_config.TextColumn(help=HELP_IMPORTANCE),
                    "보유율": st.column_config.NumberColumn(format="%.0f%%"),
                    "우선점수": st.column_config.NumberColumn(format="%.2f", help="공백지수 × 정책 중요도 점수(상3·중2·하1)"),
                    "구분": st.column_config.TextColumn(help=HELP_GROUP),
                },
            )
            st.markdown(f"**{row['label']} · {row['priority_group']}**")
            st.altair_chart(horizontal_score_chart(score_bar_data(row)).properties(height=150))
            # 미보유 데이터: 필요 데이터 대조표에서 직접 센다(핵심 = KSA 핵심 지표)
            missing = row_needs[row_needs["held"].astype(int).eq(0)]
            missing_core = missing[missing["core"].astype(int).eq(1)]
            missing_sub = missing[missing["core"].astype(int).eq(0)]
            with st.container(horizontal=True):
                st.metric("확보 순위", f"{int(row['rank'])}위" if int(row["rank"]) > 0 else "해당 없음")
                st.metric("미보유 핵심", f"{len(missing_core)}종")
            st.html(missing_need_card(row, missing_core, missing_sub))

    with summary_col:
        s1, s2 = st.columns(2)
        with s1, st.container(border=True, height=330):
            st.markdown("**권역 내 상태 분포**")
            counts = scope["status"].value_counts().rename_axis("상태").reset_index(name="카테고리 수")
            counts["색상"] = counts["상태"].map(STATUS_HEX)
            chart = (
                alt.Chart(counts)
                .mark_bar(cornerRadiusEnd=5, height=18)
                .encode(
                    x=alt.X("카테고리 수:Q", title=None),
                    y=alt.Y(
                        "상태:N",
                        sort=STATUS_ORDER,
                        title=None,
                    ),
                    color=alt.Color(
                        "상태:N",
                        scale=alt.Scale(domain=counts["상태"].tolist(), range=counts["색상"].tolist()),
                        legend=None,
                    ),
                    tooltip=["상태:N", "카테고리 수:Q"],
                )
                .properties(height=140)
            )
            st.altair_chart(chart)
        with s2, st.container(border=True, height=330):
            st.markdown("**선택 카테고리 요약**")
            st.table(
                {
                    "카테고리": str(row["category"]),
                    "필요": f"{int(row['need_count'])}종",
                    "보유": f"{int(row['held_count'])}종",
                    "공백지수": f"{row['gap_index']:.2f}",
                    "조치": str(row["action"]),
                },
                border="horizontal",
                width="stretch",
            )

    render_diagnosis_detail(data, city, focus, row, ranked)


# ---------------------------------------------------------------------------- 모델 검증
@st.cache_data(show_spinner="재표본추출 신뢰구간을 계산하는 중입니다…")
def cached_ci(sample: pd.DataFrame, model: str, threshold: float) -> dict[str, tuple[float, float]]:
    return bootstrap_ci(sample, model, threshold)


def target_delta(name: str, value: float, lower_is_better: bool = False) -> tuple[str, str]:
    target = TARGETS[name]
    ok = value <= target if lower_is_better else value >= target
    if name in ("판정 정확도", "진단 일치율", "소요시간 감소율"):
        label = f"목표 {target * 100:.0f}% {'이하' if lower_is_better else '이상'}"
    else:
        label = f"목표 {target:.2f} {'이하' if lower_is_better else '이상'}"
    return f"{label} · {'충족' if ok else '미달'}", "normal" if ok else "inverse"


def render_validation_page(data: dict[str, object], city: str) -> None:
    sample: pd.DataFrame = data["validation"]  # type: ignore[assignment]
    if sample.empty:
        st.subheader("모델 검증")
        st.info("실제 4개 시 결과에 대한 모델 검증은 KSA와 정답 표본(카테고리 기준표·판정자 2인)을 확정한 뒤 제공합니다. 현재 분류기는 정답셋 v0.1(판정자 1인) 보정 매개변수를 쓰며, 그때 검증용 F1은 0.50~0.56이었습니다.")
        st.caption("이전 가상 예시 검증 화면은 2026-10-26 패키지에 그대로 있습니다.")
        return
    check = scope_frame(data["diagnosis_check"], city)  # type: ignore[arg-type]
    times = scope_frame(data["work_time"], city)  # type: ignore[arg-type]
    st.subheader("모델 검증")
    st.caption("제안서 검증 방안의 혼동행렬, ROC·AUC, RMSE·결정계수(R²), 95% 신뢰구간, 맥니마 검정을 가상 검증 자료로 시연")
    c1, c2 = st.columns([1.6, 1], vertical_alignment="bottom")
    with c1:
        model = st.segmented_control("비교 모델", MODELS, default="multilingual-E5", required=True, key="validation_model")
    with c2:
        threshold = st.slider("연결 기준값", 0.50, 0.90, BASE_THRESHOLD, 0.01, key="validation_threshold", help="키워드 일치는 사전 일치 여부(1/0)만 있어 기준값과 무관")
    model = str(model)
    scores = model_scores(sample, model, threshold)
    diag_scores = diagnosis_scores(check)
    reduction = 1 - times["after_min"].sum() / times["before_min"].sum()

    with st.container(horizontal=True):
        for name, value, fmt, lower in [
            ("판정 정확도", scores["판정 정확도"], "{:.1%}", False),
            ("재현율", scores["재현율"], "{:.3f}", False),
            ("다중 매핑 F1", scores["다중 매핑 F1"], "{:.3f}", False),
            ("ROC·AUC", scores["ROC·AUC"], "{:.3f}", False),
            ("진단 일치율", diag_scores["진단 일치율"], "{:.1%}", False),
            ("RMSE", diag_scores["RMSE"], "{:.3f}", True),
            ("R²", diag_scores["R²"], "{:.2f}", False),
            ("소요시간 감소율", reduction, "{:.0%}", False),
        ]:
            delta, color = target_delta(name, value, lower)
            label = {"RMSE": "공백지수 RMSE", "R²": "결정계수 R²"}.get(name, name)
            st.metric(label, fmt.format(value), delta, delta_color=color, delta_arrow="off", border=True)

    labels = sample["label"].to_numpy()
    r1, r2 = st.columns([1.25, 1])
    with r1:
        with st.container(border=True, height=450):
            st.markdown("**ROC 곡선(기준값과 무관한 판별력)**")
            curves = []
            for name in MODELS:
                curve = roc_curve(labels, sample[name].to_numpy())
                curve["모델"] = f"{name} · AUC {model_scores(sample, name, threshold)['ROC·AUC']:.3f}"
                curve["key"] = name
                curves.append(curve)
            roc = pd.concat(curves, ignore_index=True)
            legend_domain = [roc.loc[roc["key"].eq(m), "모델"].iloc[0] for m in MODELS]
            lines = alt.Chart(roc).mark_line().encode(
                x=alt.X("FPR:Q", title="오연결률(FPR)", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("TPR:Q", title="재현율(TPR)", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("모델:N", scale=alt.Scale(domain=legend_domain, range=[MODEL_COLORS[m] for m in MODELS]), legend=alt.Legend(orient="bottom-right", title=None)),
                strokeWidth=alt.condition(alt.datum.key == model, alt.value(4), alt.value(1.6)),
                detail="key:N",
            )
            diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#b1b8be").encode(x="x:Q", y="y:Q")
            cm = confusion(labels, predict(sample[model].to_numpy(), model, threshold))
            point_frame = pd.DataFrame({"x": [cm["FP"] / (cm["FP"] + cm["TN"])], "y": [cm["TP"] / (cm["TP"] + cm["FN"])], "t": [f"기준값 {threshold:.2f}"]})
            point = alt.Chart(point_frame).mark_point(filled=True, size=160, color=CHART_ORANGE).encode(x="x:Q", y="y:Q")
            point_label = alt.Chart(point_frame).mark_text(align="left", dx=10, dy=12, fontSize=12, fontWeight="bold", color=CHART_ORANGE).encode(x="x:Q", y="y:Q", text="t:N")
            st.altair_chart((diagonal + lines + point + point_label).properties(height=360))
    with r2:
        with st.container(border=True, height=450):
            st.markdown(f"**혼동행렬 열지도 · {model} · 기준값 {threshold:.2f}**")
            matrix = pd.DataFrame(
                {
                    "정답": ["연결", "연결", "제외", "제외"],
                    "판정": ["연결", "제외", "연결", "제외"],
                    "구분": ["TP 맞게 연결", "FN 누락", "FP 오연결", "TN 맞게 제외"],
                    "쌍": [cm["TP"], cm["FN"], cm["FP"], cm["TN"]],
                }
            )
            matrix["비율"] = matrix["쌍"] / matrix["쌍"].sum()
            base = alt.Chart(matrix).encode(
                x=alt.X("판정:N", sort=["연결", "제외"], title="모델 판정", axis=alt.Axis(orient="top", labelAngle=0)),
                y=alt.Y("정답:N", sort=["연결", "제외"], title="전문가 정답"),
            )
            rect = base.mark_rect(cornerRadius=6).encode(
                color=alt.Color("쌍:Q", scale=alt.Scale(range=["#eef2f7", "#1c589c"]), legend=None),
                tooltip=["구분:N", "쌍:Q", alt.Tooltip("비율:Q", format=".1%")],
            )
            code = base.mark_text(dy=-12, fontSize=14, fontWeight="bold").encode(
                text="구분:N", color=alt.condition(alt.datum["쌍"] > matrix["쌍"].max() * 0.45, alt.value("#FFFFFF"), alt.value("#131416"))
            )
            count = base.mark_text(dy=12, fontSize=18, fontWeight="bold").encode(
                text=alt.Text("쌍:Q", format=","), color=alt.condition(alt.datum["쌍"] > matrix["쌍"].max() * 0.45, alt.value("#FFFFFF"), alt.value("#131416"))
            )
            st.altair_chart((rect + code + count).properties(height=300))
            st.caption(f"후보 판정 쌍 {len(sample):,}개 · 정밀도 {scores['정밀도']:.3f} · 오연결률 {scores['오연결률']:.3f} · 정확도 = (TP + TN) ÷ 전체")

    with st.container(border=True):
        st.markdown("**모델별 성능과 95% 신뢰구간(데이터 단위 재표본추출 300회) · 적색 점선: 목표값**")
        rows, ci_rows = [], []
        for name in MODELS:
            s = model_scores(sample, name, threshold)
            ci = cached_ci(sample, name, round(threshold, 2))
            p_raw = mcnemar_p(sample, name, "키워드 일치", threshold) if name != "키워드 일치" else None
            p_value = "비교 기준" if p_raw is None else ("< 0.0001" if p_raw < 0.0001 else f"{p_raw:.4f}")
            passed = s["판정 정확도"] >= TARGETS["판정 정확도"] and s["재현율"] >= TARGETS["재현율"] and s["다중 매핑 F1"] >= TARGETS["다중 매핑 F1"] and s["ROC·AUC"] >= TARGETS["ROC·AUC"]
            rows.append(
                {
                    "모델": name,
                    "판정 정확도": s["판정 정확도"],
                    "재현율": s["재현율"],
                    "다중 매핑 F1": s["다중 매핑 F1"],
                    "ROC·AUC": s["ROC·AUC"],
                    "맥니마 p(키워드 대비)": p_value,
                    "목표 충족": "전 항목 충족" if passed else "미달 항목 있음",
                }
            )
            for metric, (low, high) in ci.items():
                ci_rows.append({"모델": name, "지표": metric, "값": s[metric], "하한": low, "상한": high})
        ci_frame = pd.DataFrame(ci_rows)
        metric_cols = [c for _ in range(2) for c in st.columns(2)]  # 한 줄 최대 2개
        for column, metric in zip(metric_cols, ["판정 정확도", "재현율", "다중 매핑 F1", "ROC·AUC"]):
            part = ci_frame[ci_frame["지표"].eq(metric)]
            low = max(0.0, float(part["하한"].min()) - 0.05)
            base = alt.Chart(part).encode(y=alt.Y("모델:N", sort=MODELS, title=None, axis=alt.Axis(labelLimit=120)))
            bars = base.mark_rule(size=3).encode(
                x=alt.X("하한:Q", scale=alt.Scale(domain=[low, 1.0]), title=metric), x2="상한:Q",
                color=alt.Color("모델:N", scale=alt.Scale(domain=MODELS, range=[MODEL_COLORS[m] for m in MODELS]), legend=None),
            )
            dots = base.mark_point(filled=True, size=90).encode(
                x="값:Q", color=alt.Color("모델:N", scale=alt.Scale(domain=MODELS, range=[MODEL_COLORS[m] for m in MODELS]), legend=None),
                tooltip=["모델:N", alt.Tooltip("값:Q", format=".3f"), alt.Tooltip("하한:Q", format=".3f"), alt.Tooltip("상한:Q", format=".3f")],
            )
            rule = alt.Chart(pd.DataFrame({"x": [TARGETS[metric]]})).mark_rule(color=TOP_PRIORITY_COLOR, strokeDash=[5, 3], size=2).encode(x="x:Q")
            with column:
                st.altair_chart((bars + dots + rule).properties(height=170))
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            column_config={
                "판정 정확도": st.column_config.NumberColumn(format="%.3f"),
                "재현율": st.column_config.NumberColumn(format="%.3f"),
                "다중 매핑 F1": st.column_config.NumberColumn(format="%.3f"),
                "ROC·AUC": st.column_config.NumberColumn(format="%.3f"),
            },
        )

    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True, height=360):
            st.markdown(f"**6대 목표별 다중 매핑 F1 · {model}(목표별 값 병기)**")
            goal_rows = []
            for goal in GOALS:
                part = sample[sample["goal"].eq(goal)]
                goal_rows.append({"목표": goal, "F1": model_scores(part, model, threshold)["다중 매핑 F1"]})
            goal_frame = pd.DataFrame(goal_rows)
            chart = simple_bar(goal_frame, "목표", "F1", sort=GOALS, height=250, fmt=".3f", domain=[0, 1])
            rule = alt.Chart(pd.DataFrame({"x": [TARGETS["다중 매핑 F1"]]})).mark_rule(color=TOP_PRIORITY_COLOR, strokeDash=[5, 3], size=2).encode(x="x:Q")
            st.altair_chart(chart + rule)
    with g2:
        with st.container(border=True, height=360):
            st.markdown(f"**진단 일치율 · 3 × 3 혼동행렬({city}, 1차 진단 대 현업 확인)**")
            cross = pd.crosstab(check["confirmed_status"], check["first_status"]).reindex(index=STATUS_ORDER, columns=STATUS_ORDER, fill_value=0)
            cross_frame = cross.stack().rename("카테고리").reset_index()
            cross_frame.columns = ["현업 확인", "1차 진단", "카테고리"]
            cross_frame["일치"] = cross_frame["현업 확인"].eq(cross_frame["1차 진단"])
            base = alt.Chart(cross_frame).encode(
                x=alt.X("1차 진단:N", sort=STATUS_ORDER, axis=alt.Axis(orient="top", labelAngle=0), title="1차 진단(현업 확인 전)"),
                y=alt.Y("현업 확인:N", sort=STATUS_ORDER, title="현업 확인"),
            )
            rect = base.mark_rect(cornerRadius=5).encode(
                color=alt.Color("카테고리:Q", scale=alt.Scale(range=["#eef2f7", "#1c589c"]), legend=None),
                stroke=alt.condition(alt.datum["일치"], alt.value(SELECTED_CATEGORY_COLOR), alt.value("#FFFFFF")),
                strokeWidth=alt.condition(alt.datum["일치"], alt.value(3), alt.value(1)),
                tooltip=["현업 확인:N", "1차 진단:N", "카테고리:Q"],
            )
            text = base.mark_text(fontSize=16, fontWeight="bold").encode(
                text="카테고리:Q", color=alt.condition(alt.datum["카테고리"] > cross_frame["카테고리"].max() * 0.45, alt.value("#FFFFFF"), alt.value("#131416"))
            )
            st.altair_chart((rect + text).properties(height=230))
            st.caption(f"대각선(청록 테두리) 합 ÷ 진단 대상 카테고리 = 진단 일치율 {diag_scores['진단 일치율'] * 100:.1f}%")
    h1, h2 = st.columns(2)
    with h1:
        with st.container(border=True, height=380):
            st.markdown(f"**공백지수 오차 · RMSE {diag_scores['RMSE']:.3f}, R² {diag_scores['R²']:.2f}**")
            scatter = check.groupby(["confirmed_gap", "first_gap"]).size().rename("카테고리").reset_index()
            points = alt.Chart(scatter).mark_circle(color=CHART_BLUE, opacity=0.75).encode(
                x=alt.X("confirmed_gap:Q", title="g: 현업 확인 공백지수", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("first_gap:Q", title="ĝ: 1차 진단 공백지수", scale=alt.Scale(domain=[0, 1])),
                size=alt.Size("카테고리:Q", scale=alt.Scale(range=[40, 600]), legend=None),
                tooltip=[alt.Tooltip("confirmed_gap:Q", format=".2f"), alt.Tooltip("first_gap:Q", format=".2f"), "카테고리:Q"],
            )
            line = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=CHART_ORANGE, strokeDash=[5, 3]).encode(x="x:Q", y="y:Q")
            st.altair_chart((line + points).properties(height=290))
            st.caption("주황 점선: 완전 일치(ĝ = g) · 원 크기: 카테고리 수 · RMSE = √(Σ(ĝ − g)² ÷ n)")
    with h2:
        with st.container(border=True, height=380):
            st.markdown(f"**보유 확인 업무 소요시간 · 적용 전후 {reduction * 100:.0f}% 감소**")
            work = times.groupby("task")[["before_min", "after_min"]].sum().reset_index().melt("task", var_name="구분", value_name="분")
            work["구분"] = work["구분"].map({"before_min": "적용 전", "after_min": "적용 후"})
            chart = alt.Chart(work).mark_bar(cornerRadiusEnd=3, height=9).encode(
                y=alt.Y("task:N", title=None, axis=alt.Axis(labelLimit=220)),
                yOffset=alt.YOffset("구분:N", sort=["적용 전", "적용 후"]),
                x=alt.X("분:Q", title="소요시간(분)"),
                color=alt.Color("구분:N", scale=alt.Scale(domain=["적용 전", "적용 후"], range=["#b1b8be", CHART_BLUE]), legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["task:N", "구분:N", "분:Q"],
            )
            st.altair_chart(chart.properties(height=290))
    st.caption("모든 값은 가상 검증 자료입니다. 목표값은 요건정의 단계에서 행정안전부·주관기관과 확정하고, 실제 모델 선정은 착수 후 조정용·검증용 표본으로 비교합니다.")


# ---------------------------------------------------------------------------- 진단 기준 시나리오
def render_scenario_page(data: dict[str, object], city: str) -> None:
    diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
    needs: pd.DataFrame = data["needs"]  # type: ignore[assignment]
    base = diagnosis if city == ALL_CITIES else diagnosis[diagnosis["city"].eq(city)]
    base_needs = needs if city == ALL_CITIES else needs[needs["city"].eq(city)]
    st.subheader("진단 기준 시나리오")
    st.caption("보유 판정 기준값, 충족 인정 비율, 즉시 확보 반영에 따른 진단 결과의 빠른 민감도 분석")
    with st.form("scenario_form", border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            secure_rate = st.slider(
                "즉시 확보 반영률",
                0,
                100,
                50,
                10,
                help="확보 구분이 '즉시 확보'인 카테고리의 미보유 필요 데이터 중 확보된다고 가정하는 비율",
            )
        with c2:
            ratio = st.slider("충족 인정 비율", 0.50, 1.00, BASE_RATIO, 0.01, help="보유 비율이 이 값 이상이면 '충족'로 판정(기본 2/3)")
        with c3:
            threshold = st.slider("보유 판정 기준값", 0.60, 0.80, BASE_THRESHOLD, 0.05, help="필요 데이터와 보유 데이터 메타정보의 유사도 기준")
        submitted = st.form_submit_button(":material/calculate: 시나리오 계산", type="primary")
    if submitted:
        st.toast("시나리오를 계산했습니다.")

    scenario = scenario_calculation(base_needs, base, secure_rate, ratio, threshold)
    total = len(base)
    base_secured = int(base["status"].eq("충족").sum())
    new_secured = int(scenario["status"].eq("충족").sum())
    base_rate = base_secured / total
    new_rate = new_secured / total

    with st.container(horizontal=True):
        st.metric("기준 데이터 충족도", fmt_pct(base_rate), border=True)
        st.metric("시나리오 충족도", fmt_pct(new_rate), f"{(new_rate - base_rate) * 100:+,.1f}%p", border=True)
        st.metric("확보 카테고리", f"{new_secured:,}개", f"{new_secured - base_secured:+,}개", border=True)
        st.metric("평균 공백지수", f"{scenario['gap_index'].mean():.2f}", border=True)

    compare = pd.DataFrame(
        {
            "구분": ["기준", "시나리오"] * 3,
            "상태": np.repeat(STATUS_ORDER, 2),
            "카테고리_수": [
                int(base["status"].eq(STATUS_ORDER[0]).sum()),
                int(scenario["status"].eq(STATUS_ORDER[0]).sum()),
                int(base["status"].eq(STATUS_ORDER[1]).sum()),
                int(scenario["status"].eq(STATUS_ORDER[1]).sum()),
                int(base["status"].eq(STATUS_ORDER[2]).sum()),
                int(scenario["status"].eq(STATUS_ORDER[2]).sum()),
            ],
        }
    )
    left, right = st.columns([1.45, 1])
    with left:
        with st.container(border=True):
            st.markdown("**기준 대비 진단 상태 변화**")
            chart = (
                alt.Chart(compare)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("상태:N", sort=STATUS_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("카테고리_수:Q", title="카테고리 수"),
                    xOffset="구분:N",
                    color=alt.Color("구분:N", scale=alt.Scale(domain=["기준", "시나리오"], range=[CHART_BLUE, CHART_ORANGE])),
                    tooltip=["상태:N", "구분:N", alt.Tooltip("카테고리_수:Q", format=",")],
                )
                .properties(height=330)
            )
            st.altair_chart(chart)
    with right:
        with st.container(border=True):
            st.markdown("**해석 범위**")
            st.table(
                {
                    "분석 범위": city,
                    "즉시 확보 반영": f"{secure_rate}%",
                    "충족 인정 비율": f"{BASE_RATIO:.2f} → {ratio:.2f}",
                    "보유 판정 기준값": f"{BASE_THRESHOLD:.2f} → {threshold:.2f}",
                    "계산 방식": "보유 종 수 ÷ 필요 종 수",
                },
                border="horizontal",
                width="stretch",
            )
            st.warning("이 화면은 빠른 민감도 분석입니다. 인코더 재판정·현업 확인·전문가 자문 결과는 다시 반영하지 않습니다.")


# ---------------------------------------------------------------------------- 분석 에이전트(채팅)
AGENT_SUGGESTIONS = [
    ("조회", "확보 우선순위가 가장 높은 카테고리는?"),
    ("조회", "확보 검토 카테고리만 보여줘"),
    ("근거 검색", "회복력 × 이동성 진단 결과 알려줘"),
    ("근거 검색", "교통약자 이동지원 운행내역 분류 근거는?"),
    ("진단 기준", "보강 필요는 어떤 뜻이야?"),
    ("시나리오", "보유 판정 기준값을 낮추면?"),
]


def stream_text(text: str):
    for index in range(0, len(text), 3):
        yield text[index : index + 3]
        time.sleep(0.008)


def queue_prompt(question: str) -> None:
    st.session_state.agent_pending = question


def ask_agent(question: str, data: dict[str, object], default_city: str, from_suggestion: bool = False) -> None:
    if "agent_context" not in st.session_state:
        st.session_state.agent_context = {}
    if from_suggestion:
        # 왼쪽 추천 질문은 사이드바 지방정부 기준으로 답한다
        st.session_state.agent_context["city"] = None
    engine = AgentEngine(data, st.session_state.agent_context, default_city)
    answer = engine.answer(question)
    st.session_state.agent_history.append((question, answer))
    st.session_state.agent_stream_pending = True


def render_agent_answer_chart(chart: pd.DataFrame, height: int) -> None:
    if {"지수", "점수"}.issubset(chart.columns):
        st.altair_chart(horizontal_score_chart(chart).properties(height=max(110, 34 * len(chart))))
    else:
        value_column = [column for column in chart.columns if column != "구분"][0]
        st.altair_chart(
            simple_bar(chart, "구분", value_column, color=CHART_ORANGE, sort=chart["구분"].tolist(), height=min(height, max(90, 30 * len(chart))), fmt=",.2f" if chart[value_column].max() <= 1 else ",.1f")
        )


def render_conversation(conversation, history_limit: int, avatar: str, followup_prefix: str) -> None:
    with conversation:
        if not st.session_state.agent_history:
            with st.chat_message("assistant", avatar=avatar):
                st.markdown(
                    "지속가능발전 데이터 분류·진단 POC 결과가 연결되었습니다. "
                    "왼쪽의 추천 질문을 선택하거나 아래 입력창에 자유롭게 질문해 보세요."
                )
                st.caption("조회 가능 범위 · 확보 우선순위 · 확보 검토·보강 필요 카테고리 · 개별 카테고리 · 데이터 분류 근거 · 4개 시 비교·공통 공백 · 부서·목표·이슈별 현황 · 부서 간 중복")
        shown = st.session_state.agent_history[-history_limit:]
        for index, (question, answer) in enumerate(shown):
            is_last = index == len(shown) - 1
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(question)
            with st.chat_message("assistant", avatar=avatar):
                if is_last and st.session_state.get("agent_stream_pending"):
                    with st.spinner("분석 결과를 조회하고 답변을 작성하는 중입니다…"):
                        time.sleep(0.45)
                    st.write_stream(stream_text(answer.text))
                    st.session_state.agent_stream_pending = False
                else:
                    st.markdown(answer.text)
                if answer.image is not None and answer.table is not None:
                    image_col, table_col = st.columns([0.9, 1.35], gap="medium")
                    with image_col:
                        st.image(answer.image, caption="카테고리 상태 지도", width="stretch")
                    with table_col:
                        st.dataframe(
                            answer.table,
                            hide_index=True,
                            height=min(250, 38 * (len(answer.table) + 1)),
                        )
                elif answer.table is not None:
                    st.dataframe(
                        answer.table,
                        hide_index=True,
                        height=min(280, 38 * (len(answer.table) + 1)),
                    )
                if answer.chart is not None:
                    render_agent_answer_chart(answer.chart, 240)
                st.caption(f"근거 · {answer.source} · 2026-11-28 실제 개방 메타정보 시험 분류")
                if is_last and answer.followups:
                    with st.container(horizontal=True):
                        for j, followup in enumerate(answer.followups):
                            st.button(
                                followup,
                                key=f"{followup_prefix}_{len(st.session_state.agent_history)}_{j}",
                                icon=":material/subdirectory_arrow_right:",
                                on_click=queue_prompt,
                                args=(followup,),
                            )


def render_agent_page(data: dict[str, object], default_city: str) -> None:
    st.subheader("분석 에이전트")
    st.caption("데이터 관리 목록과 분류·진단 결과를 조회하는 규칙 기반 POC입니다. 외부 LLM이나 API 키 없이 동작합니다.")
    if "agent_history" not in st.session_state:
        st.session_state.agent_history = []

    suggestions = [question for _, question in AGENT_SUGGESTIONS]
    left, main = st.columns([0.7, 2.5])
    selected_prompt = None
    with left:
        with st.container(border=True):
            st.markdown("**추천 질문**")
            for idx, item in enumerate(suggestions):
                if st.button(item, key=f"suggest_{idx}", width="stretch"):
                    selected_prompt = item
            st.divider()
            st.badge("CSV 산출물 9종", color="blue")
            st.badge("규칙 기반 응답", color="gray")
    with main:
        conversation = st.container(height=560, border=True)
        prompt = st.chat_input("분석 결과에 대해 질문하세요. 예: B시 확보 우선순위는?", key="agent_input")
        final_prompt = selected_prompt or prompt or st.session_state.pop("agent_pending", None)
        if final_prompt:
            ask_agent(str(final_prompt), data, default_city, from_suggestion=bool(selected_prompt))
        render_conversation(conversation, 5, ":material/analytics:", "page_followup")


@st.dialog(
    "지속가능발전 데이터 분류·진단 에이전트",
    width="large",
    icon=":material/smart_toy:",
    on_dismiss="ignore",
)
def render_agent_dialog(data: dict[str, object], default_city: str) -> None:
    if "agent_history" not in st.session_state:
        st.session_state.agent_history = []

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.caption(f"데이터 관리 목록과 분류·진단 결과를 조회하는 규칙 기반 POC 데모 · 기준 지방정부 {default_city}(질문에 B시처럼 넣으면 변경)")
        st.badge("외부 LLM 미연결", icon=":material/info:", color="gray")

    question_col, answer_col = st.columns([0.78, 2.4], gap="large")
    selected_prompt = None
    with question_col:
        with st.container(border=True, height=615):
            st.markdown("#### 추천 질문")
            current_group = None
            for index, (group, question) in enumerate(AGENT_SUGGESTIONS):
                if group != current_group:
                    st.caption(group)
                    current_group = group
                if st.button(question, key=f"dialog_suggest_{index}", width="stretch"):
                    selected_prompt = question
            st.space("small")
            if st.button(
                "대화 내용 지우기",
                key="dialog_clear_history",
                icon=":material/delete_sweep:",
                type="tertiary",
                width="stretch",
            ):
                st.session_state.agent_history = []
                st.session_state.agent_context = {}
                st.session_state.agent_stream_pending = False

    with answer_col:
        conversation = st.container(height=530, border=True)
        prompt = st.chat_input(
            "추천 질문을 선택하거나 카테고리·데이터 이름을 포함해 자유롭게 질문하세요.",
            key="agent_dialog_input",
            submit_mode="disable",
        )
        final_prompt = selected_prompt or prompt or st.session_state.pop("agent_pending", None)
        if final_prompt:
            ask_agent(str(final_prompt), data, default_city, from_suggestion=bool(selected_prompt))
        render_conversation(conversation, 6, ":material/smart_toy:", "dialog_followup")


def render_agent_launcher(data: dict[str, object], default_city: str) -> None:
    st.html(
        """
        <style>
        .st-key-agent_launcher {
            position: fixed;
            right: 1.7rem;
            bottom: 1.5rem;
            z-index: 999999;
            width: 4.3rem !important;
        }
        .st-key-agent_launcher [data-testid="stButton"] {
            width: 4.3rem !important;
        }
        .st-key-agent_launcher button {
            width: 4.3rem !important;
            height: 4.3rem !important;
            min-height: 4.3rem !important;
            border-radius: 999px !important;
            border: 2px solid #ffffff !important;
            background: #1c589c !important;
            color: #ffffff !important;
            box-shadow: 0 8px 24px rgba(23, 63, 115, 0.32) !important;
        }
        .st-key-agent_launcher button:hover {
            background: #063a74 !important;
            transform: translateY(-2px);
            box-shadow: 0 10px 28px rgba(23, 63, 115, 0.42) !important;
        }
        .st-key-agent_launcher button p {
            font-size: 0 !important;
        }
        .st-key-agent_launcher button p span {
            font-size: 1.9rem !important;
        }
        @media (max-width: 700px) {
            .st-key-agent_launcher {
                right: 1rem;
                bottom: 1rem;
            }
        }
        </style>
        """
    )
    with st.container(key="agent_launcher"):
        if st.button(
            "AI 분석 에이전트",
            key="agent_launcher_button",
            type="primary",
            icon=":material/smart_toy:",
            help="데이터 분류·진단 에이전트 열기",
            width="content",
        ):
            render_agent_dialog(data, default_city)


# ---------------------------------------------------------------------------- 산출물 점검
def render_check_page(data: dict[str, object], summary: dict) -> None:
    inventory: pd.DataFrame = data["inventory"]  # type: ignore[assignment]
    pairs: pd.DataFrame = data["pairs"]  # type: ignore[assignment]
    needs: pd.DataFrame = data["needs"]  # type: ignore[assignment]
    diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
    categories: pd.DataFrame = data["categories"]  # type: ignore[assignment]
    st.subheader("산출물 점검과 POC 해석 범위")
    st.caption("화면에 연결된 산출물의 존재 여부, 검증 결과, 가정 데이터를 한 곳에서 확인합니다.")
    with st.container(horizontal=True):
        st.metric("산출 CSV", "9종", border=True)
        st.metric("수집 데이터", f"{len(inventory):,}건", border=True)
        st.metric("카테고리", f"{len(categories):,}개", border=True)
        st.metric("72칸 연결", f"{int(pairs['linked'].sum()):,}건", border=True)
    files = pd.DataFrame(validate_sources(), columns=["산출물", "상태", "내용"])
    st.dataframe(
        files,
        hide_index=True,
        column_config={
            "상태": st.column_config.TextColumn(width="small"),
            "산출물": st.column_config.TextColumn(pinned=True),
        },
    )
    missing_statement = int(categories["statement"].eq("").sum())
    orphan_pairs = int((~pairs["data_id"].isin(inventory["data_id"])).sum())
    gap_error = float((diagnosis["gap_index"] - (1 - diagnosis["held_count"] / diagnosis["need_count"])).abs().max())
    expected_status = np.where(
        diagnosis["held_count"].eq(0),
        "확보 검토",
        np.where(diagnosis["held_count"] / diagnosis["need_count"] + 1e-9 >= 2 / 3, "충족", "보강 필요"),
    )
    status_violation = int((diagnosis["status"] != expected_status).sum())
    held_check = needs.groupby(["city", "category"])["held"].sum()
    held_match = held_check.reindex(pd.MultiIndex.from_frame(diagnosis[["city", "category"]])).to_numpy()
    held_ok = bool(np.array_equal(held_match, diagnosis["held_count"].to_numpy()))
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**확인된 검증 결과**")
            st.markdown(
                f"- 판정문이 없는 카테고리: **{missing_statement}개**\n"
                f"- 관리 목록에 없는 데이터의 판정 결과: **{orphan_pairs}건**\n"
                f"- 공백지수 산식(1 − 보유 비율) 오차: **{gap_error:.0f}**\n"
                f"- 충족·보강 필요·확보 검토 판정 규칙 위반: **{status_violation}개**\n"
                f"- 필요 데이터 대조와 보유 종 수: **{'일치' if held_ok else '불일치'}**"
            )
    with c2:
        with st.container(border=True):
            st.markdown("**POC에서 가정한 항목**")
            st.markdown(
                "- 4개 시 목록은 실제 개방 메타정보(공공데이터포털 시 명의·KOSIS 기본통계·경기데이터드림), 내부 목록 미포함\n"
                "- 분류는 SBERT 다국어 + 용어 사전, 정답셋 v0.1(판정자 1인) 보정 매개변수 — 정답 표본 확정 전 시험 결과\n"
                "- 필요 데이터는 KSA 지표(지표 없는 17개 칸은 연결 데이터 1종), 정책 중요도는 KSA 핵심 지표 유무로 정한 가정값\n"
                "- 확보 가능성은 시 75곳 보유 비율 50% 기준 가정값, 보유 판정 기준값 0.60·충족 인정 비율 2/3 가정\n"
                "- 모델 검증·현업 확인·업무 소요시간은 정답 표본·현업 확인 전이라 미제공"
            )
    with st.expander("분석 요약 원문 보기"):
        st.json(summary)
    st.caption(f"데이터 경로: {DATA_DIR}")



# ============================================================================ 대화형 분석 도우미판 화면 구성
from assistant import Assistant, load_cities75, polish, TOOLS, ASK_OTHER, LLM_MODEL, LLM_LABEL, OUTSIDE, outside_text  # noqa: E402
import pipeline as pl  # noqa: E402

USER_VIEWS = ["우리 시 진단", "비교·발굴", "관리자"]
ASST_MODES = ["대화", "데이터 업로드"]
ASST_MODE_ICONS = {"대화": ":material/chat: 대화", "데이터 업로드": ":material/upload_file: 데이터 업로드"}
USER_ICONS = {"우리 시 진단": ":material/dashboard: 우리 시 진단", "비교·발굴": ":material/compare_arrows: 비교·발굴", "데이터 관리": ":material/upload_file: 데이터 관리", "관리자": ":material/admin_panel_settings: 관리자"}
DIAG_SUBS = ["현황", "칸·데이터 근거", "확보 우선순위"]
ADMIN_SUBS = ["분류 근거 검수", "모델 검증", "진단 기준 시나리오", "산출물 점검"]
PAGES = ["분류 현황", "공백 진단", "기관 비교"]
PAGE_LABEL = {"분류 현황": ":material/grid_on: ③ 분류 현황", "공백 진단": ":material/troubleshoot: ④ 공백 진단·확보 우선순위", "기관 비교": ":material/compare_arrows: ⑤ 기관 비교"}
SUGGEST = ["우리 시 현황 요약해줘", "확보 우선순위 높은 카테고리는?", "회복력 × 안전·보안 왜 이 상태야?", "다른 시랑 비교", "다른 시보다 부족한 분야 발굴", "진단 보고서 만들어줘"]
ASK_CITY_CHIPS = {"다른 시랑 비교": "compare", "다른 시보다 부족한 분야 발굴": "discover"}  # 누르면 비교 대상 기관부터 물음


def cmp_guide(my: str, other: str) -> str:
    return (f"대시보드 「⑤ 기관 비교」 화면에 {my}·{other} 비교를 열어 두었습니다. 이 창을 닫으면 {other}에는 있고 {my}에는 없는 데이터명과 "
            "두 기관의 72개 카테고리 분류 지도를 나란히 볼 수 있습니다.")


def pair_reply(asst: Assistant, kind: str, my: str, other: str, polish_on: bool) -> dict:
    """비교 대상 기관을 받은 뒤 비교(또는 발굴)를 실행하고, 맨 아래에 비교 탭 안내를 붙인다."""
    t0 = time.time()
    res = asst.compare(my, other) if kind == "compare" else asst.discover(my, other)
    text = res["text"]
    msg: dict = {"role": "assistant", "route": {"tool": kind, "via": "rule", "my": my, "other": other}, "polish": None}
    msg.update({"text": text, "table": res.get("table"), "followups": res.get("followups", []), "sec": round(time.time() - t0, 1),
                "guide": cmp_guide(my, other) if res.get("nav") else None})
    if res.get("nav"):
        st.session_state["pending_nav"] = res["nav"]; msg["nav"] = res["nav"]
    return msg


def awaited_reply(asst: Assistant, data: dict, kind: str, q: str, org: str, polish_on: bool) -> dict:
    """「비교대상 기관을 입력해주세요」 다음 입력 처리."""
    city = asst.resolve_city(q)
    if city and city == org:
        st.session_state["asst_await"] = kind
        return {"role": "assistant", "text": f"{org}는 지금 선택한 기관입니다. 다른 기관을 입력해주세요. 예시 : OO시", "route": {"tool": kind}}
    if city and city not in (allowed := asst.allowed_cities()):
        st.session_state["asst_await"] = kind
        return {"role": "assistant", "text": outside_text(city, allowed) + " 지금 비교할 기관이 있으면 " + ASK_OTHER,
                "route": {"tool": "none", "reason": f"{OUTSIDE}({city})"}}
    if city:
        st.session_state.pop("asst_await", None)
        return pair_reply(asst, kind, org, city, polish_on)
    r = asst.route(q, org, use_llm=False)
    if r.reason.startswith(OUTSIDE):
        st.session_state["asst_await"] = kind
        return {"role": "assistant", "text": outside_text(r.reason[len(OUTSIDE) + 1:-1], asst.allowed_cities()) + " 지금 비교할 기관이 있으면 " + ASK_OTHER,
                "route": {"tool": "none", "reason": r.reason}}
    if r.tool in ("none", "compare", "discover") and not r.other_city:
        st.session_state["asst_await"] = kind
        return {"role": "assistant", "text": "비교할 수 있는 기관(주관기관 4개 시·데이터목록을 올린 기관)에서 그 기관을 찾지 못했습니다. " + ASK_OTHER, "route": {"tool": kind}}
    st.session_state.pop("asst_await", None)  # 다른 질문을 하면 기관 입력 대기는 끝냄
    return assistant_reply(asst, data, q, None, org, polish_on)


# ============================================================================ v3 화면: 같은 뼈대 위에서 ③ ④ ⑤가 관점만 바뀐다
# 뼈대(모든 결과 화면 공통): 머리(질문) → 요약 띠 → [왼쪽 72개 카테고리 지도 | 오른쪽 선택 카테고리] → 보조 자료 → 이전·다음
import category_map as _cm
from city_compare import cell_matrix as cc_matrix, load as cc_load, long_links as cc_links

PAGES = ["입력", "분류 현황", "공백 진단", "기관 비교"]
VIEW_PAGES = PAGES[1:]
PAGE_PLAIN = {"입력": "①② 기관명 · 데이터목록", "분류 현황": "③ 분류 현황", "공백 진단": "④ 공백 진단·확보 우선순위", "기관 비교": "⑤ 기관 비교"}
PAGE_LABEL = {"입력": ":material/edit_note: ①② 기관명 · 데이터목록", "분류 현황": ":material/grid_on: ③ 분류 현황",
              "공백 진단": ":material/troubleshoot: ④ 공백 진단·확보 우선순위", "기관 비교": ":material/compare_arrows: ⑤ 기관 비교"}
NEXT_HINT = {"분류 현황": "다음 화면에서는 카테고리마다 필요한 데이터를 갖고 있는지 진단하고 확보 순서를 봅니다.",
             "공백 진단": "다음 화면에서는 다른 기관에는 있고 우리 기관에는 없는 데이터를 찾습니다.",
             "기관 비교": "데이터목록을 추가·수정하면 ③ ④ ⑤ 결과가 다시 계산됩니다."}
V3_COLS = [1.42, 1]
V3_HEAD_ON = "#052b57"
V3_INK = "#131416"  # 선택·확보 우선 테두리(무채색)
CMP_ONLY, CMP_MORE, CMP_SAME, CMP_NONE = "#8a5c00", "#f3d9a4", "#bacbde", "#e6e8ea"

st.html("""<style>
/* 화면 폭 전체를 쓴다(12-03 사용자 지시 「양옆 여백이 많다」): 최대 폭 제한 없이 좌우 여백만 둔다 */
.stMainBlockContainer {padding-top: 1rem; padding-left: 2rem; padding-right: 2rem; max-width: 100%;}
/* 지도·설명란 켜기/끄기 줄 */
.st-key-v3_viewbar {margin: 2px 0 -4px;}
.st-key-v3_viewbar [data-testid="stCaptionContainer"] p {margin: 0;}
[data-testid="stHeader"] {background: transparent;}
/* 화면 전환 중 이전 내용이 흐려지지 않게 한다 */
[data-stale="true"] {opacity: 1 !important; transition: none !important;}
.v3-mast {display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; padding:12px 20px; background:#052b57; border-radius:6px;}
.v3-mast .t {margin:0; font-size:19px; line-height:1.35; font-weight:700; letter-spacing:-0.2px; color:#ffffff;}
.v3-mast .s {margin:1px 0 0; font-size:13px; line-height:1.5; color:#bacbde;}
.v3-mast .r {display:flex; gap:6px; flex-wrap:wrap; align-items:center;}
.v3-mast .b {padding:3px 10px; border-radius:4px; font-size:12.5px; font-weight:600; line-height:1.5; color:#d6e0eb; border:1px solid #346fb2;}
.v3-mast .o {padding:4px 14px; border-radius:999px; font-size:14px; font-weight:700; line-height:1.5; color:#052b57; background:#ffffff; margin-right:6px;}
.v3-mast .o.wait {color:#d6e0eb; background:transparent; border:1px dashed #6b96c7; font-weight:500;}
.v3-head {margin:6px 0 0; min-height:100px;}
.v3-head .e {display:block; font-size:13.5px; font-weight:700; color:#1c589c;}
.v3-head h2 {margin:2px 0 4px; padding:0; font-size:23px; line-height:1.35; font-weight:700; letter-spacing:-0.4px; color:#131416;}
.v3-head p {margin:0; font-size:13.5px; line-height:1.55; color:#58616a;}
.v3-kpi {display:grid; border:1px solid #d6e0eb; border-radius:6px; background:#ffffff;}
.v3-kpi > div {padding:12px 20px 13px; border-left:1px solid #e6e8ea; min-width:0;}
.v3-kpi > div:first-child {border-left:0;}
.v3-kpi .l {display:block; font-size:13px; color:#58616a;}
.v3-kpi .v {display:block; font-size:25px; line-height:1.3; font-weight:700; letter-spacing:-0.4px; color:#131416;}
.v3-kpi .s {display:block; font-size:12.5px; color:#58616a; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.v3-legend {display:flex; flex-wrap:wrap; gap:5px 16px; padding:2px 2px 0; font-size:12.5px; color:#131416;}
.v3-legend-t {font-weight:700; color:#33363d; margin-right:2px;}
.st-key-v3_invtabs [role="tabpanel"] {min-height:340px;}
.v3-legend span {display:inline-flex; align-items:center; gap:5px; white-space:nowrap;}
.v3-legend i {display:inline-block; width:13px; height:13px; border:1px solid rgba(31,41,51,.24); border-radius:3px;}
.v3-chips {display:flex; flex-wrap:wrap; gap:6px;}
.v3-chips span {display:inline-flex; align-items:baseline; gap:5px; padding:3px 10px; border:1px solid #d6e0eb; border-radius:999px; background:#f4f5f6; font-size:12.5px; cursor:default; white-space:nowrap;}
.v3-chips i {font-style:normal; color:#58616a;}
.v3-chips b {color:#131416; font-weight:700;}
.v3-next {margin:0; text-align:center; font-size:13.5px; color:#58616a;}
.v3-flow {display:flex; align-items:stretch; gap:8px; padding:14px 18px; background:#f4f5f6; border-radius:6px;}
.v3-flow > div {flex:1 1 0; min-width:0;}
.v3-flow > i {align-self:center; color:#8a949e; font-style:normal; font-size:18px;}
.v3-flow b {display:block; font-size:14.5px; color:#052b57; margin-bottom:2px;}
.v3-flow span {font-size:12.5px; line-height:1.45; color:#58616a;}
@media (max-width:1000px) {.v3-flow {flex-direction:column;} .v3-flow > i {display:none;} .v3-kpi {grid-template-columns:1fr 1fr !important;}}
/* 단계 표시 줄 */
.st-key-page [data-testid="stButtonGroup"] button {min-height:42px; font-size:15px;}
[data-testid="stButtonGroup"] button {border-radius:4px !important; font-weight:500;}
[data-testid="stButtonGroup"] button[aria-checked="true"] {background:#1c589c !important; color:#ffffff !important; border-color:#1c589c !important; font-weight:700;}
[data-testid="stButtonGroup"] button[aria-checked="true"] * {color:#ffffff !important;}
.stButton button[kind="primary"] {background:#1c589c; border-color:#1c589c;}
.stButton button[kind="primary"]:hover {background:#063a74; border-color:#063a74;}
/* 모델 검수 화면의 지표 카드 */
[data-testid="stMetric"] {background:#fff; border-radius:4px; border-top:4px solid #1c589c !important;}
[data-testid="stMetricValue"] {font-weight:700; letter-spacing:-0.3px;}
[data-testid="stMetricLabel"] p {font-size:14px; color:#58616a;}
[data-testid="stCaptionContainer"] {color:#58616a;}
h1, h2, h3 {letter-spacing:-0.3px;}
[data-testid="stChatMessage"] {border-radius:4px;}
/* 올리기 칸 한글 문구 */
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {font-size:0;}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {content:"파일 선택"; font-size:14px;}
[data-testid="stFileUploaderDropzoneInstructions"] span {font-size:0;}
[data-testid="stFileUploaderDropzoneInstructions"] span::after {content:"엑셀(.xlsx) 또는 CSV · 여기에 끌어다 놓아도 됩니다"; font-size:14px;}
</style>""")

# 화면(단계)이 바뀌면 맨 위로 부드럽게 올린다
SCROLL_TOP = st.components.v2.component("klid_scroll_top", js="""
export default function(component) {
  const { data } = component;
  if (window.__klidPage !== undefined && window.__klidPage !== data.page) {
    const main = document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
    if (main && main.scrollTo) main.scrollTo({ top: 0, behavior: 'smooth' });
  }
  window.__klidPage = data.page;
}
""")

GUIDE_HTML = """
<div class="v3-flow">
  <div><b>① 기관명 입력</b><span>입력한 이름 그대로 표시</span></div><i>→</i>
  <div><b>② 데이터목록 올리기</b><span>표준서식에 데이터명·설명·항목명·키워드 작성(데이터 값은 올리지 않음)</span></div><i>→</i>
  <div><b>③ 분류 현황</b><span>6대 목표 × 12대 이슈 72개 카테고리 분류 결과</span></div><i>→</i>
  <div><b>④ 공백 진단</b><span>충족 · 보강 필요 · 확보 검토와 확보 우선순위</span></div><i>→</i>
  <div><b>⑤ 기관 비교</b><span>다른 기관에는 있고 우리 기관에는 없는 데이터</span></div>
</div>"""


def _legacy_nav(nav: dict) -> dict:
    """도우미 등 예전 화면 이름으로 온 이동 요청을 새 화면(분류 현황·공백 진단·기관 비교)으로 바꾼다."""
    out = dict(nav)
    view, sub = out.pop("view2", None), out.pop("diag_sub", None)
    out.pop("diag_issue", None); out.pop("cc_view", None)
    if view == "비교·발굴":
        out["page"] = "기관 비교"
    elif view == "관리자":
        out["admin_on"] = True
    elif view == "우리 시 진단" or sub:
        out["page"] = "공백 진단" if sub == "확보 우선순위" else "분류 현황"
    my = out.pop("my_city", None)
    if my and "org" not in out:
        out["org"] = my
    if "org" in out:
        out["org_input"] = out["org"] or ""
    if out.get("page"):
        out["admin_on"] = False
    return out


def init_state() -> None:
    q = st.query_params
    # 처음에는 기관명 입력 화면에서 시작. 주소에 ?org= 이 있으면 그 기관으로 바로 연다(시연·캡처용).
    legacy = _legacy_nav({"view2": q.get("view"), "diag_sub": q.get("sub")})
    defaults = {"org": (q.get("org") or "").strip() or None,
                "page": q.get("page") if q.get("page") in PAGES else legacy.get("page", "분류 현황"),
                "admin_on": bool(legacy.get("admin_on")), "admin_sub": ADMIN_SUBS[0]}
    defaults["asst_mode"] = "데이터 업로드" if q.get("asst") == "upload" else ASST_MODES[0]
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    if "asst_open" not in st.session_state:
        st.session_state["asst_open"] = q.get("asst") in ("1", "upload") or bool(q.get("ask"))
    nav = st.session_state.pop("pending_nav", None)
    if nav:
        for k, v in _legacy_nav(nav).items():
            st.session_state[k] = v
    st.session_state.setdefault("org_input", st.session_state.get("org") or "")


def _set_org() -> None:
    """입력한 기관명을 그대로 진단 기관으로 쓴다(검사·보정하지 않음 — 틀리면 사용자가 다시 입력)."""
    st.session_state["org"] = (st.session_state.get("org_input") or "").strip() or None
    st.session_state["_org_just_set"] = True


def _go(page: str) -> None:
    st.session_state["page"] = page


def known_orgs(data: dict) -> list[str]:
    """진단 결과가 있는 기관: 주관기관 4개 시(수행사 기본 제공) + 데이터목록을 올려 반영한 기관."""
    seen = set(data["diagnosis"]["city"].dropna())  # type: ignore[index]
    return [c for c in CITIES if c in seen] + sorted(seen - set(CITIES))


def _org_form() -> None:
    with st.form("org_form", border=False, enter_to_submit=True):
        f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
        f1.text_input("기관명", key="org_input", placeholder="예: OO시", max_chars=40, label_visibility="collapsed")
        f2.form_submit_button("확인", type="primary", on_click=_set_org, width="stretch")


# ---------------------------------------------------------------------------- 공통 뼈대
def v3_masthead(org: str | None, n: int) -> None:
    if org and n:
        chip = f'<span class="o">{html.escape(org)} · 데이터목록 {n:,}건</span>'
    elif org:
        chip = f'<span class="o wait">{html.escape(org)} · 데이터목록 없음</span>'
    else:
        chip = '<span class="o wait">기관명 미입력</span>'
    st.html('<div class="v3-mast"><div><p class="t">지속가능발전 데이터 분류·진단</p>'
            '<p class="s">지방정부 데이터목록(메타정보) → ISO 37101 6대 목표 × 12대 이슈 72개 카테고리 분류 · 보유 상태 진단</p></div>'
            f'<div class="r">{chip}<span class="b">시험 결과(검수 전)</span><span class="b">데이터 값은 사용하지 않음</span></div></div>')


def v3_nav(has: bool) -> tuple[str, bool]:
    """단계 줄: ①② 입력 → ③ → ④ → ⑤. 데이터목록이 없으면 입력 단계에 머문다."""
    if not has:
        st.session_state["page"] = "입력"
        st.session_state["admin_on"] = False
    page = st.segmented_control("화면", PAGES, key="page", required=True, width="stretch", label_visibility="collapsed", format_func=lambda v: PAGE_LABEL[v])
    return str(page or "입력"), False


# 사용자용·관리자용은 서로 다른 주소(포트)로 띄운다(12-02 사용자 지시).
# 관리자용 실행 파일만 KLID_APP_MODE=admin 을 주므로, 사용자용 주소에서는 주소를 바꿔도 관리자 화면이 열리지 않는다.
ADMIN_MODE = __import__("os").environ.get("KLID_APP_MODE", "user") == "admin"
USER_URL = __import__("os").environ.get("KLID_USER_URL", "")


def admin_masthead(data: dict) -> str | None:
    """관리자(모델 검수) 전용 머리: 결과 화면과 다른 색 띠 + 기관 선택. 고른 기관을 돌려준다."""
    orgs = known_orgs(data)
    link = f'<a class="b" href="{html.escape(USER_URL)}" target="_blank" style="color:#fff;text-decoration:underline">사용자 화면 열기</a>' if USER_URL else ""
    st.html('<div class="v3-mast" style="background:#33363d"><div><p class="t">모델 검수 · 관리자 화면(수행사용)</p>'
            '<p class="s">분류 근거 검수 · 모델 검증 · 진단 기준 시나리오 · 산출물 점검 — 사용자 화면과 다른 주소로만 열립니다</p></div>'
            f'<div class="r"><span class="b">관리자 전용</span>{link}</div></div>')
    if not orgs:
        st.info("진단 결과가 있는 기관이 없습니다. 사용자 화면에서 데이터목록을 먼저 올리세요.")
        return None
    q = (st.query_params.get("org") or "").strip()
    st.session_state.setdefault("admin_org", q if q in orgs else orgs[0])
    c1, c2 = st.columns([1.4, 5], vertical_alignment="center")
    org = c1.selectbox("검수 기관", orgs, key="admin_org")
    with c2:
        sub = st.segmented_control("관리자 화면", ADMIN_SUBS, key="admin_sub", required=True)
    st.session_state["_admin_sub_now"] = sub
    return org


def v3_head(eyebrow: str, question: str, caption: str):
    """머리: 이 화면이 답하는 질문. 오른쪽 칸(내려받기·비교 대상 선택 자리)을 돌려준다."""
    c1, c2 = st.columns([4.4, 1.3], vertical_alignment="bottom")
    c1.html(f'<div class="v3-head"><span class="e">{html.escape(eyebrow)}</span><h2>{html.escape(question)}</h2><p>{html.escape(caption)}</p></div>')
    return c2


def v3_kpis(items: list[tuple[str, str, str, str]]) -> None:
    """요약 띠: (이름, 값, 보조 설명, 도움말)."""
    cells = "".join(
        f'<div title="{html.escape(tip)}"><span class="l">{html.escape(label)}</span><span class="v">{html.escape(value)}</span><span class="s">{html.escape(sub)}</span></div>'
        for label, value, sub, tip in items)
    st.html(f'<div class="v3-kpi" style="grid-template-columns:repeat({len(items)},1fr);">{cells}</div>')


def v3_chips(items: list[tuple[str, str, str]]) -> None:
    st.html('<div class="v3-chips">' + "".join(f'<span title="{html.escape(tip)}"><i>{html.escape(k)}</i><b>{html.escape(v)}</b></span>' for k, v, tip in items) + "</div>")


MAP_W, MAP_W_WIDE = 960, 1560  # 지도 그림 폭: 설명란과 나란히 / 지도만 켰을 때(칸을 옆으로 넓혀 높이는 그대로)


def v3_grid_svg(cells: dict, outlines: dict | None, sel: tuple[str, str] | None,
                goal_notes: dict | None = None, issue_notes: dict | None = None, width: int = MAP_W) -> str:
    """6대 목표(위 가로) × 12대 이슈(왼쪽 세로) 지도. ③ ④ ⑤가 같은 크기·같은 자리로 쓴다.
    width를 키우면 칸만 옆으로 넓어지고 높이·글자 크기는 그대로다(지도만 켰을 때 화면 높이를 넘지 않게)."""
    outlines, goal_notes, issue_notes = outlines or {}, goal_notes or {}, issue_notes or {}
    left, top, right = 224, 74, 4
    cw, ch = (width - left - right) / len(GOALS), 46
    height = int(top + ch * len(ISSUES) + 4)
    hx, hw = 4, left - 10
    body = [_cm._text(hx + hw / 2, top / 2 - 9, "6대 목표 →", 13, _cm.CORNER_TEXT, weight=700),
            _cm._text(hx + hw / 2, top / 2 + 9, "12대 이슈 ↓", 13, _cm.CORNER_TEXT, weight=700)]
    for j, goal in enumerate(GOALS):
        x = left + j * cw
        fill = V3_HEAD_ON if sel and goal == sel[0] else _cm.HEADER_FILL
        body.append(f'<rect x="{x + 2:.1f}" y="4" width="{cw - 4:.1f}" height="{top - 10}" rx="6" fill="{fill}"/>')
        lines, note = _cm.GOAL_LINES[goal], goal_notes.get(goal)
        n = len(lines) + (1 if note else 0)
        cy = 4 + (top - 10) / 2
        for k, line in enumerate(lines):
            body.append(_cm._text(x + cw / 2, cy + (k - (n - 1) / 2) * 17, line, 14.5, _cm.HEADER_TEXT, weight=700))
        if note:
            body.append(_cm._text(x + cw / 2, cy + (n - 1 - (n - 1) / 2) * 17 + 1, note, 12.5, "#eaf6fd", weight=500))
    for i, issue in enumerate(ISSUES):
        y = top + i * ch
        fill = V3_HEAD_ON if sel and issue == sel[1] else _cm.HEADER_FILL
        body.append(f'<rect x="{hx:.1f}" y="{y + 2:.1f}" width="{hw:.1f}" height="{ch - 4}" rx="6" fill="{fill}"/>')
        body.append(_cm._text(hx + 11, y + ch / 2, issue, 13.5, _cm.HEADER_TEXT, anchor="start", weight=700))
        if issue_notes.get(issue):
            body.append(_cm._text(hx + hw - 9, y + ch / 2, issue_notes[issue], 12.5, "#eaf6fd", anchor="end", weight=500))
        for j, goal in enumerate(GOALS):
            x = left + j * cw
            cell = cells.get((goal, issue), Cell("#FFFFFF"))
            body.append(f'<g class="cm-cell" data-cell="{_cm._esc(goal)}|{_cm._esc(issue)}">')
            body.append(f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{cw - 4:.1f}" height="{ch - 4}" rx="6" fill="{cell.fill}"/>')
            if cell.text and cell.lines:  # 두 줄: 주 값 + 보조 값(예: ④ 진단 상태 아래 ③ 분류 건수)
                body.append(_cm._text(x + cw / 2, y + ch / 2 - 7, cell.text, 14, cell.text_color, weight=700))
                body.append(_cm._text(x + cw / 2, y + ch / 2 + 11, cell.lines[0], 11.5, cell.text_color, weight=500))
            elif cell.text:
                body.append(_cm._text(x + cw / 2, y + ch / 2, cell.text, 15, cell.text_color, weight=700))
            body.append("</g>")
    # 테두리 표시는 칸 색(파랑 건수·녹황주황 상태)과 겹치지 않게 무채색으로: 확보 우선 = 점선, 선택 = 흰 테+검은 테
    for (goal, issue), mark in outlines.items():
        if goal in GOALS and issue in ISSUES and (goal, issue) != sel:
            color, stroke, *dash = mark
            x, y = left + GOALS.index(goal) * cw, top + ISSUES.index(issue) * ch
            da = f' stroke-dasharray="{dash[0]}"' if dash else ""
            body.append(f'<rect x="{x + 4:.1f}" y="{y + 4:.1f}" width="{cw - 8:.1f}" height="{ch - 8}" rx="5" fill="none" stroke="{color}" stroke-width="{stroke}"{da} pointer-events="none"/>')
    if sel and sel[0] in GOALS and sel[1] in ISSUES:
        x, y = left + GOALS.index(sel[0]) * cw, top + ISSUES.index(sel[1]) * ch
        for color, stroke in (("#FFFFFF", 7), (V3_INK, 3.5)):
            body.append(f'<rect x="{x + 4.5:.1f}" y="{y + 4.5:.1f}" width="{cw - 9:.1f}" height="{ch - 9}" rx="5" fill="none" stroke="{color}" stroke-width="{stroke}" pointer-events="none"/>')
    return _cm._svg(width, height, body)


def v3_map(svg: str, legend_items: list[tuple[str, str]], title: str = "") -> tuple[str, str] | None:
    """누를 수 있는 지도 + 한 줄 범례. 세 화면이 같은 자리(같은 키)를 쓰므로 화면이 바뀌어도 지도는 제자리에서 내용만 바뀐다.
    범례 색 자리에 "sel"·"dash"를 주면 선택 테두리·확보 우선 점선 표시를 그린다. title은 범례 앞 「칸 색 = …」 설명."""
    result = CLICK_MAP(data={"svg": svg}, key="v3_map", on_clicked_change=lambda: None)
    def swatch(color: str) -> str:
        if color == "sel":
            return f'<i style="background:#fff;border:3px solid {V3_INK};box-shadow:0 0 0 1px #fff inset"></i>'
        if color == "dash":
            return f'<i style="background:#fff;border:2px dashed {V3_INK}"></i>'
        return f'<i style="background:{color}"></i>'
    head = f'<b class="v3-legend-t">{html.escape(title)}</b>' if title else ""
    st.html('<div class="v3-legend">' + head + "".join(f'<span>{swatch(color)}{html.escape(label)}</span>' for label, color in legend_items) + "</div>")
    clicked = str(getattr(result, "clicked", None) or "")
    if clicked.startswith("cell:"):
        parts = clicked[5:].split("|")
        if len(parts) >= 2:
            return parts[-2], parts[-1]
    return None


def v3_sel(org: str, default: tuple[str, str]) -> tuple[str, str]:
    """고른 카테고리는 ③ ④ ⑤가 함께 쓴다(화면을 옮겨도 같은 칸이 선택된 채로 이어진다)."""
    s = st.session_state.get("sel")
    if s and s.get("org") == org and s.get("goal") in GOALS and s.get("issue") in ISSUES:
        return s["goal"], s["issue"]
    return default


def _v3_keep_one(key: str, other: str) -> None:
    """둘 다 꺼지려 하면 방금 끈 쪽을 다시 켠다(스위치를 잠그면 흐려 보여서 12-03 사용자 지적으로 잠금 대신 되돌림)."""
    ss = st.session_state
    if not ss.get(key) and not ss.get(other):
        ss[key] = True
        st.toast("지도와 설명란 중 하나는 켜 둡니다.")


def v3_view_toggles(map_label: str) -> tuple[bool, bool]:
    """지도·설명란 켜기/끄기(③ ④ ⑤ 공통, 12-03 사용자 지시). 둘 다 끌 수는 없다: 남은 하나를 끄려 하면 다시 켠다.
    스위치는 잠그지 않는다(켜진 쪽은 파랑 그대로). 켠 상태는 화면을 옮겨도 이어진다(①② 화면을 다녀와 위젯 상태가
    지워져도 _v3_*_on에 보관한 값으로 되살림)."""
    ss = st.session_state
    for k in ("map", "panel"):
        if f"v3_tg_{k}" not in ss:
            ss[f"v3_tg_{k}"] = ss.get(f"_v3_{k}_on", True)
    if not ss["v3_tg_map"] and not ss["v3_tg_panel"]:
        ss["v3_tg_map"] = True
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", key="v3_viewbar", gap="medium"):
        st.caption("화면 보기 · 둘 중 하나는 켜 둡니다", width="content")
        m = st.toggle(map_label, key="v3_tg_map", on_change=_v3_keep_one, args=("v3_tg_map", "v3_tg_panel"),
                      help="끄면 설명란이 화면 폭 전체를 씁니다. 설명란이 꺼져 있을 때는 꺼지지 않습니다.")
        p = st.toggle("설명란", key="v3_tg_panel", on_change=_v3_keep_one, args=("v3_tg_panel", "v3_tg_map"),
                      help="끄면 지도가 화면 폭 전체를 씁니다. 지도가 꺼져 있을 때는 꺼지지 않습니다.")
    ss["_v3_map_on"], ss["_v3_panel_on"] = m, p
    return m, p


def v3_row(show_map: bool, show_panel: bool):
    """지도와 설명란을 한 줄에. 둘 다 켜면 [지도 | 설명란], 하나만 켜면 그 하나가 폭 전체를 쓴다."""
    if show_map and show_panel:
        return st.columns(V3_COLS)
    c = st.container()
    return c, c


def v3_pick_map(org: str, key: tuple[str, str]) -> None:
    st.session_state["sel"] = {"org": org, "goal": key[0], "issue": key[1]}
    st.session_state["_tbl_gen"] = int(st.session_state.get("_tbl_gen", 0)) + 1  # 표에 남은 행 선택 표시를 지운다
    st.rerun()


def v3_pick_row(event, frame: pd.DataFrame, org: str, key: str) -> None:
    rows = list(event.selection.rows) if event and event.selection else []
    cur = rows[0] if rows else None
    if cur is not None and cur != st.session_state.get("_last_" + key) and cur < len(frame):
        st.session_state["_last_" + key] = cur
        picked = frame.iloc[cur]
        st.session_state["sel"] = {"org": org, "goal": str(picked["goal"]), "issue": str(picked["issue"])}
        st.rerun()
    if cur is None:
        st.session_state["_last_" + key] = None


def v3_footer(page: str) -> None:
    i = PAGES.index(page)
    prev_p, next_p = PAGES[i - 1], (PAGES[i + 1] if i + 1 < len(PAGES) else None)
    c = st.columns([1.3, 3.4, 1.3], vertical_alignment="center")
    c[0].button(f"← {PAGE_PLAIN[prev_p]}", key="v3_prev", on_click=_go, args=(prev_p,), width="stretch")
    c[1].html(f'<p class="v3-next">{html.escape(NEXT_HINT[page])}</p>')
    if next_p:
        c[2].button(f"{PAGE_PLAIN[next_p]} →", key="v3_next", type="primary", on_click=_go, args=(next_p,), width="stretch")


# ---------------------------------------------------------------------------- ①② 기관명 · 데이터목록
def page_input(data: dict, org: str | None, has: bool, n: int) -> None:
    v3_head("①② 기관명 · 데이터목록", "기관명을 입력하고 데이터목록을 올리면 분류 · 진단 · 비교 결과가 열립니다",
            "데이터목록은 데이터명 · 설명 · 항목명 · 키워드를 적은 목록입니다. 데이터 값은 올리지 않습니다.")
    a, b = st.columns([1, 1.7], gap="medium")
    with a, st.container(border=True, height="stretch"):
        st.markdown("**① 기관명**" + (f" :gray[· 현재 {org}]" if org else ""))
        _org_form()
        st.caption("입력한 이름 그대로 화면에 표시합니다. 틀렸다면 다시 입력하고 [확인]을 누릅니다. 주관기관 4개 시는 기관명만 입력하면 결과가 열립니다.")
        if has:
            st.button("③ 분류 현황 보기 →", key="v3_to_result", type="primary", on_click=_go, args=("분류 현황",), width="stretch")
    with b, st.container(border=True, height="stretch"):
        st.markdown("**② 데이터목록**" + (f" :gray[· 현재 {n:,}건]" if has else ""))
        if not org:
            st.caption("기관명을 먼저 입력해 주세요.")
        else:
            if has and org in CITIES:
                st.caption("주관기관 4개 시는 수행사가 수집한 공개 목록(개방 목록·KOSIS)을 기본으로 넣었습니다. 아래에서 목록을 추가·수정할 수 있습니다.")
            elif not has:
                st.caption(f"「{org}」의 데이터목록이 아직 없습니다. 아래에서 올리면 ③ ④ ⑤ 결과가 열립니다.")
            render_upload_panel("intro", org)
    st.html(GUIDE_HTML)


# ---------------------------------------------------------------------------- ③ 분류 현황
def page_classify(data: dict[str, object], org: str) -> None:
    inventory = scope_frame(data["inventory"], org)  # type: ignore[arg-type]
    pairs: pd.DataFrame = scope_frame(data["pairs"], org)  # type: ignore[arg-type]
    categories: pd.DataFrame = data["categories"]  # type: ignore[assignment]
    links = pairs[pairs["linked"].eq(1)]
    counts = links.groupby(["goal", "issue"]).size().to_dict()
    filled = sum(1 for g in GOALS for i in ISSUES if counts.get((g, i), 0) > 0)
    linked_n = int(links["data_id"].nunique())
    source = inventory["source"].value_counts()

    v3_head(f"③ 분류 현황 · {org}", "우리 기관 데이터는 72개 카테고리 어디에 분류되는가",
            "데이터목록(메타정보)을 ISO 37101 6대 목표 × 12대 이슈 72개 카테고리로 분류한 결과입니다. 한 데이터가 여러 카테고리에 연결될 수 있습니다.")
    v3_kpis([
        ("데이터목록", f"{len(inventory):,}건", " · ".join(f"{name} {n:,}" for name, n in source.head(3).items()), "기관의 데이터목록 전체 건수와 출처별 건수"),
        ("분류된 데이터", f"{linked_n:,}건", f"분류되지 않음 {len(inventory) - linked_n:,}건", "72개 카테고리 중 하나 이상에 연결된 데이터 건수"),
        ("카테고리 연결", f"{len(links):,}건", f"데이터목록 1건당 카테고리 연결 {len(links) / max(len(inventory), 1):.1f}개",
         "한 데이터가 여러 카테고리에 들어갈 수 있어(다중 분류) 연결 건수는 데이터목록 건수보다 많을 수 있습니다. 1건당 개수 = 카테고리 연결 ÷ 데이터목록 전체 건수"),
        ("데이터가 있는 카테고리", f"{filled} / 72", f"빈 카테고리 {72 - filled}개", "데이터가 1건 이상 분류된 카테고리 수"),
    ])
    if "unclassified_reason" in inventory:
        # 분류되지 않은 데이터의 사유는 화면에 펼치지 않고 엑셀로 받아 본다(12-02 사용자 지시).
        un = inventory[~inventory["data_id"].isin(set(links["data_id"]))].copy()
        # 사유는 담당자가 읽는 말로 보여 준다(12-02 사용자 지시 「너무 AI 스러운 말」). 옛 이름으로 만든 결과도 같은 말로 바꾼다.
        un["unclassified_reason"] = un["unclassified_reason"].replace("", "주제를 알 수 있는 말이 없음").replace(REASON_LABEL)
        rs = un["unclassified_reason"].value_counts().rename_axis("사유").reset_index(name="건수")
        cols = {"data_id": "번호", "name": "데이터명", "unclassified_reason": "분류되지 않은 사유", "source": "출처", "dept": "관리부서",
                "domain": "데이터 종류", "overview": "개요·설명", "items": "항목명", "keywords": "키워드"}
        detail = un[[c for c in cols if c in un.columns]].rename(columns=cols)
        note = pd.DataFrame({"사유": list(REASON_NOTE), "설명": list(REASON_NOTE.values())})
        d1, d2 = st.columns([4.4, 1.3], vertical_alignment="center")
        d1.markdown(f"**분류되지 않은 데이터 {len(un):,}건** :gray[· " + " · ".join(f"{r.사유} {r.건수:,}건" for r in rs.head(4).itertuples()) + "]")
        d2.download_button(":material/table_view: 사유 엑셀 받기", to_xlsx({"사유별 건수": rs, "데이터별 사유": detail, "안내": note}),
                           file_name=f"{org}_분류되지않은데이터_사유.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch", help="사유별 건수 · 데이터별 사유(데이터명·출처·관리부서·설명·항목명) · 안내 3개 시트")
    sel = v3_sel(org, max(((g, i) for g in GOALS for i in ISSUES), key=lambda key: counts.get(key, 0)))
    # 배치(12-03 사용자 지시): [분류 지도 | 설명란] 한 줄, 지도·설명란 켜기/끄기(둘 다 끌 수는 없음)
    show_map, show_panel = v3_view_toggles("분류 지도")
    left, right = v3_row(show_map, show_panel)
    if show_map:
        with left, st.container(border=True, height="stretch"):
            st.markdown("**72개 카테고리 분류 지도** :gray[· 칸 숫자 = 분류된 데이터 건수 · "
                        + ("칸을 누르면 오른쪽에 연결된 데이터]" if show_panel else "칸을 고르고 설명란을 켜면 연결된 데이터를 봅니다]"))
            # 칸 숫자는 연결된 데이터 전체 건수 하나만 보여 준다(12-02 「3+1건이 뭔데?」 → 나눠 쓰지 않음, 구분은 오른쪽 표 「연결 근거」에)
            cells = {(g, i): heat_cell(int(counts.get((g, i), 0)), 1) for g in GOALS for i in ISSUES}
            goal_notes = {g: f"{sum(int(counts.get((g, i), 0)) for i in ISSUES):,}건" for g in GOALS}
            issue_notes = {i: f"{sum(int(counts.get((g, i), 0)) for g in GOALS):,}건" for i in ISSUES}
            hit = v3_map(v3_grid_svg(cells, None, sel, goal_notes, issue_notes, MAP_W if show_panel else MAP_W_WIDE),
                         [("30건 이상", HEAT_COLORS[0]), ("15–29건", HEAT_COLORS[1]), ("1–14건", HEAT_COLORS[2]), ("0건", HEAT_COLORS[3]), ("선택 카테고리", "sel")],
                         title="칸 색 = 분류된 데이터 건수(파랑이 진할수록 많음)")
            st.caption("칸 색은 데이터가 얼마나 분류됐는지(양)만 보여 줍니다. 그 카테고리에 필요한 데이터(KSA 지표)를 갖췄는지는 ④ 공백 진단에서 녹색·황색·주황으로 따로 판정하므로, 여기서 진한 칸도 ④에서 「확보 검토」일 수 있습니다.")
            if hit and hit != sel:
                v3_pick_map(org, hit)
    if show_panel:
        with right, st.container(border=True, height="stretch"):
            category = f"{sel[0]} × {sel[1]}"
            linked = links[links["goal"].eq(sel[0]) & links["issue"].eq(sel[1])].sort_values("similarity", ascending=False)
            st.markdown(f"**선택 카테고리 · {category}** :gray[· 연결 데이터 {len(linked):,}건]")
            statement = categories.loc[categories["category"].eq(category), "statement"]
            if len(statement):
                st.caption(f"이 카테고리가 묻는 것(ISO 37101): {statement.iloc[0]}")
            if linked.empty:
                st.info("이 카테고리에 연결된 데이터가 없습니다. 「④ 공백 진단」에서 필요한 데이터를 확인합니다.")
            else:
                lv_name = {"강": "데이터명", "중": "항목명", "약": "설명·키워드", "없음": "없음(확인 필요)", "지표": "필요 데이터 이름 일치"}
                view = linked.assign(_o=linked.get("evidence_level", pd.Series("", index=linked.index)).map({"강": 0, "중": 1, "약": 2, "없음": 3, "지표": 4}).fillna(5)).sort_values(["_o", "similarity"], ascending=[True, False])
                # 담당자가 읽는 말로 바꿔 보여 준다(분류 결과 파일의 값은 그대로)
                lvl = view.get("evidence_level", pd.Series("", index=view.index)).astype(str)
                evid = view["evidence"].astype(str).str.replace("일치한 말 없음(의미 점수만) · 검수 우선", "없음(내용만 비슷함) · 확인 필요", regex=False)
                evid = evid.where(lvl.ne("지표"), evid.str.replace(r"^KSA 지표 「(.*)」 근거 데이터$", r"필요 데이터 「\1」 이름과 같음", regex=True))
                gbas = (view.get("goal_basis", pd.Series("", index=view.index)).astype(str)
                        .str.replace(r"^목표 단서어 「(.*)」$", r"「\1」 포함", regex=True)
                        .str.replace("ISO 질문과 가장 가까움", "ISO 질문 내용과 가장 비슷함", regex=False)
                        .str.replace("KSA 지표 배치", "필요 데이터가 놓인 칸", regex=False))
                table = pd.DataFrame({
                    "번호": range(1, len(view) + 1),
                    "데이터명": view["name"].astype(str),
                    "연결 근거": lvl.map(lv_name).fillna(""),
                    "분야를 알려 준 말": evid,
                    "목표를 고른 이유": gbas,
                })
                st.dataframe(table, hide_index=True, height=392, width="stretch",
                             column_config={"번호": st.column_config.NumberColumn(width=44), "데이터명": st.column_config.TextColumn(width=180), "연결 근거": st.column_config.TextColumn(width=86),
                                            "분야를 알려 준 말": st.column_config.TextColumn(width=130), "목표를 고른 이유": st.column_config.TextColumn(width=140)})
                n_ind = int(lvl.eq("지표").sum())
                st.caption("데이터명에서 근거를 찾은 것부터 보여 줍니다. 데이터명·항목명·설명에 그 분야를 가리키는 말이 있고, 내용도 그 분야에 가장 가까울 때만 분류했습니다."
                           + (f" 「필요 데이터 이름 일치」 {n_ind}건은 주제 분류가 아니라, 데이터명이 이 칸의 필요 데이터(KSA 지표) 이름과 같아 함께 표시한 것입니다." if n_ind else ""))

    with st.container(border=True, key="v3_invtabs"):  # 탭 영역 높이 고정(탭 전환 때 화면이 위로 튀지 않게, CSS .st-key-v3_invtabs)
        st.markdown("**데이터목록 현황** :gray[· 아래 탭을 누르면 항목별 분포를 봅니다]")
        t_kind, t_dept, t_form, t_cycle, t_space, t_meta = st.tabs(["데이터 종류", "관리부서", "자료 형태", "갱신주기", "공간단위", "메타정보 기재(AI 활용성 참고)"])
        with t_meta:
            frame = pd.DataFrame({"항목": ["설명·키워드·항목명을 적은 목록", "갱신주기를 적은 목록", "읍면동 이하 공간단위 목록"],
                                  "비율": [inventory["required_ok"].mean() * 100, inventory["cycle_ok"].mean() * 100, inventory["spatial_unit"].isin(["읍면동", "좌표(주소)", "시설 단위"]).mean() * 100]})
            st.altair_chart(simple_bar(frame, "항목", "비율", sort=list(frame["항목"]), height=170, fmt=".0f", domain=[0, 100], x_title="데이터목록 중 비율(%)"))
            st.caption("데이터 값은 보지 않습니다. 설명·갱신주기·공간단위가 비어 있으면 분류와 AI 활용이 어려우므로 목록을 보완할 때 참고합니다.")
        with t_kind:
            kind = inventory.groupby("domain").size().rename("데이터_건").reset_index()
            st.altair_chart(simple_bar(kind, "domain", "데이터_건", sort=DOMAIN_ORDER, height=250))
        with t_dept:
            dept = inventory.groupby("dept").size().nlargest(10).rename("데이터_건").reset_index()
            st.altair_chart(simple_bar(dept, "dept", "데이터_건", height=260))
            st.caption("등록 건수 상위 10개 부서 · 「미기재」는 목록에 관리부서가 적혀 있지 않은 데이터")
        with t_form:
            form_chart(inventory, 220)
        with t_cycle:
            cycle = inventory.groupby("update_cycle").size().rename("데이터_건").reset_index()
            st.altair_chart(simple_bar(cycle, "update_cycle", "데이터_건", sort=["수시", "월", "분기", "반기", "연", "미기재"], height=220))
        with t_space:
            spatial = inventory.groupby("spatial_unit").size().rename("데이터_건").reset_index()
            st.altair_chart(simple_bar(spatial, "spatial_unit", "데이터_건", sort=["시", "읍면동", "좌표(주소)", "시설 단위", "미기재"], height=220))


# ---------------------------------------------------------------------------- ④ 공백 진단·확보 우선순위
def page_gap(data: dict[str, object], org: str) -> None:
    diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
    needs: pd.DataFrame = data["needs"]  # type: ignore[assignment]
    inventory = scope_frame(data["inventory"], org)  # type: ignore[arg-type]
    duplicates = scope_frame(data["duplicates"], org)  # type: ignore[arg-type]
    ranked = ranked_diagnosis(diagnosis, org)
    diag = diagnosis[diagnosis["city"].eq(org)]
    needs_org = needs[needs["city"].eq(org)]
    counts = diag["status"].value_counts()
    missing_all = needs_org[needs_org["held"].astype(int).eq(0)]
    gap = ranked[ranked["rank"].gt(0)].sort_values("rank").reset_index(drop=True)

    slot = v3_head(f"④ 공백 진단·확보 우선순위 · {org}", "어느 카테고리에 필요한 데이터가 비어 있고, 무엇부터 확보를 검토할 것인가",
                   "카테고리마다 필요한 데이터를 갖고 있는지로 충족 · 보강 필요 · 확보 검토를 판정하고 확보 순서를 제시합니다. "
                   "정책 추진에 필요한 분야와 취약 분야를 파악하고 투자 우선순위를 검토하는 자료로 씁니다. 판정 기준은 협의 전 시험값입니다.")
    slot.download_button(":material/table_view: 분석결과 엑셀",
                         build_excel(org, "v1", diagnosis, needs, data["inventory"], data["pairs"], data["duplicates"]),  # type: ignore[arg-type]
                         file_name=f"{org}_데이터분류진단_분석결과.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch",
                         help="카테고리 진단 · 필요 데이터 대조(전체) · 데이터목록 · 카테고리 판정 · 부서 간 중복 후보 5개 시트")
    n_ok = int(counts.get("충족", 0))
    v3_kpis([
        ("충족 카테고리", f"{n_ok} / {len(diag)}", f"데이터 충족도 {fmt_pct(n_ok / max(len(diag), 1))}", "필요 데이터 보유 비율이 충족 인정 비율 이상인 카테고리 수(확보 분야)"),
        ("보강 필요", f"{int(counts.get('보강 필요', 0))}개", "필요 데이터 일부만 보유", "필요 데이터 가운데 일부만 갖고 있는 카테고리(부족 분야)"),
        ("확보 검토", f"{int(counts.get('확보 검토', 0))}개", "필요 데이터 보유 0종", "필요 데이터를 하나도 갖고 있지 않은 카테고리(부족 분야)"),
        ("추가 확보 필요 데이터", f"{len(missing_all):,}종", f"그중 핵심 {int(missing_all['core'].astype(int).eq(1).sum()):,}종 · 항목 확인 필요 {int(missing_all.get('held_level', pd.Series(dtype=str)).eq('보유 추정').sum()):,}종",
         "보유로 확인하지 못한 필요 데이터 종 수. 「보유 추정」은 설명이나 의미로는 맞지만 항목명으로 확인되지 않아 보유로 세지 않은 것입니다."),
    ])
    top = gap.iloc[0] if len(gap) else ranked.iloc[0]
    sel = v3_sel(org, (str(top["goal"]), str(top["issue"])))
    row = ranked[ranked["goal"].eq(sel[0]) & ranked["issue"].eq(sel[1])].iloc[0]

    # 배치(12-03 사용자 지시): ③과 같이 [진단 지도 | 설명란(확보 우선순위 + 선택 카테고리)] 한 줄.
    # 지도·설명란은 켜기/끄기(둘 다 끌 수는 없음). 설명란만 켜면 확보 우선순위와 선택 카테고리를 나란히 둔다.
    show_map, show_panel = v3_view_toggles("진단 지도")
    left, right = v3_row(show_map, show_panel)
    if show_map:
        with left, st.container(border=True, height="stretch"):
            st.markdown("**72개 카테고리 진단 지도** :gray[· 칸 = 진단 상태 · 보유 종 수/필요 종 수 · 아래 줄 = ③ 분류 건수 · "
                    + ("칸을 누르면 오른쪽에 상세]" if show_panel else "칸을 고르고 설명란을 켜면 상세를 봅니다]"))
            lk = scope_frame(data["pairs"], org)  # type: ignore[arg-type]
            n_cls = lk[lk["linked"].eq(1)].groupby(["goal", "issue"]).size().to_dict()
            cells = {}
            for r in diag.itertuples():
                base = status_cell(pd.Series(r._asdict()))
                cells[(r.goal, r.issue)] = Cell(base.fill, base.text, base.text_color, [f"분류 {int(n_cls.get((r.goal, r.issue), 0)):,}건"])
            ok = diag.assign(_ok=diag["status"].eq("충족"))
            goal_notes = {g: f"충족 {int(v.sum())}/{len(v)}" for g, v in ok.groupby("goal")["_ok"]}
            issue_notes = {i: f"충족 {int(v.sum())}/{len(v)}" for i, v in ok.groupby("issue")["_ok"]}
            outlines = {(r.goal, r.issue): (V3_INK, 2.5, "6 4") for r in gap.head(10).itertuples()}
            hit = v3_map(v3_grid_svg(cells, outlines, sel, goal_notes, issue_notes, MAP_W if show_panel else MAP_W_WIDE),
                         [("충족(필요 데이터 2/3 이상 보유)", STATUS_HEX["충족"]), ("보강 필요(일부 보유)", STATUS_HEX["보강 필요"]), ("확보 검토(보유 0종)", STATUS_HEX["확보 검토"]),
                          ("확보 우선 상위 10개", "dash"), ("선택 카테고리", "sel")],
                         title="칸 색 = 필요 데이터(KSA 지표) 보유 상태")
            st.caption("③ 분류 지도의 파랑은 「데이터가 몇 건 분류됐나(양)」, 여기 녹색·황색·주황은 「그 카테고리에 필요한 데이터를 갖췄나」입니다. "
                       "분류 건수가 많아도 필요한 지표에 맞는 데이터가 없으면 「확보 검토」로 나옵니다(예: 행사·시설 안내는 많지만 지표 값을 담은 데이터가 없는 경우). "
                       "보유 여부는 같은 이슈 행에 분류된 우리 기관 데이터의 데이터명 · 항목명으로 판정하고, 데이터명이 KSA 지표를 직접 가리키는 데이터도 보유로 인정합니다(설명란 「선택 카테고리」 표에 표시).")
            if hit and hit != sel:
                v3_pick_map(org, hit)
    if show_panel:
        if show_map:
            with right:
                pane_a, pane_b = st.container(), st.container()
        else:
            pane_a, pane_b = st.columns([1, 1.35])
        where = "아래에" if show_map else "오른쪽에"
        with pane_a, st.container(border=True, height="content" if show_map else "stretch"):
            st.markdown(f"**확보 우선순위** :gray[· 대상 {len(gap)}개 카테고리 · 행을 누르면 {where} 상세]")
            picked = v3_row_list(gap, sel, key=f"v3_gap_rows_{org}", height=230 if show_map else 420)
            if picked and picked != sel:
                v3_pick_map(org, picked)
            st.caption("필요 데이터가 하나라도 없는 카테고리를 정책 중요도가 높고 공백지수가 큰 순서로 놓았습니다.")
        with pane_b, st.container(border=True, height="stretch"):
            rank_text = f"확보 순위 {int(row['rank'])}위" if int(row["rank"]) > 0 else "필요 데이터를 모두 보유"
            st.markdown(f"**선택 카테고리 · {row['category']}** :gray[· {rank_text}]")
            v3_chips([
                ("진단 상태", str(row["status"]), "충족 · 보강 필요 · 확보 검토"),
                ("공백지수", f"{row['gap_index']:.2f}", "1.00 = 필요 데이터가 하나도 없음, 0 = 모두 보유"),
                ("중요도", str(row["importance"]), HELP_IMPORTANCE),
                ("확보 구분", str(row["priority_group"]), HELP_GROUP + " / " + HELP_FEAS + " 확보 주체는 기관(담당 부서)입니다."),
            ])
            row_needs = needs_org[needs_org["category"].eq(row["category"])]
            level = row_needs.get("held_level", pd.Series(np.where(row_needs["held"].astype(int).eq(1), "보유", "미보유"), index=row_needs.index)).replace({"미보유": "없음"})
            shown = level.ne("없음")
            detail = pd.DataFrame({
                "번호": range(1, len(row_needs) + 1),
                "필요 데이터(KSA 지표)": [f"{row['category']}에 연결되는 데이터(지표 없음)" if str(n).endswith("연결 데이터") else str(n) for n in row_needs["need_name"]],
                "구분": np.where(row_needs["core"].astype(int).eq(1), "핵심", "보조"),
                "보유 여부": level.values,
                "우리 기관 데이터(목록명)": np.where(shown, row_needs["best_match"].astype(str), ""),
                "보유로 본 이유": np.where(shown, row_needs.get("held_basis", pd.Series("", index=row_needs.index)).astype(str), ""),
                "생산 기관(참고)": row_needs.get("producer", pd.Series("", index=row_needs.index)).astype(str).values,
            })
            st.dataframe(detail, hide_index=True, width="stretch", height=min(35 * (len(detail) + 1) + 3, 248),
                         column_config={"번호": st.column_config.NumberColumn(width=44), "필요 데이터(KSA 지표)": st.column_config.TextColumn(width=220 if show_map else 300), "구분": st.column_config.TextColumn(width=40),
                                        "보유 여부": st.column_config.TextColumn(width=66), "우리 기관 데이터(목록명)": st.column_config.TextColumn(width=150), "보유로 본 이유": st.column_config.TextColumn(width=130)})
            st.caption("「우리 기관 데이터(목록명)」은 기관 데이터목록에 있는 데이터 가운데 그 필요 데이터를 담은 것으로 본 데이터입니다. 「보유」만 충족 계산에 넣고, 「보유 추정」(설명에만 근거) · 「참고 후보」(뜻만 비슷)는 아래에서 확인해 「보유 확인」을 고르면 다음 재계산 때 보유로 반영합니다. 생산 기관이 외부인 데이터는 외부 통계 연계로 확보합니다.")
            cand = row_needs[row_needs.get("held_level", pd.Series("", index=row_needs.index)).isin(["보유 추정", "참고 후보"])]
            if len(cand):
                with st.expander(f"보유 확인 입력(담당자) · {len(cand)}종"):
                    from pathlib import Path as _P
                    cpath = _P(__file__).resolve().parent.parent / "work" / "v4" / "보유확인_입력.csv"
                    old = pd.read_csv(cpath, encoding="utf-8-sig", dtype=str, keep_default_na=False) if cpath.exists() else pd.DataFrame(columns=["city", "category", "need_name", "데이터", "확인결과"])
                    ed = pd.DataFrame({"필요 데이터": cand["need_name"].values, "우리 기관 데이터(후보)": cand["best_match"].values, "확인 방법": cand.get("how_to_confirm", pd.Series("", index=cand.index)).values,
                                       "확인결과": [next((o.확인결과 for o in old.itertuples() if o.city == org and o.category == row["category"] and o.need_name == n), "미확인") for n in cand["need_name"]]})
                    out = st.data_editor(ed, hide_index=True, width="stretch", key=f"confirm_{org}_{row['category']}",
                                         column_config={"확인결과": st.column_config.SelectboxColumn(options=["미확인", "보유 확인", "해당 없음"], width=90)}, disabled=["필요 데이터", "우리 기관 데이터(후보)", "확인 방법"])
                    if st.button("확인 결과 저장", key=f"confirm_save_{org}_{row['category']}"):
                        keep = old[~((old.city == org) & (old.category == row["category"]) & old.need_name.isin(out["필요 데이터"]))]
                        new = pd.DataFrame({"city": org, "category": row["category"], "need_name": out["필요 데이터"], "데이터": out["우리 기관 데이터(후보)"], "확인결과": out["확인결과"]})
                        cpath.parent.mkdir(parents=True, exist_ok=True)
                        pd.concat([keep, new[new["확인결과"].ne("미확인")]]).to_csv(cpath, index=False, encoding="utf-8-sig")
                        st.success("저장했습니다. 다음 재계산(수행사) 때 반영됩니다.")

    named = int((~inventory["dept"].astype(str).str.startswith("미기재")).sum())
    if duplicates.empty:
        st.caption(f"비슷한 데이터를 다루는 부서(참고): 없음 — 관리부서가 적힌 {named:,}건 가운데, 서로 다른 부서가 이름·항목이 비슷한 데이터를 따로 관리하는 쌍을 찾습니다.")
    else:
        with st.container(border=True):
            st.markdown(f"**비슷한 데이터를 다루는 부서(참고)** :gray[· {len(duplicates)}쌍(관리부서가 적힌 {named:,}건 대상)]")
            view = duplicates[["name_a", "dept_a", "name_b", "dept_b", "similarity"]].copy()
            view.columns = ["데이터 A", "부서 A", "데이터 B", "부서 B", "비슷한 정도"]
            st.dataframe(view, hide_index=True, width="stretch", height=min(35 * (len(view) + 1) + 3, 250), column_config={"비슷한 정도": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
            st.caption("같은 기관 안에서 서로 다른 부서의 메타정보가 기준 이상 비슷한 쌍입니다. 원천 부서와 정리 여부는 기관에서 판단합니다.")
    with st.expander(":material/help: 진단·우선순위 기준(충족 판정 · 공백지수 · 정책 중요도 · 확보 구분)"):
        st.markdown(CRITERIA_MD)


# ---------------------------------------------------------------------------- ⑤ 기관 비교
def _cmp_cell(mine: int, other: int) -> Cell:
    text = f"{mine:,} / {other:,}"
    if mine == 0 and other == 0:
        return Cell(CMP_NONE, text, "#58616a")
    if other > mine and mine == 0:
        return Cell(CMP_ONLY, text, "#FFFFFF")
    if other > mine:
        return Cell(CMP_MORE, text, "#131416")
    return Cell(CMP_SAME, text, "#131416")


def _cmp_add_org(org: str) -> None:
    import pipeline as pl
    with st.expander(":material/add_circle: 목록에 없는 기관과 비교하려면 — 기관명 입력 → 그 기관의 데이터목록 올리기"):
        st.caption("주관기관 4개 시는 기본 제공됩니다. 그 밖의 기관은 그 기관의 데이터목록을 올리면 비교 대상 목록에 추가됩니다.")
        with st.form("cmp_org_form", border=False, enter_to_submit=True):
            f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
            f1.text_input("비교 대상 기관명", key="cmp_org_input", placeholder="예: OO시", max_chars=40)
            f2.form_submit_button("확인", width="stretch")
        name = (st.session_state.get("cmp_org_input") or "").strip()
        if name == org:
            st.warning("우리 기관과 같은 이름입니다. 비교할 다른 기관명을 입력해 주세요.")
        elif name:
            render_upload_panel("cmp", name, nav_after={"page": "기관 비교", "cmp_city": name})


def page_compare(org: str) -> None:
    """우리 기관(입력한 기관) ↔ 비교 대상 기관. 주관기관 4개 시는 기본 제공, 그 밖의 기관은 그 기관의 데이터목록을 올려야 비교한다."""
    import pipeline as pl
    items, cells, _ = cc_load()
    links = cc_links(items)
    have = set(items["시"])
    uploaded = sorted(set(items.loc[items["소속광역"].eq(pl.ORG_REGION), "시"]) - set(pl.CITIES))
    rest = [c for c in [c for c in pl.CITIES if c in have] + uploaded if c != org]

    slot = v3_head(f"⑤ 기관 비교 · {org}", "비교 대상 기관에는 있고 우리 기관에는 없는 데이터는 무엇인가",
                   "유사 지방정부 비교: 두 기관의 72개 카테고리 분류 건수를 한 지도에서 견주고, 비교 대상 기관에만 있는 데이터명을 찾습니다. "
                   "데이터명이 같은지로만 견주며 데이터 값은 보지 않습니다. 분류는 검수 전 시험 결과입니다.")
    if st.session_state.get("cmp_city") not in rest:
        st.session_state.pop("cmp_city", None)
    cmp = slot.selectbox("비교 대상 기관", rest, key="cmp_city") if rest else None
    if org not in have or not cmp:
        st.info("우리 기관의 분류 결과가 없습니다. 「①② 기관명 · 데이터목록」에서 목록을 올려 주세요." if org not in have
                else "비교할 기관이 없습니다. 아래에서 비교 대상 기관의 데이터목록을 올려 주세요.")
        _cmp_add_org(org)
        return

    a = cc_matrix(links, cells, org).set_index("code")
    b = cc_matrix(links, cells, cmp).set_index("code")
    na, nb = int((items["시"] == org).sum()), int((items["시"] == cmp).sum())
    grid = cells.set_index("code")[["goal", "issue"]].copy()
    grid["우리"], grid["비교"] = a["건수"], b["건수"]
    grid["차이"] = grid["우리"] - grid["비교"]
    mine = set(items[items["시"] == org]["이름키"])
    pool = links[(links["시"] == cmp) & (~links["이름키"].isin(mine))].drop_duplicates(["칸", "이름키"])
    only_n = pool.groupby("칸").size()
    # 비교 대상이 더 많은 카테고리: 우리 기관 0건 먼저, 그다음 차이 큰 순
    cand = grid[grid["비교"] > grid["우리"]].sort_values(["우리", "차이"]).reset_index()
    cand["없는 데이터명"] = cand["code"].map(only_n).fillna(0).astype(int)

    v3_kpis([
        (f"우리 기관 · {org}", f"{na:,}건", f"데이터가 있는 카테고리 {int((a['건수'] > 0).sum())} / 72", "우리 기관 데이터목록 건수"),
        (f"비교 대상 · {cmp}", f"{nb:,}건", f"데이터가 있는 카테고리 {int((b['건수'] > 0).sum())} / 72", "비교 대상 기관 데이터목록 건수"),
        ("비교 대상이 더 많은 카테고리", f"{len(cand)}개", f"그중 우리 기관 0건 {int((cand['우리'] == 0).sum())}개", "분류된 데이터 건수가 비교 대상 기관 쪽이 더 많은 카테고리 수"),
    ])
    by_cell = {(r.goal, r.issue): r for r in grid.reset_index().itertuples()}
    default = (str(cand.iloc[0]["goal"]), str(cand.iloc[0]["issue"])) if len(cand) else (GOALS[0], ISSUES[0])
    sel = v3_sel(org, default)

    # 배치(12-03): [비교 지도 | 설명란] 한 줄, 켜기/끄기는 ③ ④와 같다. 설명란만 켜면 목록과 선택 카테고리를 나란히 둔다
    show_map, show_panel = v3_view_toggles("비교 지도")
    left, right = v3_row(show_map, show_panel)
    if show_map:
        with left, st.container(border=True, height="stretch"):
            st.markdown(f"**72개 카테고리 비교 지도** :gray[· 칸 숫자 = {org} 건수 / {cmp} 건수 · "
                        + ("칸을 누르면 오른쪽에 상세]" if show_panel else "칸을 고르고 설명란을 켜면 상세를 봅니다]"))
            map_cells = {key: _cmp_cell(int(r.우리), int(r.비교)) for key, r in by_cell.items()}
            hit = v3_map(v3_grid_svg(map_cells, None, sel, width=MAP_W if show_panel else MAP_W_WIDE),
                         [("비교 대상에만 있음(우리 기관 0건)", CMP_ONLY), ("비교 대상이 더 많음", CMP_MORE), ("같거나 우리 기관이 더 많음", CMP_SAME), ("둘 다 없음", CMP_NONE), ("선택 카테고리", "sel")],
                         title="칸 색 = 두 기관의 분류 건수 비교(우리 / 비교 대상)")
            if hit and hit != sel:
                v3_pick_map(org, hit)
    if show_panel:
        with right, st.container(border=True, height="stretch"):
            pane_a, pane_b = (st.container(), st.container()) if show_map else st.columns([1, 1.2], gap="large")
            where = "아래에" if show_map else "오른쪽에"
            with pane_a:
                st.markdown(f"**비교 대상이 더 많은 카테고리** :gray[· {len(cand)}개 · 행을 누르면 {where} 상세]")
                if cand.empty:
                    st.info(f"{cmp} 쪽이 {org}보다 더 많은 카테고리가 없습니다.")
                else:
                    # 체크칸 없이 행 자체를 누르면 아래 「선택 카테고리」가 바뀐다(12-02 사용자 지시)
                    heads = [("번호", "n", ""), ("카테고리", "c", ""), (org, "g", f"{org}에서 이 카테고리에 분류된 데이터 건수"),
                             (cmp, "g", f"{cmp}에서 이 카테고리에 분류된 데이터 건수"), ("없는 데이터명", "g", "비교 대상 기관에는 있고 우리 기관에는 같은 이름이 없는 데이터명 수")]
                    rows = [((str(r.goal), str(r.issue)), [k, f"{r.goal} × {r.issue}", f"{int(r.우리):,}", f"{int(r.비교):,}", f"{int(r.없는_데이터명):,}건"])
                            for k, r in enumerate(cand.rename(columns={"없는 데이터명": "없는_데이터명"}).itertuples(), start=1)]
                    picked = v3_click_rows(heads, rows, sel, "40px minmax(0,1fr) 64px 64px 84px", key=f"v3_cmp_rows_{org}_{cmp}", height=230)
                    if picked and picked != sel:
                        v3_pick_map(org, picked)
                    st.caption(f"우리 기관 건수가 0인 카테고리를 먼저, 그다음 건수 차이가 큰 순서입니다. 행을 누르면 {where} 그 카테고리의 정보가 나옵니다.")
            with pane_b:
                cur = by_cell[sel]
                st.markdown(f"**선택 카테고리 · {sel[0]} × {sel[1]}**")
                v3_chips([(org, f"{int(cur.우리):,}건", "우리 기관에서 이 카테고리에 분류된 데이터 건수"), (cmp, f"{int(cur.비교):,}건", "비교 대상 기관에서 이 카테고리에 분류된 데이터 건수")])
                names = pool[pool["칸"] == cur.code][["데이터명", "출처"]].reset_index(drop=True)
                if names.empty:
                    st.info(f"이 카테고리에는 {cmp}에만 있는 데이터명이 없습니다.")
                else:
                    names.columns = [f"{cmp}에는 있고 {org}에는 없는 데이터명", "출처"]
                    names.insert(0, "번호", range(1, len(names) + 1))
                    st.dataframe(names, hide_index=True, width="stretch", height=min(35 * (len(names) + 1) + 3, 178),
                                 column_config={"번호": st.column_config.NumberColumn(width=44), names.columns[1]: st.column_config.TextColumn(width=270), "출처": st.column_config.TextColumn(width=110)})
                    st.caption("데이터명이 같은지로만 견준 결과입니다. 실제 보유 여부는 담당 부서에서 확인합니다.")
    _cmp_add_org(org)


def report_bytes(data: dict, city: str) -> bytes:
    diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
    ranked = ranked_diagnosis(diagnosis, city)
    top = ranked[ranked["rank"].gt(0)].head(4)
    svg = status_map(scope_frame(diagnosis, city), [(r.goal, r.issue) for r in top.itertuples()], None)
    return build_report_html(city, diagnosis, data["inventory"], data["duplicates"], svg).encode("utf-8")  # type: ignore[arg-type]


# 쌍 검색(12-04 시험): KLID_PAIR_SEARCH=1 일 때만 켠다(모델 시험 화면 8663). 꺼져 있으면 아래 코드는 아무 일도 하지 않는다.
PAIR_ON = __import__("os").environ.get("KLID_PAIR_SEARCH") == "1"


@st.cache_resource(show_spinner=False)
def _pair_bank():
    import pair_search
    return pair_search.load_store(pl.WORK / "도우미_쌍")


RAG_ON = PAIR_ON and __import__("os").environ.get("KLID_RAG") == "1"  # 재순위 확인 + 문서 조각 검색·생성(12-04 시험)


@st.cache_resource(show_spinner=False)
def _rag_store():
    import rag_search
    return rag_search.RagStore(pl.WORK / "도우미_RAG")


def unclassified_summary(asst: Assistant, city: str) -> str:
    """기관의 분류되지 않은 데이터 건수와 사유별 건수(③ 분류 현황 화면의 「분류되지 않은 데이터 ○건」 줄과 같은 계산)."""
    inv = asst.data["inventory"]; inv = inv[inv["city"].eq(city)]
    if inv.empty:
        return f"{city}의 진단 결과가 아직 없어 건수를 알려 드릴 수 없습니다. 데이터목록을 올려 진단한 뒤 확인해 주세요."
    p = asst.data["pairs"]; linked = set(p[p["city"].eq(city) & p["linked"].eq(1)]["data_id"])
    un = inv[~inv["data_id"].isin(linked)]
    text = f"{city} 데이터목록 {len(inv):,}건 가운데 분류된 데이터는 {len(inv) - len(un):,}건, 분류되지 않은 데이터는 {len(un):,}건입니다."
    if len(un) and "unclassified_reason" in un:
        rs = un["unclassified_reason"].replace("", "주제를 알 수 있는 말이 없음").replace(REASON_LABEL).value_counts()
        text += " 사유별로는 " + " · ".join(f"{k} {v:,}건" for k, v in rs.items()) + "입니다."
    return text


_QTY = re.compile(r"몇|얼마|숫자|건수|개수|수치|\d")
_CARD = {  # 화면 위쪽 요약 숫자의 이름 → 어느 화면의 값인지
    "③": re.compile(r"분류된 데이터|카테고리 연결|데이터가 있는 카테고리|빈 카테고리|분류되지 않음|요약 숫자 네 개"),
    "④": re.compile(r"충족 카테고리|데이터 충족도|추가 확보 필요 데이터"),
    "⑤": re.compile(r"비교 대상이 더 많은 카테고리|요약 숫자 세 개"),
}


def screen_values(asst: Assistant, screen: str, city: str, cmp: str | None = None) -> str:
    """③ ④ ⑤ 화면 위쪽 요약 숫자를 그 화면과 같은 계산으로 낸다. 결과가 없으면 빈 문자열."""
    if screen == "③":
        inv = asst.data["inventory"]; inv = inv[inv["city"].eq(city)]
        if inv.empty:
            return ""
        p = asst.data["pairs"]; links = p[p["city"].eq(city) & p["linked"].eq(1)]
        linked_n = int(links["data_id"].nunique()); filled = int(links.groupby(["goal", "issue"]).ngroups)
        return (f"지금 {city}의 값은 데이터목록 {len(inv):,}건 · 분류된 데이터 {linked_n:,}건(분류되지 않음 {len(inv) - linked_n:,}건) · "
                f"카테고리 연결 {len(links):,}건(데이터목록 1건당 {len(links) / max(len(inv), 1):.1f}개) · 데이터가 있는 카테고리 {filled} / 72(빈 카테고리 {72 - filled}개)입니다.")
    if screen == "④":
        d = asst.data["diagnosis"]; d = d[d["city"].eq(city)]
        if d.empty:
            return ""
        c = d["status"].value_counts(); n_ok = int(c.get("충족", 0))
        n = asst.data["needs"]; miss = n[n["city"].eq(city) & n["held"].astype(int).eq(0)]
        est = int(miss["held_level"].eq("보유 추정").sum()) if "held_level" in miss else 0
        return (f"지금 {city}의 값은 충족 카테고리 {n_ok} / {len(d)}(데이터 충족도 {fmt_pct(n_ok / max(len(d), 1))}) · 보강 필요 {int(c.get('보강 필요', 0))}개 · 확보 검토 {int(c.get('확보 검토', 0))}개 · "
                f"추가 확보 필요 데이터 {len(miss):,}종(그중 핵심 {int(miss['core'].astype(int).eq(1).sum()):,}종 · 항목 확인 필요 {est:,}종)입니다.")
    if screen == "⑤" and cmp and cmp != city:
        items, cells, _ = cc_load(); links = cc_links(items)
        if not ({city, cmp} <= set(items["시"])):
            return ""
        a = cc_matrix(links, cells, city).set_index("code")["건수"]; b = cc_matrix(links, cells, cmp).set_index("code")["건수"]
        more = b > a
        return (f"지금 값은 우리 기관 {city} {int((items['시'] == city).sum()):,}건(데이터가 있는 카테고리 {int((a > 0).sum())} / 72) · 비교 대상 {cmp} {int((items['시'] == cmp).sum()):,}건(데이터가 있는 카테고리 {int((b > 0).sum())} / 72) · "
                f"비교 대상이 더 많은 카테고리 {int(more.sum())}개(그중 우리 기관 0건 {int((more & (a == 0)).sum())}개)입니다.")
    return ""


def add_values(text: str, asst: Assistant, q: str, org: str) -> str:
    """화면 숫자를 설명하는 고정 답에 그 숫자의 지금 값을 덧붙인다(12-07). 질문이 숫자·건수를 물었고, 답이 그 화면의 요약 숫자 이름을 말할 때만.
    기관을 말하지 않은 질문은 기준 기관, 도우미가 다루는 기관 하나를 말했으면 그 기관의 값."""
    if not _QTY.search(q) or "지금 " + (org or "") in text or "{" in text:
        return text
    named = list(dict.fromkeys(c for c, _ in asst.find_cities(q) if c in asst.allowed_cities()))
    target = named[0] if len(named) == 1 else org
    if not target:
        return text
    add = []
    scr = next((k for k in ("⑤", "④", "③") if _CARD[k].search(text)), None)  # ④ ⑤ 답도 ③의 숫자 이름을 함께 말하므로 뒤 화면부터 본다
    if scr:
        try:
            v = screen_values(asst, scr, target, st.session_state.get("cmp_city"))
        except Exception:
            v = ""
        if v:
            add.append(v)
    return text + ("\n\n" + "\n\n".join(add) if add else "")


def fill_slots(text: str, asst: Assistant, q: str, org: str) -> str:
    """고정 답의 빈칸 채우기. 기관을 말하지 않은 질문은 기준 기관으로 해석하고, 도우미가 다루는 기관 하나를 말했으면 그 기관으로 해석한다.
    {기관명} = 지금 입력된 기관 · {대상기관} = 질문이 가리키는 기관 · {화면} = 지금 보는 화면 · {분류되지않은현황} = 대상 기관의 건수·사유별 건수."""
    named = list(dict.fromkeys(c for c, _ in asst.find_cities(q) if c in asst.allowed_cities()))
    target = named[0] if len(named) == 1 else org
    if "{분류현황값}" in text:
        text = text.replace("{분류현황값}", (screen_values(asst, "③", target) if target else "") or f"{target or '기관'}의 분류 결과가 아직 없습니다. 데이터목록을 올려 진단한 뒤 확인해 주세요.")
    if "{진단현황값}" in text:
        text = text.replace("{진단현황값}", (screen_values(asst, "④", target) if target else "") or f"{target or '기관'}의 진단 결과가 아직 없습니다. 데이터목록을 올려 진단한 뒤 확인해 주세요.")
    if "{데이터출처현황}" in text:
        inv = asst.data["inventory"]; inv = inv[inv["city"].eq(target)] if target else inv.head(0)
        text = text.replace("{데이터출처현황}", (f"{target} 진단에는 데이터목록 {len(inv):,}건을 썼습니다. 출처별로는 " + " · ".join(f"{k} {v:,}건" for k, v in inv["source"].value_counts().items()) + "입니다.")
                            if len(inv) else f"{target or '기관'}의 데이터목록이 아직 없습니다. 「①② 기관명 · 데이터목록」에서 목록을 올려 주세요.")
    if "{분류되지않은현황}" in text:
        text = text.replace("{분류되지않은현황}", unclassified_summary(asst, target) if target else "기관명을 먼저 입력해 주세요.")
    return (text.replace("{대상기관}", target or "(아직 입력되지 않음)").replace("{기관명}", org or "(아직 입력되지 않음)")
                .replace("{화면}", PAGE_LABEL.get(st.session_state.get("page", ""), "") or "(알 수 없음)"))


def qa_pair_reply(asst: Assistant, q: str, org: str) -> dict | None:
    """고정 답 · 범위 밖 안내 · 되묻기 가운데 하나로 답할 수 있으면 메시지를, 아니면 None(기존 기능 선택으로)."""
    import pair_search
    t0 = time.time()
    pending = st.session_state.pop("asst_pair_wait", None)
    try:
        verify = rag = rescue = None
        if RAG_ON:
            import rag_search
            store = _rag_store()
            verify, rag = (lambda d, q_: rag_search.verify_pair(store.rr, d, q_)), (lambda q_: rag_search.answer(store, q_))
            rescue = lambda d, q_: rag_search.rescue_pair(store.rr, d, q_)
        prev = st.session_state.get("asst_prev")       # 바로 앞 질문(짧은 뒷말을 앞 질문과 이어서 찾는 데 씀)
        m, nxt = pair_search.respond(_pair_bank(), asst, q, org, st.session_state.get("page"), pending, verify, rag, rescue, prev=prev)
        _why = (m or {}).get("route", {}).get("reason", "")
        if not (pending and q.strip() in pending):
            st.session_state["asst_prev"] = {"q": q, "group": _why.split()[2] if _why.startswith("고정 답") else ""}
    except Exception:
        return None  # 쌍 저장소·임베딩을 못 쓰면 기존 흐름 그대로
    if nxt:
        st.session_state["asst_pair_wait"] = nxt
    if m is None:
        return None
    if "고정 답" in m["route"]["reason"]:  # 화면 숫자를 설명하는 답에는 그 숫자의 지금 값을 덧붙인다(12-07)
        m = {**m, "text": add_values(m["text"], asst, q, org)}
    if "{" in m["text"]:  # 답의 빈칸을 지금 입력값·기준 기관의 결과로 채운다(12-07)
        m = {**m, "text": fill_slots(m["text"], asst, q, org)}
    return {"role": "assistant", "polish": None, "table": None, "sec": round(time.time() - t0, 1), **m}


TOOL_LABELS = {**TOOLS, "pair": "화면·기준 안내", "session": "입력 정보 확인"}  # 답 아래 회색 줄 · 대화기록에 쓰는 기능 이름
_SESSION_ORG = re.compile(r"(우리|내|제|저희|지금|현재|입력한|입력된|넣은|선택한|선택된|기준|여기|이)\s*(시|기관|지자체|도시|곳)\s*(의\s*)?(이름|명칭)"       # 「우리 시 이름」처럼 묻는 말이 없어도
                          r"|(우리|내|제|저희|지금|현재|입력한|입력된|넣은|선택한|선택된|기준)\s*(시|기관|지자체|도시)\s*(이|은|는|가|을|를)?\s*(뭐|뭔|뭘|무엇|무슨|어디|어딘|누구|알려|말해)"
                          r"|기관\s*(명|이름)|(시|지자체|도시)\s*(이름|명칭)|(지금|현재|입력한|입력된|선택한|선택된|기준)\s*(시|기관|지자체)\s*(은|는|이)?\s*\??$|내가\s*(입력|넣|친|적|쓴)[^?]{0,8}(기관|시|이름)|어느\s*(시|기관)\s*(로|으로|를|을|꺼|거)?\s*(보고|설정|입력|되어|돼|야|인|지)")
_SESSION_PAGE = re.compile(r"(지금|현재|여기|내가)[^?]{0,10}(무슨|어느|어떤|몇\s*번)\s*화면|(지금|현재)\s*(보고\s*있는\s*)?화면\s*(이|은|는)?\s*(뭐|뭔|무엇|어디)")
_SESSION_NOT = re.compile(r"현황|비교|데이터|자료|칸|카테고리|부족|우선|보고서|반영|목록|분류|진단|왜|잘못|오타|틀[렸리]|바꾸|바꿔|고치|고쳐|수정|비워|엑셀|서식|양식|다른\s*(시|기관)|시청|구청|군청")
PAGE_LABEL = {"입력": "①② 기관명 · 데이터목록", "분류 현황": "③ 분류 현황", "공백 진단": "④ 공백 진단·확보 우선순위", "기관 비교": "⑤ 기관 비교"}


def session_reply(q: str, org: str) -> dict | None:
    """사용자가 입력한 정보(기관명 · 지금 보는 화면)를 되묻는 질문에는 입력값 그대로 답한다(12-07 사용자 지시: 입력받은 정보는 다시 알려 줄 수 있어야 함)."""
    if len(q) > 40 or _SESSION_NOT.search(q):
        return None
    page = PAGE_LABEL.get(st.session_state.get("page", ""), "")
    if _SESSION_ORG.search(q):
        text = (f"지금 입력된 기관은 **{org}**입니다." + (f" 지금 보고 계신 화면은 「{page}」입니다." if page else "") + " 기관을 바꾸려면 「①② 기관명 · 데이터목록」 화면의 ① 기관명 칸에 다시 입력하고 [확인]을 눌러 주세요.") if org else             "아직 기관명이 입력되지 않았습니다. 「①② 기관명 · 데이터목록」 화면의 ① 기관명 칸에 기관명을 입력하고 [확인]을 눌러 주세요."
    elif _SESSION_PAGE.search(q) and page:
        text = f"지금 보고 계신 화면은 「{page}」" + (f"이고, 입력된 기관은 **{org}**입니다." if org else "입니다.")
    else:
        return None
    return {"role": "assistant", "polish": None, "table": None, "sec": 0.0, "text": text, "followups": [], "route": {"tool": "session", "via": "규칙", "my": org, "reason": "입력 정보 확인"}}


_MAP_REQ = re.compile(r"분류\s*지도|현황\s*지도|분류\s*현황|72\s*칸|^\s*(우리\s*시\s*)?현황"
                      r"|전반적|전체적으로|잘\s*하고\s*있|(지금|현재)\s*상태|어떤\s*상태")   # 뒤 줄: 현황을 묻는 일상 말투(「전반적으로 어떤지 한번 봐줘」가 불만 응대 답으로 가던 문제, 12-07)
_MAP_NOT = re.compile(r"뭐|뭘|뭔|무슨|무엇|뜻|의미|이란|어떻게|왜|차이|어디|색|숫자|몇|안\s*나|않|다운|엑셀|탭|표")


def map_request(q: str) -> bool:
    """「분류지도」「분류지도를 보여줘」「현황」처럼 현황·분류 지도를 보여 달라는 짧은 요청(12-07 사용자 지시: 현황 요약으로 인지되면 분류 지도를 띄운다).
    뜻·방법·까닭을 묻는 질문은 제외한다(그런 질문은 설명으로 답한다)."""
    return len(q) <= 25 and bool(_MAP_REQ.search(q)) and not _MAP_NOT.search(q)


def chat_map_svg(asst: Assistant, city: str) -> str | None:
    """도우미 대화에 띄울 72개 카테고리 분류 지도(③ 분류 현황의 지도와 같은 계산 · 같은 그림). 분류 결과가 없으면 None."""
    p_ = asst.data["pairs"]; links = p_[p_["city"].eq(city) & p_["linked"].eq(1)]
    if links.empty:
        return None
    counts = links.groupby(["goal", "issue"]).size().to_dict()
    cells = {(g, i): heat_cell(int(counts.get((g, i), 0)), 1) for g in GOALS for i in ISSUES}
    svg = v3_grid_svg(cells, None, None, {g: f"{sum(int(counts.get((g, i), 0)) for i in ISSUES):,}건" for g in GOALS},
                      {i: f"{sum(int(counts.get((g, i), 0)) for g in GOALS):,}건" for i in ISSUES}, MAP_W)
    return svg if "xmlns=" in svg else svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)


def assistant_reply(asst: Assistant, data: dict, q: str, file_path: str | None, org: str, polish_on: bool) -> dict:
    files = [file_path] if file_path else None
    t0 = time.time()
    if not files:
        _s = session_reply(q, org)
        if _s:
            return _s
    forced = False
    if not files and map_request(q):                        # 지도·현황을 보여 달라는 요청은 용어 설명·sLLM 기능 선택으로 보내지 않고 현황 조회로 답한다
        _r = asst.route(q, org, use_llm=False)
        forced = not _r.reason.startswith(OUTSIDE) and _r.tool in ("none", "status") and bool(_r.my_city)
    if PAIR_ON and not files and not forced:
        _m = qa_pair_reply(asst, q, org)
        if _m:
            return _m
    r = _r if forced else asst.route(q, org)
    if forced:
        r.tool, r.via, r.steps = "status", "rule", ["status"]
    if files:
        r.tool, r.via = "apply", "rule"
    msg: dict = {"role": "assistant", "route": {"tool": r.tool, "via": r.via, "my": r.my_city, "other": r.other_city, "category": r.category, "steps": r.steps,
                                                "data": r.data_name, "reason": r.reason}}
    texts, table, nav, follow = [], None, None, []
    if r.tool == "none" and r.reason.startswith(OUTSIDE):
        texts.append(outside_text(r.reason[len(OUTSIDE) + 1:-1], asst.allowed_cities()))
        follow = SUGGEST[:3]
    elif r.tool == "none":
        texts.append(("요청하신 내용은 도우미 기능 밖입니다. " + ("이 도우미는 데이터 값(통계 수치·품질·결측 등)을 보지 않고, 데이터 목록(메타정보)으로 분야별 보유 상태만 진단합니다. " if ("품질" in r.reason or "값" in r.reason) else ("정책·입지 조언은 하지 않고 데이터 보유 상태를 안내합니다. " if "조언" in r.reason else "")))
                     + "현황 조회·칸 근거·비교·발굴·반영·보고서 중에서 골라 질문해 주세요.")
        follow = SUGGEST[:3]
    elif r.tool == "apply":
        if files:
            tmp = Path(files[0])
            r.my_city = org  # 올린 목록은 첫 화면에 입력한 기관명으로 반영한다
            up = pl.read_form(tmp)
            if len(up) and (up["기관명"] != org).any():
                up0 = up.drop(columns=["엑셀행"]); up0["기관명"] = org; pl.write_form(up0, tmp); up = pl.read_form(tmp)
            err = pl.validate(up, r.my_city)
            cur_ids = set(pl.read_form(pl.master_path(r.my_city))["관리번호"]) if pl.master_path(r.my_city).exists() else set()
            new_n = int((~up["관리번호"].isin(cur_ids) | (up["관리번호"] == "")).sum()) if len(up) else 0
            if len(up) == 0 or len(err):
                texts.append(f"올린 엑셀을 검증했습니다: {len(up)}행 중 오류 {len(err)}건. 고친 뒤 다시 올려 주세요."); table = err
            else:
                texts.append(f"{r.my_city} 데이터목록 엑셀 {len(up)}행(추가 {new_n} · 수정 {len(up) - new_n})을 검증했고 오류는 없습니다. **반영 실행**을 누르면 병합 → 재분류 → 재진단을 진행합니다.")
                msg["pending_apply"] = {"path": str(tmp), "city": r.my_city}
                table = up[["엑셀행", "관리번호", "데이터명", "개방 여부"]].head(12)
        else:
            texts.append("반영할 데이터목록 엑셀을 아래 입력창의 클립(첨부)으로 올리거나, 위쪽 「데이터 업로드」에서 올려 주세요. 작성 양식도 「데이터 업로드」에서 내려받을 수 있습니다.")
    elif r.tool == "report":
        _st = [x for x in (r.steps or []) if x in ("compare", "discover")]
        if len(_st) == 2 and r.other_city:
            _st = ["discover"]
        for s in _st:
            res = asst.compare(r.my_city, r.other_city) if s == "compare" else asst.discover(r.my_city, r.other_city, r.category)
            texts.append(res["text"]); table = res.get("table", table); nav = res.get("nav", nav)
        if "apply" in (r.steps or []) and not files:
            texts.append("반영할 엑셀은 아래 입력창의 클립으로 첨부해 주세요. 반영이 끝난 뒤 「보고서 만들어줘」라고 하시면 반영 결과로 보고서를 다시 만듭니다. 지금은 현재 결과로 보고서를 만들었습니다.")
        msg["report"] = {"city": r.my_city, "bytes": report_bytes(data, r.my_city)}
        texts.append(f"{r.my_city} 진단 보고서(HTML)를 만들었습니다. 아래 버튼으로 내려받아 브라우저 인쇄 메뉴에서 PDF로 저장할 수 있습니다.")
    else:
        steps = r.steps or [r.tool]
        if "compare" in steps and "discover" in steps and r.other_city:
            steps = [s for s in steps if s != "compare"]
        for s in steps:
            if s == "status": res = asst.status(r.my_city)
            elif s == "evidence": res = asst.evidence(r.my_city, r.category, r.data_name)
            elif s == "compare": res = asst.compare(r.my_city, r.other_city)
            else: res = asst.discover(r.my_city, r.other_city, r.category)
            texts.append(res["text"]); table = res.get("table", table); nav = res.get("nav", nav); follow = res.get("followups", follow)
            if s == "status":                              # 현황 요약에는 분류 지도를 함께 띄운다(12-07)
                msg["map"] = chat_map_svg(asst, r.my_city)
                if forced and msg["map"]:                  # 지도를 달라고 한 요청이면 뒤 화면도 ③ 분류 현황으로
                    nav = {"org": r.my_city, "view2": "우리 시 진단", "diag_sub": "현황"}
            if res.get("await"):
                st.session_state["asst_await"] = res["await"]
        if r.tool in ("compare", "discover") and r.other_city and nav:
            msg["guide"] = cmp_guide(r.my_city, r.other_city)
    text = "\n\n".join(texts)
    msg["polish"] = None
    if polish_on and r.tool in ("status", "evidence") and text and text != ASK_OTHER:
        new, ok, sec = polish(text)
        msg["polish"] = {"ok": ok, "sec": round(sec, 1)}
        if ok:
            msg["raw"] = text; text = new
    msg.update({"text": text, "table": table, "followups": follow, "sec": round(time.time() - t0, 1)})
    if nav:
        st.session_state["pending_nav"] = nav
        msg["nav"] = nav
    return msg


# ---------------------------------------------------------------------------- 도우미 대화 기록(12-03 사용자 지시)
# 질문과 답을 세션 안에 모아 두었다가 도우미 창을 닫을 때 work/도우미_대화기록/ 에 적는다(qa_log.py 참조).
import qa_log  # noqa: E402

QA_LOG_DIR = Path(__import__("os").environ.get("KLID_QA_LOG_DIR") or pl.WORK / "도우미_대화기록")  # 시험 때만 다른 폴더로
QA_SRC = qa_log.SRC
_now = qa_log.now
asst_job = qa_log.job


# 답이 나올 때마다 바로 파일에 적는다(12-03 「각 사용자들이 질문하고 답한 내용이 로컬에 쌓이게」).
# 시험(tests/scenario_catalog.py)은 KLID_QA_LOG_NOW=0 으로 운영 기록 파일을 건드리지 않는다.
QA_SAVE_NOW = __import__("os").environ.get("KLID_QA_LOG_NOW", "1") == "1"


def asst_log(job: dict, msg: dict, org: str) -> None:
    qa_log.add(st.session_state, job, msg, org, TOOL_LABELS, ASK_OTHER, extra=access_guard.access_info() if access_guard is not None else None, llm=LLM_MODEL)
    if QA_SAVE_NOW:
        try:
            asst_log_flush()
        except OSError:
            pass  # 파일에 못 적으면 버퍼에 남아 창을 닫을 때 다시 적는다


def asst_log_flush() -> int:
    return qa_log.flush(st.session_state, QA_LOG_DIR)


def render_assistant(data: dict, org: str) -> None:
    asst = Assistant(data, load_cities75())
    msgs = st.session_state.setdefault("asst_msgs", [])
    with st.container():
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.caption(f"질문하면 정해진 분석 기능(현황·근거·비교·발굴·반영·보고서)을 실행하고 뒤의 대시보드를 해당 화면으로 옮깁니다. 숫자는 기능 결과 그대로이며, 문장 다듬기는 로컬 sLLM({LLM_LABEL})이 합니다. "
                       "질문과 답변은 도우미 개선을 위해 기록 파일로 저장됩니다.")
            # 기본은 끔(12-07): 2.1B · 8B 모두 다듬은 문장이 원문보다 낫지 않고 상태 이름·뜻을 바꿈(review\…\sLLM_크기_검토_v0.1.md). 주소에 ?polish=1 이면 켠 채로 시작
            polish_on = st.toggle("문장 다듬기(sLLM)", value=st.query_params.get("polish", "0") == "1", key="asst_polish")
        box = st.container(height=440)
        with box:
            if not msgs:
                st.info("예시 질문을 누르거나 직접 질문해 보세요. 엑셀을 첨부하면 데이터목록 반영을 도와드립니다.")
            for i, m in enumerate(msgs):
                with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/smart_toy:"):
                    st.markdown(m["text"])
                    if m["role"] == "assistant":
                        if m.get("map"):
                            st.image(m["map"], width="stretch")
                            st.caption("72개 카테고리 분류 지도 · 칸 숫자 = 분류된 데이터 건수(파랑이 진할수록 많음) · 「③ 분류 현황」 화면에서 칸을 누르면 연결된 데이터를 볼 수 있습니다.")
                        if isinstance(m.get("table"), pd.DataFrame) and len(m["table"]):
                            st.dataframe(m["table"], hide_index=True, width="stretch", height=min(36 * (len(m["table"]) + 1), 260))
                        if m.get("guide"):
                            st.info(m["guide"], icon=":material/compare_arrows:")
                        if m.get("report"):
                            st.download_button(":material/download: 진단 보고서(HTML)", m["report"]["bytes"], file_name=f"{m['report']['city']}_진단보고서_{dt.date.today():%Y%m%d}.html", mime="text/html", key=f"rep_{i}")
                        if m.get("pending_apply") and not m.get("applied"):
                            if st.button(":material/sync: 반영 실행", key=f"apply_{i}", type="primary"):
                                m["applied"] = True
                                st.session_state.setdefault("asst_jobs", []).append({"kind": "apply", "path": m["pending_apply"]["path"], "city": m["pending_apply"]["city"], "token": f"apply_{i}_{m['pending_apply']['path']}",
                                                                      "q": "반영 실행", "src": QA_SRC["apply"], "ts": _now()})
                                st.rerun()
                        meta = m.get("route", {})
                        bits = [TOOL_LABELS.get(meta.get("tool"), "범위 밖") if meta.get("tool") else ""]
                        if meta.get("via") == "llm": bits.append("기능 선택: sLLM")
                        if m.get("polish"): bits.append(f"문장 다듬기 {'적용' if m['polish']['ok'] else '미적용(숫자 검증 실패·규칙 문장 사용)'} {m['polish']['sec']}초")
                        if m.get("sec") is not None: bits.append(f"응답 {m['sec']}초")
                        if m.get("nav"): bits.append("화면 이동: " + " · ".join(str(v) for k, v in m["nav"].items() if k in ("view2", "diag_sub", "diag_issue", "cmp_city")))
                        st.caption(" · ".join(b for b in bits if b))
                        for j, fq in enumerate(m.get("followups") or []):
                            if st.button(fq, key=f"fu_{i}_{j}", type="tertiary"):
                                st.session_state.pop("asst_await", None)
                                msgs.append({"role": "user", "text": fq}); st.session_state.setdefault("asst_jobs", []).append(asst_job(fq, None, "followup")); st.rerun()
        with st.container(horizontal=True):
            for j, s in enumerate(SUGGEST):
                if st.button(s, key=f"sg_{j}", type="secondary", width="content"):
                    msgs.append({"role": "user", "text": s})
                    if s in ASK_CITY_CHIPS:  # 비교 대상은 사용자가 정함 → 먼저 기관을 물음
                        st.session_state["asst_await"] = ASK_CITY_CHIPS[s]
                        msgs.append({"role": "assistant", "text": ASK_OTHER, "route": {"tool": ASK_CITY_CHIPS[s]}})
                        asst_log(asst_job(s, None, "suggest"), msgs[-1], org)
                    else:
                        st.session_state.pop("asst_await", None)
                        st.session_state.setdefault("asst_jobs", []).append(asst_job(s, None, "suggest"))
                    st.rerun()
        prompt = st.chat_input("질문하거나 데이터목록 엑셀을 첨부하세요", accept_file=True, file_type=["xlsx"], key="asst_in")
    jobs = st.session_state.setdefault("asst_jobs", [])
    if prompt:
        q = (prompt.text or "").strip() or ("데이터목록 엑셀 반영해줘" if prompt.files else "")
        fpath = None
        if prompt.files:  # 첨부 파일은 받은 즉시 저장(이후 실행에서는 파일 객체가 사라짐)
            f = prompt.files[0]; tmp = pl.WORK / "업로드" / "임시" / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{f.name}"
            tmp.parent.mkdir(parents=True, exist_ok=True); tmp.write_bytes(f.getvalue()); fpath = str(tmp)
        if q:
            msgs.append({"role": "user", "text": q + (f"  (첨부: {Path(fpath).name.split('_', 2)[-1]})" if fpath else "")})
            jobs.append(asst_job(q, fpath, "file" if fpath else "prompt")); st.rerun()
    elif st.query_params.get("ask") and not st.session_state.get("asked_once"):
        st.session_state["asked_once"] = True; q = st.query_params.get("ask")
        msgs.append({"role": "user", "text": q}); jobs.append(asst_job(q, None, "url")); st.rerun()
    if jobs:
        # 대기열 처리: 끝까지 처리된 뒤에만 대기열에서 뺀다(중간에 새 입력으로 실행이 끊겨도 다음 실행에서 이어서 처리)
        job = jobs[0]
        n_before = len(msgs)
        with st.spinner("분석 기능 실행 중…"):
            if job["kind"] == "apply":
                import hashlib
                done = st.session_state.setdefault("asst_done_tokens", set())
                hp = pl.WORK / "반영해시.txt"
                fh = hashlib.sha1(Path(job["path"]).read_bytes()).hexdigest() + "|" + job["city"]
                seen = set(hp.read_text(encoding="utf-8").split()) if hp.exists() else set()
                if fh in seen:
                    done.add(job["token"])
                    msgs.append({"role": "assistant", "text": "이 엑셀은 이미 반영한 파일과 내용이 같아 다시 반영하지 않았습니다. 고친 파일을 올려 주세요.", "route": {"tool": "apply"}})
                if job["token"] not in done:
                    try:
                        res = pl.apply_upload(job["path"], job["city"], lambda n, N: None)
                    except Exception as e:  # 잘못된 엑셀 등
                        res = {"ok": False, "errors": pd.DataFrame([(0, "-", f"반영 중 오류: {e}")], columns=["엑셀행", "열", "내용"])}
                    done.add(job["token"]); st.cache_data.clear()
                    for mm in msgs:  # 같은 시의 남은 「반영 실행」 버튼은 모두 닫음
                        if mm.get("pending_apply") and mm["pending_apply"]["city"] == job["city"]:
                            mm["applied"] = True
                    if res.get("ok"):
                        with hp.open("a", encoding="utf-8") as fw:
                            fw.write(fh + "\n")
                    if res["ok"]:
                        t2 = (f"반영 완료 — 전체 {res['total']:,}건(추가 {len(res['added'])} · 수정 {len(res['updated'])} · 재분류 {len(res['reclassified'])}), 진단 상태가 바뀐 카테고리 {len(res['change'])}개.")
                        msgs.append({"role": "assistant", "text": t2, "table": res["new_links"], "followups": ["우리 시 현황 요약해줘"], "route": {"tool": "apply"}, "nav": {"view2": "우리 시 진단", "diag_sub": "현황"}})
                    else:
                        msgs.append({"role": "assistant", "text": "반영하지 못했습니다.", "table": res["errors"], "route": {"tool": "apply"}})
                    st.session_state["pending_nav"] = {"org": job["city"], "view2": "우리 시 진단", "diag_sub": "현황"} if res.get("ok") else None
            else:
                try:
                    aw = st.session_state.pop("asst_await", None)
                    job["_await"] = aw if aw and not job.get("file") else None
                    if aw and not job.get("file"):
                        msgs.append(awaited_reply(asst, data, aw, job["q"], org, polish_on))
                    else:
                        msgs.append(assistant_reply(asst, data, job["q"], job.get("file"), org, polish_on))
                except Exception as e:
                    # 파일을 올린 경우에만 오류 내용을 보여 준다(서식 문제일 수 있음). 질문만 한 경우 프로그램 내부 오류 문구는 화면에 내지 않고 기록에만 남긴다(12-07).
                    msgs.append({"role": "assistant", "text": f"처리하지 못했습니다: {e}. 양식에 맞는 엑셀(데이터목록 시트)인지 확인해 주세요." if job.get("file") else
                                 "죄송합니다. 도우미 처리 중 오류가 생겨 답하지 못했습니다. 같은 질문을 다시 입력해 주세요. 계속되면 담당자에게 알려 주세요.", "route": {"tool": None, "reason": f"오류: {type(e).__name__}: {e}"}})
        for mm in msgs[n_before:]:  # 이번 질문에 붙은 답을 대화 기록에 모은다(창을 닫을 때 파일로 저장)
            if mm.get("role") == "assistant":
                asst_log(job, mm, org)
        if len(msgs) > 40:  # 오래된 메시지는 정리(보고서 파일·표가 세션에 계속 쌓이지 않게)
            del msgs[: len(msgs) - 40]
        for mm in msgs[:-2]:
            mm.pop("report", None) if mm.get("report") and mm is not msgs[-1] else None
        jobs.pop(0)
        st.rerun()


def _asst_close() -> None:
    st.session_state["asst_open"] = False
    asst_log_flush()  # 도우미를 닫을 때 쌓인 대화 기록을 저장한다(12-03 사용자 지시)


def _asst_open() -> None:
    st.session_state["asst_open"] = True


@st.dialog("대화형 분석 도우미", width="large", icon=":material/smart_toy:", on_dismiss=_asst_close)
def asst_dialog(data: dict, org: str) -> None:
    """버튼으로 여는 팝업. 대화(질문 → 분석 기능 실행)와 데이터 업로드(엑셀 검증 → 반영)를 한 창에서."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        # 팝업을 닫으면 위젯 상태가 지워지므로, 선택값은 별도 키(asst_mode)에 보관해 다시 열 때 기본값으로 씀
        mode = st.segmented_control("도우미 기능", ASST_MODES, default=st.session_state.get("asst_mode", ASST_MODES[0]), key="asst_mode_w",
                                    required=True, label_visibility="collapsed", format_func=lambda v: ASST_MODE_ICONS[v])
        st.session_state["asst_mode"] = mode or ASST_MODES[0]
        st.badge(f"기준 기관 {org}", icon=":material/location_city:", color="blue")
    if st.session_state.get("asst_mode") == "데이터 업로드":
        render_upload_panel("pop", org)
    else:
        render_assistant(data, org)


def render_asst_launcher() -> None:
    st.html("""<style>
    .stMainBlockContainer {padding-bottom: 6rem;}
    .st-key-asst_launcher {position: fixed; right: 1.6rem; bottom: 1.4rem; z-index: 999990; width: auto !important;}
    .st-key-asst_launcher button {height: 3.3rem; padding: 0 1.35rem; border-radius: 999px !important; border: 2px solid #ffffff !important;
        background: #1c589c !important; color: #ffffff !important; box-shadow: 0 6px 20px rgba(5, 43, 87, 0.35) !important;}
    .st-key-asst_launcher button:hover {background: #063a74 !important; transform: translateY(-1px);}
    .st-key-asst_launcher button p {font-size: 15px; font-weight: 700; color: #ffffff;}
    @media (max-width: 700px) {.st-key-asst_launcher {right: 1rem; bottom: 1rem;}}
    </style>""")
    with st.container(key="asst_launcher"):
        st.button("대화형 분석 도우미", key="asst_launcher_btn", type="primary", icon=":material/smart_toy:",
                  help="질문 · 비교 · 보고서 · 데이터 업로드", on_click=_asst_open)


def run_admin(data: dict, summary: dict) -> None:
    """관리자용 주소에서만 여는 모델 검수 화면."""
    org = admin_masthead(data)
    if not org:
        return
    sub = st.session_state.get("_admin_sub_now") or ADMIN_SUBS[0]
    st.caption("관리자용: 분류 근거 검수 · 모델 검증 · 진단 기준(기준값) 변경 시험 · 산출물 점검. 기준값은 KSA·주관기관과 협의해 확정합니다.")
    if sub == "분류 근거 검수":
        render_classification_page(data, org, ALL_ISSUES, 0.0, True)
    elif sub == "모델 검증":
        render_validation_page(data, org)
    elif sub == "진단 기준 시나리오":
        render_scenario_page(data, org)
    else:
        render_check_page(data, summary)
    SCROLL_TOP(data={"page": f"admin-{sub}"}, key="v3_scroll")


try:
    init_state()
    data = load_dashboard_data()
    summary = read_summary()
    if ADMIN_MODE:
        run_admin(data, summary)
        st.stop()
    org = st.session_state.get("org")
    if org != st.session_state.get("_org_prev"):  # 기관이 바뀌면 고른 카테고리·비교 대상은 초기화
        for k in ("sel", "cmp_city"):
            st.session_state.pop(k, None)
        st.session_state["_org_prev"] = org
    has = bool(org) and org in known_orgs(data)
    n_org = int(data["inventory"]["city"].eq(org).sum()) if has else 0  # type: ignore[index]
    if st.session_state.pop("_org_just_set", False) and has:  # 결과가 있는 기관명을 입력하면 바로 ③으로
        st.session_state["page"] = "분류 현황"
    v3_masthead(org, n_org)
    page, admin = v3_nav(has)
    show_asst = has and not (CAPTURE_MODE and st.query_params.get("panel") == "0")
    with st.container():
        if page == "입력" or not has:
            page_input(data, org, has, n_org)
        elif page == "분류 현황":
            page_classify(data, org)
        elif page == "공백 진단":
            page_gap(data, org)
        else:
            page_compare(org)
        if has and not admin and page in VIEW_PAGES:
            v3_footer(page)
    SCROLL_TOP(data={"page": "admin" if admin else page}, key="v3_scroll")
    if show_asst:
        render_asst_launcher()
        if st.session_state.get("asst_open"):
            asst_dialog(data, org)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(f"현재 앱은 `{DATA_DIR}`의 POC 산출물을 읽습니다.")
except Exception as exc:
    st.exception(exc)
