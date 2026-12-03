"""자치시 비교 화면 — 시 75곳 실제 메타정보(공공데이터포털·KOSIS·경기데이터드림) [잠정] 72개 카테고리 분류 결과.

데이터: city_compare_data/ (poc/mapping_v2 src/13_city_model_versions.mjs → src/14_export_dashboard.mjs)
  - items.csv : 데이터 1건 단위 분류 결과(시, 출처, 데이터명, 이름키, 이름중복제거후_포함, 연결칸 …)
  - cells.csv : 72개 카테고리(목표·이슈·KSA 지표 보유·예시 지표)
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from analysis import heat_cell
from category_map import full_map_svg

DATA = Path(__file__).resolve().parent / "city_compare_data"


@st.cache_data(show_spinner="기관별 분류 결과를 불러오는 중…")
def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    items = pd.read_csv(DATA / "items.csv", encoding="utf-8-sig", dtype=str).fillna("")
    cells = pd.read_csv(DATA / "cells.csv", encoding="utf-8-sig", dtype=str).fillna("")
    cells["table"] = cells["table"].astype(int)
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    return items, cells, meta


@st.cache_data
def long_links(items: pd.DataFrame) -> pd.DataFrame:
    """데이터 1건 × 연결 칸 1개 = 1행."""
    df = items[["시", "소속광역", "출처", "데이터명", "이름키", "이름중복제거후_포함", "연결칸"]].copy()
    df["칸"] = df["연결칸"].str.split()
    df = df.explode("칸").dropna(subset=["칸"])
    return df[df["칸"] != ""].drop(columns=["연결칸"])


def cell_matrix(links: pd.DataFrame, cells: pd.DataFrame, city: str) -> pd.DataFrame:
    cnt = links[links["시"] == city].groupby("칸").size()
    m = cells.copy()
    m["건수"] = m["code"].map(cnt).fillna(0).astype(int)
    return m


cells_issue_order: list[str] = []


# ---------------------------------------------------------------------------- ⑤ 기관 비교(단순 구성)
def _map_img(m: pd.DataFrame, city: str) -> str:
    cnt = {(r.goal, r.issue): int(r.건수) for r in m.itertuples()}
    svg = full_map_svg({key: heat_cell(n, 1) for key, n in cnt.items()})
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="{city} 72개 카테고리 분류 지도" style="display:block; width:100%; height:auto;" src="data:image/svg+xml;base64,{b64}" />'


def _compare_body(items: pd.DataFrame, links: pd.DataFrame, cells: pd.DataFrame, my: str, cmp: str) -> None:
    a = cell_matrix(links, cells, my).set_index("code")
    b = cell_matrix(links, cells, cmp).set_index("code")
    na, nb = int((items["시"] == my).sum()), int((items["시"] == cmp).sum())

    # 답부터: 비교 대상이 더 많이 가진 카테고리와, 그 카테고리에서 우리 기관에 같은 이름이 없는 데이터명
    diff = cells.set_index("code")[["goal", "issue"]].copy()
    diff["우리"], diff["비교"] = a["건수"], b["건수"]
    diff["차이"] = diff["우리"] - diff["비교"]
    cand = diff[diff["비교"] > diff["우리"]].sort_values(["우리", "차이"]).copy()  # 우리 기관 0건 먼저, 그다음 차이 큰 순
    mine = set(items[items["시"] == my]["이름키"])
    pool = links[(links["시"] == cmp) & (~links["이름키"].isin(mine))]

    def names(code: str, k: int = 4) -> str:
        part = pool[pool["칸"] == code].drop_duplicates("이름키").head(k)
        return " · ".join(part["데이터명"]) if len(part) else "-"

    top = cand.reset_index()
    top["없는 데이터"] = [names(c) for c in top["code"]]
    top = top[top["없는 데이터"] != "-"].head(12)
    with st.container(border=True):
        st.markdown(f"**{cmp}에는 있고 {my}에는 없는 데이터명** · {cmp} 쪽이 더 많은 카테고리 {len(cand)}개")
        if top.empty:
            st.info(f"{cmp} 쪽이 {my}보다 더 많은 카테고리가 없습니다.")
        else:
            view = top[["goal", "issue", "우리", "비교", "없는 데이터"]].copy()
            view.columns = ["목표", "이슈", f"{my} 건수", f"{cmp} 건수", f"{cmp} 데이터명(이름 기준 · 실제 보유 여부는 부서 확인)"]
            st.dataframe(view, hide_index=True, width="stretch",
                         column_config={"목표": st.column_config.TextColumn(width="small"), "이슈": st.column_config.TextColumn(width="small"),
                                        view.columns[2]: st.column_config.NumberColumn(width="small"), view.columns[3]: st.column_config.NumberColumn(width="small"),
                                        view.columns[-1]: st.column_config.TextColumn(width="large")})
            st.caption(f"{my} 건수가 0인 카테고리를 먼저, 그다음 건수 차이가 큰 순서입니다(최대 12개). 데이터명이 같은지로만 견주며 데이터 값은 보지 않습니다. "
                       "분류는 검수 전 시험 결과입니다.")

    with st.container(border=True):
        st.markdown("**72개 카테고리 분류 지도 비교** · 칸 숫자 = 그 카테고리에 분류된 데이터 건수")
        col_a, col_b = st.columns(2)
        for col, city, m, n, tag in ((col_a, my, a, na, "우리 기관"), (col_b, cmp, b, nb, "비교 대상")):
            with col:
                st.markdown(f"**{tag} · {city}** :gray[· 데이터목록 {n:,}건 · 데이터가 있는 카테고리 {int((m['건수'] > 0).sum())} / 72]")
                st.html(_map_img(m, city))
        st.caption("색이 진할수록 많음(30건 이상 · 15–29건 · 1–14건 · 연결 없음)")


def render_compare_page(org: str) -> None:
    """우리 기관(입력한 기관) ↔ 비교 대상 기관. 주관기관 4개 시는 기본 제공, 그 밖의 기관은 그 기관의 데이터목록을 올려야 비교한다."""
    global cells_issue_order
    import pipeline as pl
    from upload_page import render_upload_panel
    items, cells, _ = load()
    cells_issue_order = cells.sort_values("table")["issue"].drop_duplicates().tolist()
    links = long_links(items)
    have = set(items["시"])
    uploaded = sorted(set(items.loc[items["소속광역"].eq(pl.ORG_REGION), "시"]) - set(pl.CITIES))
    rest = [c for c in [c for c in pl.CITIES if c in have] + uploaded if c != org]

    st.subheader(f"{org} 기관 비교")
    st.caption("유사 지방정부 비교: 비교 대상 기관에는 있고 우리 기관에는 없는 데이터를 찾고, 두 기관의 72개 카테고리 분류 결과를 나란히 봅니다.")
    if st.session_state.get("cmp_city") not in rest:
        st.session_state.pop("cmp_city", None)
    c1, c2 = st.columns([1, 1.6], vertical_alignment="bottom")
    cmp = c1.selectbox("비교 대상 기관", rest, key="cmp_city") if rest else None
    with c2.expander(":material/add_circle: 목록에 없는 기관과 비교하려면 — 기관명 입력 → 그 기관의 데이터목록 올리기"):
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
    if org not in have:
        st.info("우리 기관의 분류 결과가 없습니다. 위 「데이터목록 올리기」에서 목록을 올려 주세요.")
        return
    if not cmp:
        st.info("비교할 기관이 없습니다. 위에서 비교 대상 기관의 데이터목록을 올려 주세요.")
        return
    _compare_body(items, links, cells, org, cmp)
