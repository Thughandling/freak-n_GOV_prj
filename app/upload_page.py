"""데이터 업로드·반영 화면 — 기관 데이터목록 엑셀을 올리면 검증 → 병합 → 재분류(변경 행만) → 재진단 → 화면 갱신."""
from __future__ import annotations

import datetime as dt
import io
from pathlib import Path

import pandas as pd
import streamlit as st

import pipeline as pl


def _history() -> None:
    p = pl.WORK / "반영이력.csv"
    if p.exists():
        with st.expander("반영 이력"):
            st.dataframe(pd.read_csv(p, encoding="utf-8-sig").iloc[::-1], hide_index=True, width="stretch")


SAMPLE_DIR = pl.WORK / "시험" / "샘플"


def _read_csv_form(raw: bytes) -> pd.DataFrame:
    """CSV 표준서식(첫 줄 = 항목명)을 엑셀 서식과 같은 열로 읽는다."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV 문자 인코딩을 읽을 수 없습니다.")
    df.columns = [str(c).strip() for c in df.columns]
    if "데이터명" not in df.columns:
        raise ValueError("표준서식 항목명이 없습니다.")
    df = df.reindex(columns=pl.FORM_COLS, fill_value="").fillna("")
    df = df.apply(lambda col: col.astype(str).str.strip())
    return df[df.apply(lambda r: any(r), axis=1)].reset_index(drop=True)


def render_upload_panel(kp: str, org: str | None, nav_after: dict | None = None) -> None:
    """데이터목록 올리기(첫 화면·기관 비교·도우미 팝업 공용): 입력한 기관명으로 검증 → 분류 → 진단. 끝나면 nav_after 화면으로 간다."""
    import hashlib
    if not org:
        st.caption("기관명을 먼저 입력해 주세요.")
        return
    city = org
    nav_after = nav_after or {"org": city, "page": "분류 현황"}
    st.caption(f"표준서식에 맞춘 파일을 올리면 「{city}」 목록으로 검증 → 분류 → 진단까지 진행합니다. 데이터 값은 올리지 않습니다. 파일 이름은 「기관명_데이터목록」을 권장합니다.")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button(":material/description: 표준서식(엑셀)", (pl.REF / "데이터목록_양식.xlsx").read_bytes(), file_name="기관명_데이터목록.xlsx", key=f"{kp}_dl_form")
        st.download_button(":material/description: 표준서식(CSV)", (",".join(pl.FORM_COLS) + "\r\n").encode("utf-8-sig"), file_name="기관명_데이터목록.csv", mime="text/csv", key=f"{kp}_dl_csv")
        with st.popover(":material/folder_zip: 샘플 예시(가상 10건)"):
            st.caption("주관기관별 가상 예시입니다. 그대로 올려 흐름을 시험해 볼 수 있습니다.")
            for name in pl.CITIES:
                sample = SAMPLE_DIR / f"{name}_데이터목록.xlsx"
                if sample.exists():
                    st.download_button(sample.name, sample.read_bytes(), file_name=sample.name, key=f"{kp}_dl_sample_{name}", width="stretch")
    with st.container(key=f"{kp}_uploader"):
        f = st.file_uploader("데이터목록 파일(엑셀 .xlsx 또는 .csv)", type=["xlsx", "csv"], key=f"{kp}_file_{city}")
    if f is None:
        _history(); return
    raw = f.getvalue(); digest = hashlib.sha1(raw).hexdigest()
    org_tag = hashlib.sha1(city.encode("utf-8")).hexdigest()[:6]
    tmp = pl.WORK / "업로드" / "임시" / f"{digest[:12]}_{org_tag}_{Path(f.name).stem}.xlsx"  # 같은 파일·같은 기관은 한 번만 저장
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not tmp.exists():
            up0 = _read_csv_form(raw) if f.name.lower().endswith(".csv") else pl.read_form(io.BytesIO(raw)).drop(columns=["엑셀행"])
            up0["기관명"] = city  # 기관은 사용자가 입력한 기관명으로 정한다(목록 안의 기관명 칸은 비어 있어도 됨)
            pl.write_form(up0, tmp)
        up = pl.read_form(tmp)
    except Exception:
        st.error("표준서식과 다른 파일입니다. [표준서식]을 내려받아 엑셀은 「데이터목록」 시트 4행부터, CSV는 첫 줄 항목명 아래부터 입력해 주세요.")
        return
    err = pl.validate(up, city)
    new_n = int((up["관리번호"] == "").sum()) if len(up) else 0
    key = digest + "|" + city
    hp = pl.WORK / "반영해시.txt"
    seen = set(hp.read_text(encoding="utf-8").split()) if hp.exists() else set()
    last = st.session_state.get(f"{kp}_result")
    just_done = bool(last) and last[2] == key

    if len(up) == 0:
        st.error("입력된 행이 없습니다. 표준서식에 데이터목록을 적어 올려 주세요.")
    elif len(err):
        st.error(f"검증: 올린 행 {len(up):,}건 중 오류 {len(err):,}건 — 오류가 있는 행을 고친 뒤 다시 올려 주세요.")
        st.dataframe(err, hide_index=True, width="stretch")
    elif just_done:
        pass
    elif key in seen:
        st.info("이미 반영한 파일과 내용이 같아 다시 반영하지 않습니다. 고친 파일을 올리거나 반영된 결과를 봅니다.")
        if st.button(f":material/visibility: {city} 결과 보기", key=f"{kp}_view"):
            st.session_state["pending_nav"] = dict(nav_after)
            st.rerun()
    else:
        st.success(f"검증 통과: 올린 행 {len(up):,}건(추가 {new_n:,} · 수정 {len(up) - new_n:,}) · 오류 0건")
    if len(up):
        with st.expander(f"올린 목록 미리보기({len(up):,}건)"):
            st.dataframe(up[["엑셀행", "관리번호", "데이터명", "키워드", "항목명", "개방 여부", "관리부서"]], hide_index=True, width="stretch", height=min(36 * (len(up) + 1) + 3, 250))
    run = st.button(":material/play_arrow: 분류·진단 실행", type="primary", disabled=bool(len(err)) or len(up) == 0 or key in seen, key=f"{kp}_run")
    if run:
        bar = st.progress(0.0, text="분류 준비")
        with st.spinner("목록 병합 → 분류 → 진단 중…"):
            try:
                res = pl.apply_upload(tmp, city, lambda n, N: bar.progress(min(n / max(N, 1), 1.0), text=f"분류 {n}/{N}"))
            except Exception as e:  # 잘못된 엑셀 등
                res = {"ok": False, "errors": pd.DataFrame([(0, "-", f"반영 중 오류: {e}")], columns=["엑셀행", "열", "내용"])}
        bar.empty()
        st.cache_data.clear()
        if res.get("ok"):
            with hp.open("a", encoding="utf-8") as fw:
                fw.write(key + "\n")
            st.session_state["pending_nav"] = dict(nav_after)
        st.session_state[f"{kp}_result"] = (city, res, key)
        st.rerun()  # 뒤의 화면도 반영 후 값으로 다시 그림
    if just_done:
        res = last[1]
        if not res["ok"]:
            st.error("반영하지 못했습니다."); st.dataframe(res["errors"], hide_index=True, width="stretch")
        else:
            st.success(f"반영 완료 — {city} 전체 {res['total']:,}건(추가 {len(res['added'])} · 수정 {len(res['updated'])}) · 진단 상태가 바뀐 카테고리 {len(res['change'])}개. 아래 화면에 반영되었습니다.")
            with st.expander("반영 결과 상세(추가·변경 행의 분류 결과 · 진단 상태 변화)"):
                st.dataframe(res["new_links"], hide_index=True, width="stretch")
                if len(res["change"]):
                    st.dataframe(res["change"], hide_index=True, width="stretch")
                else:
                    st.caption("충족 · 보강 필요 · 확보 검토 상태가 바뀐 카테고리는 없습니다(연결 건수만 늘어남).")
    _history()
