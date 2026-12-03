"""v4.2 분류·진단을 한 기관 단위로 실행한다(목록 올리기 반영용).

scripts/run_v4.py 의 기관별 처리와 같은 순서·같은 설정이다.
전처리(prep_v4) → 이슈·목표 분류(cls_v4.classify_city) → 필요 데이터 보유 판정(cls_v4.judge_needs)
→ ④가 KSA 지표명으로 근거 삼은 데이터를 ③에도 「KSA 지표」 연결로 추가 → 화면용 관리목록(분류되지 않은 사유 포함).
기준 파일은 앱 폴더의 v4_ref/(배포 패키지) 또는 재설계 폴더의 design/ 에서 읽는다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

import cls_v4 as cv
import pipeline as pl
import prep_v4 as pv

APP = Path(__file__).resolve().parent
REF_DIR = APP / "v4_ref" if (APP / "v4_ref").exists() else APP.parent / "design"
PARAMS = json.loads((REF_DIR / "v4.2_설정.json").read_text(encoding="utf-8"))
_cache: dict = {}


def _setup() -> dict:
    if _cache:
        return _cache
    ref = pl.load_ref()
    for k in list(ref["ind"]):
        ref["ind"][k] = [n for n in ref["ind"][k] if not n["nm"].startswith("합계")]
    kwtab = cv.load_kwtab(REF_DIR / f"지표핵심어_{PARAMS.get('KW', 'v0.5')}.tsv")
    cv.load_goal_cues(REF_DIR / "목표단서어_v0.1.tsv")
    cv.load_producer(REF_DIR / "지표_생산기관_v0.1.tsv")
    cv.POOL_MODE[0] = PARAMS.get("POOL", "row")
    lex = cv.load_lexicon(REF_DIR, ref, kwtab, use_dict=PARAMS.get("USE_DICT", False), ver=PARAMS.get("LEX", "v0.2"))
    d = pd.read_csv(pl.REF / "dict_v02.tsv", sep="\t", dtype=str).fillna("")
    broad = {pv.sq(t) for t in d.loc[d["v02조치"].str.startswith("삭제"), "용어"]} | {
        pv.sq(x) for x in "관리 정보 서비스 현황 데이터 공공 공공데이터 행정 시설 사업 운영 기타 목록 통계 정책 지역 도시".split()}
    _cache.update(ref=ref, kwtab=kwtab, lex=lex, broad=broad)
    return _cache


def build_city_v4(city: str, df: pd.DataFrame, emb, progress=None) -> dict:
    """pipeline.write_outputs 가 받는 형태(inventory·pairs·needs·diagnosis·links)로 돌려준다."""
    c = _setup()
    cv.load_confirm(pl.WORK / "v4" / "보유확인_입력.csv")  # 담당자 「보유 확인」 입력은 매번 새로 읽는다
    if progress:
        progress(0, len(df))
    P = pv.prep_frame(df, c["broad"]).reset_index(drop=True)
    r = cv.classify_city(P, c["ref"], c["lex"], c["kwtab"], emb, PARAMS)
    pr = r["pairs"]; pr.insert(1, "city", city)
    nd, dg = cv.judge_needs(city, P, r, c["ref"], c["kwtab"], emb)
    nm2id = dict(zip(P["데이터명"], P["관리번호"])); code_of = {(x["goal"], x["issue"]): x["code"] for x in c["ref"]["cells"]}
    have = set(zip(pr.data_id, pr.category)); extra = []
    ids = list(P["관리번호"])
    for x in nd[nd.held_basis.str.startswith("KSA 지표")].itertuples():
        did = nm2id.get(x.best_match)
        if did and (did, x.category) not in have:
            have.add((did, x.category))
            extra.append({"city": city, "data_id": did, "goal": x.goal, "issue": x.issue, "category": x.category, "similarity": 0.0, "linked": 1, "result": "연결",
                          "evidence_level": "지표", "evidence": f"KSA 지표 「{x.need_name}」 근거 데이터", "dict_match": x.held_basis, "goal_basis": "KSA 지표 배치"})
            r["links"][ids.index(did)].append(code_of[(x.goal, x.issue)])
    if extra:
        pr = pd.concat([pr, pd.DataFrame(extra)], ignore_index=True)
        cells = set(pr.category)
        dg.loc[dg.category.isin(cells), "linked_count"] = dg.loc[dg.category.isin(cells), "category"].map(pr.groupby("category").size())
    inv = []
    for _, x in df.iterrows():
        src = x["출처"] if x["개방 여부"] == "개방" else "내부"; fmt = x["자료형식"] or "기타"; cyc = pl.CYCLE_FORM.get(x["갱신주기"], "미기재")
        fill = sum(bool(v) for v in [x["설명"], x["키워드"], x["항목명"], cyc != "미기재", x["관리부서"]]) / 5
        inv.append({"data_id": x["관리번호"], "city": city, "dept": x["관리부서"] or f"미기재({src})", "domain": pl.domain_of(f"{x['분야 분류']} {x['데이터명']}"), "name": x["데이터명"],
                    "overview": x["설명"][:300], "items": x["항목명"][:300], "form": fmt, "update_cycle": cyc, "spatial_unit": x["공간단위"] or pl.spatial_of(f"{x['항목명']} {x['데이터명']}"),
                    "source": src, "required_ok": int(bool(x["설명"] and (x["키워드"] or x["항목명"]))), "cycle_ok": int(cyc != "미기재"),
                    "machine_ok": int(bool(re.search(r"CSV|JSON|XML|XLSX|API|DB|통계표", fmt))), "hold": 0, "meta_fill_ratio": round(fill, 1)})
    inv = pd.DataFrame(inv)
    inv["unclassified_reason"] = inv.data_id.map(dict(r["unclassified"])).fillna("")
    inv.loc[inv.data_id.isin(set(pr.data_id)), "unclassified_reason"] = ""
    if progress:
        progress(len(df), len(df))
    return {"inventory": inv, "pairs": pr, "needs": nd, "diagnosis": dg, "links": r["links"]}
