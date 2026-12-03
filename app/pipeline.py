"""기관 데이터목록 엑셀 업로드 → 검증 → 병합 → 재분류(변경 행만) → 재진단 → 화면 데이터 갱신.

분류 규칙은 poc/mapping_v2(02·13·15)와 같다: SBERT 다국어(로컬 Ollama 임베딩) 코사인 + 용어 사전 가점, 정답셋 v0.1 보정 매개변수 [잠정].
사용:
  python pipeline.py --init                 # 기초목록(개방 메타정보)으로 4개 시 기관 엑셀·모델 입력·화면 데이터를 처음 만든다
  python pipeline.py --apply <엑셀> [--city 구리시]
  python pipeline.py --apply-folder         # work/업로드/ 의 엑셀을 모두 반영하고 work/업로드/반영완료/ 로 옮긴다
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP / "vendor"))
import openpyxl  # noqa: E402  (vendor 폴더, 오프라인 반입)

REF = APP / "pipeline_ref"
WORK = APP.parent / "work"
OUT = APP.parent / "output" / "지속가능발전_데이터분류진단_실데이터_4개시_v0.1"
CC = APP / "city_compare_data"
OLLAMA = __import__("os").environ.get("KLID_OLLAMA_URL", "http://127.0.0.1:11434")  # 배포 패키지는 내장 Ollama(11435)를 가리킴
EMBED_MODEL = "paraphrase-multilingual:latest"
NEED_TAU = 0.60
CITIES = {"구리시": ("G", "경기도"), "양산시": ("Y", "경상남도"), "보령시": ("B", "충청남도"), "순천시": ("S", "전남광주통합특별시")}
ORG_REGION = "기관 등록"  # 4개 주관기관이 아닌, 사용자가 기관명을 입력해 목록을 올린 기관


def org_prefix(city: str) -> str:
    """관리번호 앞자리. 주관기관은 고정 문자, 그 밖의 기관은 기관명에서 만든 짧은 부호(기관 간 번호 충돌 방지)."""
    if city in CITIES:
        return CITIES[city][0]
    return "X" + hashlib.sha1(city.encode("utf-8")).hexdigest()[:5].upper()
FORM_COLS = ["관리번호", "기관명", "데이터명", "설명", "키워드", "항목명", "분야 분류", "개방 여부", "출처", "관리부서", "갱신주기", "공간단위", "자료형식", "원문링크", "비고"]
CLASS_COLS = ["데이터명", "설명", "키워드", "항목명", "분야 분류"]
REQUIRED = ["기관명", "데이터명", "설명", "키워드", "항목명", "개방 여부"]
CODES = {
    "개방 여부": ["개방", "내부(미개방)"],
    "출처": ["공공데이터포털", "KOSIS", "시·도 개방포털", "기관 누리집", "내부 시스템", "기타"],
    "갱신주기": ["실시간", "일", "주", "월", "분기", "반기", "연", "수시", "비정기", "미정"],
    "공간단위": ["시", "읍면동", "좌표(주소)", "시설 단위", "기타", "해당 없음"],
    "자료형식": ["CSV", "XLSX", "JSON", "XML", "API", "DB", "HWP", "PDF", "기타"],
}


def clean(s) -> str:
    return re.sub(r"\s+", " ", "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)).strip()


# ───────────────────────── 기준 자료 ─────────────────────────
def load_ref() -> dict:
    iso = json.loads((REF / "iso37101_src.json").read_text(encoding="utf-8"))
    cells = []
    for is_ in iso["issues"]:
        for g in iso["goals"]:
            q_ko = is_["q"][g["key"]][1]
            cells.append({"code": f"{g['key']}{is_['table']}", "goal": g["ko"], "issue": is_["ko"], "question_ko": q_ko,
                          "statement": f"{is_['ko']}({is_['desc_ko']}) 영역에서 {g['ko']}({g['def_ko']})을 보여 주는 데이터. {q_ko}"})
    params = json.loads((REF / "params_sbert.json").read_text(encoding="utf-8"))
    # 용어 사전 v0.2(2026-12-01): 뜻이 넓은 용어 삭제, 다른 낱말 일부로 일치하는 경우(시의원의 「의원」 등)는 제외 문맥으로 막는다
    dct = pd.read_csv(REF / "dict_v02.tsv", sep="\t", dtype=str).fillna("")
    entries = [{"term": r["용어"], "key": squash(r["용어"]), "cells": r["칸"].split(" "), "excl": [squash(x) for x in r["제외문맥"].split(",") if x.strip()]}
               for _, r in dct.iterrows() if r["칸"].strip() and not r["v02조치"].startswith("삭제")]
    entries.sort(key=lambda d: -len(d["key"]))
    syn = []
    for line in (REF / "동의어_seed.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            rep, vars_, *_ = line.split("\t")
            syn.append((rep, [v.strip() for v in vars_.split(",")]))
    # KSA K-CSI 지표 → 칸별 필요 데이터
    GK = {"매력": "A", "회복력": "R", "사회적 통합": "SC", "복지": "WB", "책임 있는 자원 사용": "RRU", "환경 보전 및 개선": "E"}
    IK = [("거버넌스", 2), ("교육", 3), ("혁신", 4), ("건강", 5), ("문화", 6), ("공생", 7), ("생산과 소비", 8), ("생활 및 근로", 9), ("안전", 10), ("인프라", 11), ("이동성", 12), ("다양성", 13)]
    ind: dict[str, list] = {}
    for line in (REF / "KSA_KCSI_매트릭스_지표_추출.tsv").read_text(encoding="utf-8-sig").splitlines()[1:]:
        if not line.strip():
            continue
        is_, g, x = line.split("\t")
        code = GK[g] + str(next(n for k, n in IK if k in is_))
        nm = re.sub(r"^[\d.]+\s*", "", x)
        nm = re.sub(r"_(시군구|시도)?_?(핵심|보조|프로파일)?\s*$", "", nm)  # 「_시군구_프로파일」 꼬리표도 지운다(12-01 수정)
        nm = re.sub(r"_(시군구|시도)$", "", nm).strip()
        arr = ind.setdefault(code, [])
        if not any(y["nm"] == nm for y in arr):
            arr.append({"nm": nm, "core": "핵심" in x})
    peer = {r["code"]: r["rate"] for r in json.loads((REF / "72칸_시보유현황.json").read_text(encoding="utf-8"))}
    return {"cells": cells, "params": params, "dict": entries, "syn": syn, "ind": ind, "peer": peer}


def squash(s: str) -> str:
    return re.sub(r"\s+", "", str(s))


TAIL = re.compile(r"(현황|목록|정보|자료|대장|통계|내역|데이터|집계)$")


def normalize(text: str, syn) -> str:
    """mapping_v2 textnorm.mjs와 같은 규칙(JS 단어 경계 = ASCII 기준)."""
    s = str(text).strip()
    s = re.sub(r"\(([^)]*)\)", r" \1 ", s)
    s = re.sub(r"\b(19|20)\d{2}(년|년도)?\b", " ", s, flags=re.ASCII)
    s = re.sub(r"\s+", " ", s.replace("_", " ")).strip()
    words = []
    for w in s.split(" "):
        m = TAIL.search(w)
        if m and len(w) > len(m.group(1)) + 1:
            w = w[: -len(m.group(1))]
        words.append(w)
    words = [w for w in words if not (TAIL.search(w) and TAIL.search(w).group(0) == w)]
    s = " ".join(words)
    for rep, vars_ in syn:
        for v in vars_:
            if v and v in s:
                s = s.replace(v, rep)
    return s


def dict_match(text: str, ref: dict) -> dict[str, list[str]]:
    s = squash(normalize(text, ref["syn"]))
    out: dict[str, list[str]] = {}
    for d in ref["dict"]:
        t = s
        for x in d.get("excl", []):
            t = t.replace(x, "|")
        if d["key"] in t:
            for c in d["cells"]:
                out.setdefault(c, []).append(d["term"])
    return out


# ───────────────────────── 임베딩(로컬 Ollama, 외부 전송 없음) + 캐시 ─────────────────────────
class Embedder:
    def __init__(self) -> None:
        self.path = WORK / "모델입력" / "임베딩캐시.parquet"
        self.cache: dict[str, np.ndarray] = {}
        if self.path.exists():
            t = pd.read_parquet(self.path)
            self.cache = {k: np.asarray(v, dtype=np.float32) for k, v in zip(t["key"], t["vec"])}
        self.dirty = False

    @staticmethod
    def key(s: str) -> str:
        return hashlib.sha1(s.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str], progress=None) -> np.ndarray:
        miss = list(dict.fromkeys(t for t in texts if self.key(t) not in self.cache))
        for i in range(0, len(miss), 64):
            part = miss[i: i + 64]
            req = urllib.request.Request(f"{OLLAMA}/api/embed", data=json.dumps({"model": EMBED_MODEL, "input": part}).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                vecs = json.loads(r.read().decode("utf-8"))["embeddings"]
            for t, v in zip(part, vecs):
                a = np.asarray(v, dtype=np.float32)
                self.cache[self.key(t)] = a / (np.linalg.norm(a) or 1.0)
            self.dirty = True
            if progress:
                progress(min(i + 64, len(miss)), len(miss))
        return np.vstack([self.cache[self.key(t)] for t in texts]) if texts else np.zeros((0, 768), dtype=np.float32)

    def save(self) -> None:
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"key": list(self.cache), "vec": [v.tolist() for v in self.cache.values()]}).to_parquet(self.path, index=False)
            self.dirty = False


# ───────────────────────── 기관 엑셀(사용자 확인용 원본) ─────────────────────────
def master_path(city: str) -> Path:
    return WORK / "기관데이터목록" / f"{city}_데이터목록.xlsx"


def read_form(path: Path | str) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb["데이터목록"]
    rows = []
    for r in ws.iter_rows(min_row=4, max_col=len(FORM_COLS), values_only=True):
        vals = [clean(v) for v in r]
        if any(vals):
            rows.append(vals)
    wb.close()
    df = pd.DataFrame(rows, columns=FORM_COLS) if rows else pd.DataFrame(columns=FORM_COLS)
    df.insert(0, "엑셀행", range(4, 4 + len(df)))
    return df


def write_form(df: pd.DataFrame, path: Path) -> None:
    wb = openpyxl.load_workbook(REF / "데이터목록_양식.xlsx")
    ws = wb["데이터목록"]
    for i, row in enumerate(df[FORM_COLS].itertuples(index=False), start=4):
        for j, v in enumerate(row, start=1):
            ws.cell(row=i, column=j, value=v if v != "" else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def validate(df: pd.DataFrame, city: str) -> pd.DataFrame:
    errs = []
    for _, r in df.iterrows():
        for c in REQUIRED:
            if not r[c]:
                errs.append((r["엑셀행"], c, "필수 항목이 비어 있습니다."))
        if r["기관명"] and r["기관명"] != city:
            errs.append((r["엑셀행"], "기관명", f"입력한 기관명({city})과 다릅니다."))
        for c, vals in CODES.items():
            if r[c] and r[c] not in vals:
                errs.append((r["엑셀행"], c, f"코드표 값이 아닙니다: {r[c]}"))
    return pd.DataFrame(errs, columns=["엑셀행", "열", "내용"])


# ───────────────────────── 분류·진단 ─────────────────────────
DOM = [("인구·가구", r"인구|가구|세대|주민등록|출생|사망|혼인|전입|전출"), ("복지·돌봄", r"복지|사회보장|노인|경로|장애|아동|청소년|여성|가족|보육|어린이집|돌봄|기초생활"),
       ("보건·의료", r"보건|의료|건강|병원|의원|약국|감염|질병|식품|위생"), ("안전", r"안전|재난|소방|범죄|치안|방재|재해|사고|CCTV|민방위"),
       ("교통·이동", r"교통|도로|주차|버스|철도|자전거|택시|정류장|차량|자동차"), ("환경·자원", r"환경|기후|에너지|폐기물|쓰레기|수도|하수|상수|대기|산림|녹지|공원|생태|농업|농림|축산|어업|수산|전기|가스|탄소"),
       ("교육·문화", r"교육|문화|관광|체육|도서관|학교|학원|예술|축제|문화재|평생학습")]
CYCLE_FORM = {"실시간": "수시", "일": "수시", "주": "수시", "수시": "수시", "월": "월", "분기": "분기", "반기": "반기", "연": "연"}


def domain_of(t: str) -> str:
    return next((d for d, p in DOM if re.search(p, t)), "기타")


def spatial_of(t: str) -> str:
    if re.search(r"읍면동|읍·면·동|행정동|법정동|동별|읍면별", t): return "읍면동"
    if re.search(r"주소|위도|경도|좌표|소재지", t): return "좌표(주소)"
    if re.search(r"시설|기관명|명칭", t): return "시설 단위"
    if re.search(r"시군|시도|시별|전체", t): return "시"
    return "미기재"


def model_text(r: pd.Series) -> tuple[str, str]:
    """분류 입력 문장(02·13과 같은 규칙). KOSIS는 통계표명+항목+분야, 그 밖은 데이터명+키워드+설명 앞 200자."""
    if r["출처"] == "KOSIS":
        ov = " ".join(x for x in [r["항목명"].replace(", ", " ")[:250], r["분야 분류"]] if x)
        return (f"{r['데이터명']} {ov}".strip(), "B")
    ov = " ".join(x for x in [r["키워드"], r["설명"][:200]] if x.strip())
    return ((f"{r['데이터명']} {ov}" if ov else r["데이터명"]), "B" if ov else "A")


def class_hash(r: pd.Series) -> str:
    return hashlib.sha1("|".join(r[c] for c in CLASS_COLS).encode("utf-8")).hexdigest()[:16]


def build_city(city: str, df: pd.DataFrame, ref: dict, emb: Embedder, progress=None) -> dict:
    """한 시의 전체 목록(df, 양식 열)으로 화면 데이터(관리목록·판정·필요데이터·진단·요약·자치시 비교)를 다시 만든다."""
    cells = ref["cells"]
    texts_cond = [model_text(r) for _, r in df.iterrows()]
    texts = [t for t, _ in texts_cond]
    dv = emb.embed([c["statement"] for c in cells])
    qv = emb.embed(texts, progress)
    inv, pairs, links = [], [], []
    for k, (_, r) in enumerate(df.iterrows()):
        text, cond = texts_cond[k]
        prm = ref["params"][cond]
        dm = dict_match(text, ref)
        cos = dv @ qv[k]
        order = np.argsort(-cos)
        rank = np.empty(72, dtype=int); rank[order] = np.arange(1, 73)
        linked_codes = []
        for j, c in enumerate(cells):
            terms = dm.get(c["code"], [])
            if not (rank[j] <= prm["k"] or terms):
                continue
            score = float(cos[j]) + (prm["beta"] if terms else 0.0)
            ok = score >= prm["tau"]
            if ok:
                linked_codes.append(c["code"])
            pairs.append({"data_id": r["관리번호"], "city": city, "goal": c["goal"], "issue": c["issue"], "category": f"{c['goal']} × {c['issue']}", "similarity": round(min(score, 1.0), 4),
                          "dict_match": f"{terms[0]} 일치" if terms else "일치 없음", "result": "연결" if ok else "검수 대상", "linked": int(ok),
                          "evidence": ", ".join(terms) if terms else ("판정문 의미 유사" if ok else "판정문과 관련 항목 없음")})
        links.append(linked_codes)
        src = r["출처"] if r["개방 여부"] == "개방" else "내부"
        fmt = r["자료형식"] or "기타"
        cyc = CYCLE_FORM.get(r["갱신주기"], "미기재")
        fill = sum(bool(x) for x in [r["설명"], r["키워드"], r["항목명"], cyc != "미기재", r["관리부서"]]) / 5
        inv.append({"data_id": r["관리번호"], "city": city, "dept": r["관리부서"] or f"미기재({src})", "domain": domain_of(f"{r['분야 분류']} {r['데이터명']}"), "name": r["데이터명"],
                    "overview": r["설명"][:300], "items": r["항목명"][:300], "form": fmt, "update_cycle": cyc, "spatial_unit": r["공간단위"] or spatial_of(f"{r['항목명']} {r['데이터명']}"),
                    "source": src, "required_ok": int(bool(r["설명"] and (r["키워드"] or r["항목명"]))), "cycle_ok": int(cyc != "미기재"),
                    "machine_ok": int(bool(re.search(r"CSV|JSON|XML|XLSX|API|DB|통계표", fmt))), "hold": 0, "meta_fill_ratio": round(fill, 1)})
    # 필요 데이터(KSA 지표) 대조·진단
    names = sorted({n["nm"] for arr in ref["ind"].values() for n in arr})
    NV = dict(zip(names, emb.embed(names)))
    needs_rows, diag = [], []
    by_cell: dict[str, list[int]] = {}
    for k, codes in enumerate(links):
        for c in codes:
            by_cell.setdefault(c, []).append(k)
    for c in cells:
        arr = ref["ind"].get(c["code"], [])
        imp = "상" if any(x["core"] for x in arr) else ("중" if arr else "하")
        needs = arr[:5] if arr else [{"nm": f"{c['goal']} × {c['issue']} 연결 데이터", "core": True, "generic": True}]
        lk = by_cell.get(c["code"], [])
        held = 0; miss = []
        for n in needs:
            if n.get("generic"):
                best, bs, h = (inv[lk[0]]["name"] if lk else ""), (1.0 if lk else 0.0), int(bool(lk))
            else:
                # 보유 판정은 그 카테고리에 분류된 데이터 안에서만 찾는다(12-01 수정). 분류된 데이터가 없으면 미보유
                sims = qv[lk] @ NV[n["nm"]] if lk else np.zeros(0)
                j = int(np.argmax(sims)) if len(sims) else -1
                best, bs = (inv[lk[j]]["name"], float(sims[j])) if j >= 0 else ("", 0.0)
                h = int(bs >= NEED_TAU)
            held += h
            if not h: miss.append(n)
            needs_rows.append({"city": city, "goal": c["goal"], "issue": c["issue"], "category": f"{c['goal']} × {c['issue']}", "need_name": n["nm"], "core": int(n["core"]), "best_match": best, "match_similarity": round(bs, 4), "held": h})
        nc = len(needs); ratio = held / nc; gap = 1 - ratio
        status = "확보 검토" if held == 0 else ("충족" if ratio + 1e-9 >= 0.665 else "보강 필요")
        imp_s = {"상": 3, "중": 2, "하": 1}[imp]; feas = "높음" if ref["peer"].get(c["code"], 0) >= 0.5 else "낮음"
        group = "현행 유지" if gap == 0 else (("즉시 확보" if feas == "높음" else "협의 후 확보") if imp == "상" else ("연계 검토" if feas == "높음" else "중장기 검토"))
        act = "현행 유지, 해마다 재판정" if gap == 0 else f"{miss[0]['nm']} " + {"즉시 확보": "즉시 확보", "협의 후 확보": "관계 부서 협의 후 확보", "연계 검토": "공공데이터 연계 검토", "중장기 검토": "중장기 검토"}[group]
        diag.append({"city": city, "goal": c["goal"], "issue": c["issue"], "category": f"{c['goal']} × {c['issue']}", "need_count": nc, "held_count": held, "held_ratio": round(ratio, 4), "gap_index": round(gap, 4),
                     "status": status, "importance": imp, "importance_score": imp_s, "feasibility": feas, "priority_score": round(gap * imp_s, 4), "priority_group": group,
                     "missing_core": " | ".join(m["nm"] for m in miss if m["core"]), "missing_count": len(miss), "action": act, "linked_count": len(lk), "priority_rank": 0})
    gaps = sorted([d for d in diag if d["gap_index"] > 0], key=lambda d: (-d["priority_score"], -d["importance_score"], -d["gap_index"], -d["missing_count"]))
    for i, d in enumerate(gaps, start=1):
        d["priority_rank"] = i
    return {"inventory": pd.DataFrame(inv), "pairs": pd.DataFrame(pairs), "needs": pd.DataFrame(needs_rows), "diagnosis": pd.DataFrame(diag), "links": links}


def write_outputs(city: str, df: pd.DataFrame, res: dict) -> None:
    """화면 데이터 파일에서 그 시의 행만 바꿔 쓴다(다른 시 행은 그대로)."""
    files = {"inventory": "데이터_관리목록.csv", "pairs": "카테고리_판정결과.csv", "needs": "필요데이터_대조결과.csv", "diagnosis": "카테고리_진단결과.csv"}
    for key, fn in files.items():
        p = OUT / fn
        old = pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False) if p.exists() else pd.DataFrame(columns=res[key].columns)
        new = pd.concat([old[old["city"] != city], res[key]], ignore_index=True)
        new.to_csv(p, index=False, encoding="utf-8-sig")
    # 요약
    sp = OUT / "분석요약.json"; summ = json.loads(sp.read_text(encoding="utf-8"))
    inv, dg, pr = res["inventory"], res["diagnosis"], res["pairs"]
    lk = pr[pr["linked"] == 1]
    summ["데이터 기준일"] = dt.date.today().isoformat()
    summ["지방정부"][city] = {"수집 데이터": len(inv), "분류 보류": 0, "카테고리 연결": int(len(lk)), "건당 연결": round(len(lk) / max(len(inv), 1), 2),
                           "충족": int((dg["status"] == "충족").sum()), "보강 필요": int((dg["status"] == "보강 필요").sum()), "확보 검토": int((dg["status"] == "확보 검토").sum()),
                           "데이터 충족도": round(float((dg["status"] == "충족").sum()) / 72, 4), "필수 항목 기재율": round(float(inv["required_ok"].mean()), 4),
                           "갱신주기 기재율": round(float(inv["cycle_ok"].mean()), 4), "기계판독 형식 비율": round(float(inv["machine_ok"].mean()), 4),
                           "목표별 연결": {g: int((lk["goal"] == g).sum()) for g in ["복지", "매력", "사회적 통합", "환경보전 및 개선", "책임있는 자원 사용", "회복력"]},
                           "도메인별 데이터": inv["domain"].value_counts().to_dict(), "출처별 데이터": inv["source"].value_counts().to_dict()}
    sp.write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    # 자치시 비교 데이터
    ip = CC / "items.csv"
    items = pd.read_csv(ip, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    src_id = {"공공데이터포털": "S1", "KOSIS": "S2", "시·도 개방포털": "S3"}
    rows = []
    for (_, r), codes in zip(df.iterrows(), res["links"]):
        sid = src_id.get(r["출처"], "U") if r["개방 여부"] == "개방" else "U"
        key = re.sub(r"[\s_·ㆍ\-()（）\[\]<>「」'\"]", "", r["데이터명"]).lower()
        rows.append({"시": city, "소속광역": CITIES[city][1] if city in CITIES else ORG_REGION, "출처ID": sid, "출처": r["출처"] if sid != "U" else "기관 등록(내부)", "데이터명": r["데이터명"], "이름키": key,
                     "이름중복제거후_포함": "", "입력조건": model_text(r)[1], "연결칸": " ".join(codes), "연결칸수": str(len(codes)), "항목명": r["항목명"][:300], "설명": r["설명"][:200], "원문링크": r["원문링크"]})
    nd = pd.DataFrame(rows)
    pri = {"S1": 1, "S2": 2, "S3": 3, "U": 4}
    nd = nd.assign(_p=nd["출처ID"].map(pri), _i=range(len(nd))).sort_values(["_p", "_i"])
    nd["이름중복제거후_포함"] = np.where(nd.duplicated("이름키"), "N", "Y")
    nd = nd.sort_values("_i").drop(columns=["_p", "_i"])
    pd.concat([items[items["시"] != city], nd], ignore_index=True).to_csv(ip, index=False, encoding="utf-8-sig")


# ───────────────────────── 초기 구성 ─────────────────────────
FMT_FORM = {"CSV": "CSV", "XLSX": "XLSX", "XLS": "XLSX", "JSON": "JSON", "XML": "XML", "HWP": "HWP", "HWPX": "HWP", "PDF": "PDF"}
CYC_RAW = [("연간", "연"), ("매년", "연"), ("반기", "반기"), ("분기", "분기"), ("월간", "월"), ("월", "월"), ("주간", "주"), ("일간", "일"), ("실시간", "실시간"), ("수시", "수시")]


def base_to_form(b: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["관리번호"] = b["관리번호"]; out["기관명"] = b["기관명"]; out["데이터명"] = b["데이터명"]; out["설명"] = b["설명"]; out["키워드"] = b["키워드"]
    out["항목명"] = b["항목명"]; out["분야 분류"] = b["분야 분류"]; out["개방 여부"] = "개방"
    out["출처"] = b["출처"].map({"공공데이터포털": "공공데이터포털", "KOSIS": "KOSIS", "경기데이터드림": "시·도 개방포털"})
    out["관리부서"] = b["관리부서"]
    out["갱신주기"] = [next((v for k, v in CYC_RAW if k in s), "") for s in b["갱신주기원문"]]
    out["공간단위"] = ""
    def fmt(r):
        if r["출처"] == "KOSIS": return "기타"
        if r["출처"] == "경기데이터드림": return "API"
        if "API" in r["형식원문"] and "FILE" not in r["형식원문"]: return "API"
        return FMT_FORM.get((r["확장자"] or "").split("+")[0].split(",")[0].strip().upper(), "기타")
    out["자료형식"] = [fmt(r) for _, r in b.iterrows()]
    out["원문링크"] = b["원문링크"]; out["비고"] = np.where(b["출처"] == "KOSIS", "KOSIS 통계표", np.where(b["출처"] == "경기데이터드림", "경기데이터드림", ""))
    return out.fillna("")


def init_all(progress=print) -> None:
    ref = load_ref(); emb = Embedder()
    base = pd.read_csv(REF / "기초목록_4개시.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for city in CITIES:
        df = base_to_form(base[base["기관명"] == city].reset_index(drop=True))
        write_form(df, master_path(city))
        res = build_city(city, df, ref, emb, lambda n, N: progress(f"  {city} 임베딩 {n}/{N}"))
        emb.save(); write_outputs(city, df, res); save_model_input(city, df)
        progress(f"{city}: {len(df)}건, 충족 {int((res['diagnosis']['status'] == '충족').sum())}")
    log_event("초기 구성", "4개 시", f"기초목록 {len(base)}건")


def save_model_input(city: str, df: pd.DataFrame) -> None:
    """모델 입력용(Parquet): 분류 입력 열 + 입력 문장 + 변경 판정용 해시."""
    p = WORK / "모델입력" / f"{city}.parquet"; p.parent.mkdir(parents=True, exist_ok=True)
    m = df[["관리번호"] + CLASS_COLS + ["출처", "개방 여부"]].copy()
    tc = [model_text(r) for _, r in df.iterrows()]
    m["입력문장"] = [t for t, _ in tc]; m["입력조건"] = [c for _, c in tc]; m["분류입력해시"] = [class_hash(r) for _, r in df.iterrows()]
    m.to_parquet(p, index=False)


def log_event(kind: str, city: str, detail: str) -> None:
    p = WORK / "반영이력.csv"; p.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"일시": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "구분": kind, "기관": city, "내용": detail}])
    row.to_csv(p, mode="a", header=not p.exists(), index=False, encoding="utf-8-sig")


# ───────────────────────── 업로드 반영 ─────────────────────────
def apply_upload(path: Path | str, city: str, progress=None) -> dict:
    up = read_form(path)
    errors = validate(up, city)
    if len(up) == 0:
        return {"ok": False, "errors": pd.DataFrame([(0, "-", "데이터목록 시트 4행부터 입력된 행이 없습니다.")], columns=["엑셀행", "열", "내용"])}
    if len(errors):
        return {"ok": False, "errors": errors, "rows": len(up)}
    mp = master_path(city)
    # 4개 주관기관은 수행사 기본 수집 목록에 합치고, 그 밖의 기관은 올린 목록만으로 시작한다
    cur = read_form(mp).drop(columns=["엑셀행"]) if mp.exists() else pd.DataFrame(columns=FORM_COLS)
    before = pd.read_csv(OUT / "카테고리_진단결과.csv", encoding="utf-8-sig", keep_default_na=False)
    before = before[before["city"] == city].set_index("category")["status"]
    old_hash = {r["관리번호"]: class_hash(r) for _, r in cur.iterrows()}
    prefix = org_prefix(city)
    seq = max([int(x.split("-")[1]) for x in cur["관리번호"] if re.match(rf"^{prefix}-\d+$", x)] + [0])
    added, updated, changed_ids = [], [], []
    cur = cur.set_index("관리번호", drop=False)
    for _, r in up.drop(columns=["엑셀행"]).iterrows():
        if r["관리번호"] and r["관리번호"] in cur.index:
            cur.loc[r["관리번호"], FORM_COLS] = r[FORM_COLS].values
            updated.append(r["관리번호"])
            if class_hash(r) != old_hash.get(r["관리번호"]): changed_ids.append(r["관리번호"])
        else:
            seq += 1; nid = f"{prefix}-{seq:04d}"; r = r.copy(); r["관리번호"] = nid
            cur.loc[nid] = r[FORM_COLS].values
            added.append(nid); changed_ids.append(nid)
    df = cur.reset_index(drop=True)
    # 백업 후 기관 엑셀 갱신
    bk = WORK / "백업" / f"{city}_데이터목록_{dt.datetime.now():%Y%m%d_%H%M%S}.xlsx"; bk.parent.mkdir(parents=True, exist_ok=True)
    if mp.exists():
        shutil.copy2(mp, bk)
    else:
        bk = Path("(새 기관: 백업 없음)")
    write_form(df, mp)
    ref = load_ref(); emb = Embedder()
    # 목록 반영도 화면 결과와 같은 v4.2(근거 이중 확인 · KSA 지표 보유 판정)로 분류한다(12-02). v4 모듈이 없으면 예전 방식.
    try:
        import v4_runtime
    except ImportError:
        v4_runtime = None
    res = v4_runtime.build_city_v4(city, df, emb, progress) if v4_runtime else build_city(city, df, ref, emb, progress)
    emb.save(); write_outputs(city, df, res); save_model_input(city, df)
    after = res["diagnosis"].set_index("category")["status"]
    change = pd.DataFrame({"카테고리": after.index, "반영 전": before.reindex(after.index).values, "반영 후": after.values})
    change = change[change["반영 전"] != change["반영 후"]].reset_index(drop=True)
    idx = {x: i for i, x in enumerate(df["관리번호"])}
    code2name = {c["code"]: f"{c['goal']} × {c['issue']}" for c in ref["cells"]}
    new_links = pd.DataFrame([{"관리번호": i, "데이터명": df.iloc[idx[i]]["데이터명"], "연결 카테고리": " · ".join(code2name[c] for c in res["links"][idx[i]]) or "분류되지 않음(사유는 ③ 사유 엑셀)"} for i in changed_ids])
    log_event("업로드 반영", city, f"추가 {len(added)} · 수정 {len(updated)} · 재분류 {len(changed_ids)} · 상태 변화 {len(change)}칸 · 백업 {bk.name}")
    return {"ok": True, "added": added, "updated": updated, "reclassified": changed_ids, "total": len(df), "change": change, "new_links": new_links, "backup": str(bk)}


def apply_folder() -> None:
    inbox = WORK / "업로드"; done = inbox / "반영완료"; inbox.mkdir(parents=True, exist_ok=True); done.mkdir(exist_ok=True)
    files = sorted(inbox.glob("*.xlsx"))
    if not files:
        print(f"반영할 엑셀이 없습니다: {inbox}"); return
    for f in files:
        up = read_form(f); cities = [c for c in up["기관명"].unique() if c]
        if len(cities) != 1:
            print(f"[건너뜀] {f.name}: 엑셀의 기관명 칸이 한 기관명으로 채워져 있어야 합니다({cities})"); continue
        r = apply_upload(f, cities[0], lambda n, N: None)
        if not r["ok"]:
            print(f"[오류] {f.name}"); print(r["errors"].to_string(index=False)); continue
        shutil.move(str(f), done / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{f.name}")
        print(f"[반영] {f.name} → {cities[0]}: 추가 {len(r['added'])}, 수정 {len(r['updated'])}, 재분류 {len(r['reclassified'])}, 상태 변화 {len(r['change'])}칸")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true"); ap.add_argument("--apply"); ap.add_argument("--city"); ap.add_argument("--apply-folder", action="store_true")
    a = ap.parse_args()
    if a.init: init_all()
    elif a.apply:
        r = apply_upload(a.apply, a.city or read_form(a.apply)["기관명"].iloc[0], lambda n, N: None)
        print(r if not r["ok"] else {k: (v if not isinstance(v, pd.DataFrame) else v.to_dict("records")) for k, v in r.items()})
    elif a.apply_folder: apply_folder()
    else: ap.print_help()
