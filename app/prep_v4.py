"""v4 전처리: 메타정보를 섞지 않고 필드별 역할로 분해한다(글자 수로 자르지 않음).

필드      | 처리                                                        | 쓰임
데이터명  | 지역 접두어·연도·꼬리말(현황·목록 등) 정리                    | 분류 주 신호, 어휘 근거(강)
설명      | 상투 문장 제거 → 서술 문장 / 배경 문장 구분, 항목 나열 추출     | 서술 문장 = 분류 보조·어휘 근거(약), 배경 문장 = 쓰지 않음
키워드    | 넓은 말 제거·중복 제거                                        | 어휘 근거(약, 단독으로는 연결 못 함)
항목명    | 공통(제외) / 식별(○○명) / 차원(○○별) / 범주값(제외) / 측정 항목  | 측정·식별 = 분류 보조·어휘 근거(강)·보유 판정 주 근거
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

REGION = r"(경기도|충청남도|경상남도|전라남도|전남광주통합특별시|충남|경남|전남)"
CITY = r"(구리시|양산시|보령시|순천시)"
YEAR = re.compile(r"\b(19|20)\d{2}\s*(년도|년)?\b", re.ASCII)
TAIL = re.compile(r"(현황|목록|정보|자료|대장|통계|내역|데이터|집계|조회서비스|서비스)$")

COMMON = {re.sub(r"\s+", "", x) for x in """데이터기준일자 데이터기준일 기준일 기준일자 연번 순번 번호 일련번호 관리번호 등록번호 전화번호 연락처 팩스번호 관리기관전화번호 소재지전화
경도 위도 WGS84위도 WGS84경도 주소 도로명주소 지번주소 소재지 소재지도로명주소 소재지지번주소 소재지(도로명) 소재지(지번) 소재지주소 우편번호 번지 도로명 도로명코드
관리기관명 관리기관 시군명 시도명 시군구명 시도 시군구 시군구코드 자치단체코드 지역코드 법정읍면동명칭 법정동코드 행정동코드 비고 기타 특이사항 홈페이지 홈페이지주소
응답자료형식(XML/JSON) 최종작성일 최종수정일 등록일 등록일자 수정일자 데이터타입 imgList 서브레이어 출처 제목 목록 상세목록 내용 구분 유형 종류 분류 카테고리 위치 지역 지역명
페이지수 한페이지결과수 한페이지당표출데이터수 페이지번호 데이터총개수 사진데이터경로 건물번호 도로명이름 시도명칭 시군구명칭 리명칭 결과코드 결과메시지""".split()}
COMMON_RE = re.compile(r"(주소|위도|경도|전화|팩스|우편번호|기준일|홈페이지|URL|좌표|코드$|^번호$)", re.I)
IDENT_RE = re.compile(r"(명|명칭|이름|상호|업소명|기관명)$")
DIM_RE = re.compile(r"(별$|^성별|^연령|^연도|^년도|^월$|^분기|^반기|^읍면동|^행정동|^법정동|^시군)")
VALUE_RE = re.compile(r"(^\d|~|\d+\s*(세|톤|명|개|%|㎡|미만|이상|이하|초과)|^(남|여|남자|여자|계|소계|합계|총계|전체|기타|상반기|하반기|내국인|외국인)$|미만$|이상$)")
DESC_ITEMS = re.compile(r"([가-힣A-Za-z0-9()·/\s]{1,30}(?:\s*,\s*[가-힣A-Za-z0-9()·/\s]{1,30}){1,})\s*(?:등|및\s*[가-힣]+\s*등)?의?\s*(항목|정보|내용|데이터|자료)")
DESC_MARK = re.compile(r"(데이터|자료|현황|정보|목록|내역|명칭|항목|제공|포함|수록|구성|집계|조사|통계)")
BG_MARK = re.compile(r"(위해|위한|필요성|중요해|중요성|증가하|증가함|강화|가운데|따라|기여|도모|높아지|확대되)")
BOILER = re.compile(r"(갱신이 되지 않|공지사항|문의|업데이트 주기|확인 가능합니다|이용허락|저작권|변동안내|폐쇄로|오픈API|API를 통해|파일데이터|활용신청|담당자)")
SPLIT_SENT = re.compile(r"(?<=[.다요])\s+|\n+|(?:^|\s)-\s+|\s*※\s*|\s*\[\s*")


def sq(s: str) -> str:
    return re.sub(r"\s+", "", str(s))


def norm_name(name: str) -> str:
    s = re.sub(rf"^{REGION}?_?{CITY}?_", "", str(name)).strip()
    s = re.sub(rf"^{REGION}_", "", s)
    s = YEAR.sub(" ", s)
    s = re.sub(r"[_]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    w = s.split(" ")
    if len(w) > 0:
        m = TAIL.search(w[-1])
        if m and len(w[-1]) > len(m.group(1)) + 1:
            w[-1] = w[-1][: -len(m.group(1))]
        elif m and len(w) > 1 and w[-1] == m.group(1):
            w = w[:-1]
    return " ".join(w).strip() or str(name)


def split_items(raw: str, kosis: bool) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"\s*,\s*|\s*\|\s*", raw)
    toks = []
    for p in parts:
        p = p.strip().strip("‘’'\"「」").strip()
        if not p:
            continue
        toks += p.split(" ") if kosis else [p]
    out, seen = [], set()
    for t in toks:
        t = t.strip("‘’'\"「」[] ").strip()
        if t.count("(") > t.count(")"):
            t += ")"
        if t.count(")") > t.count("("):
            t = t.rstrip(")")
        k = sq(t)
        if t and k not in seen:
            seen.add(k); out.append(t)
    return out


def item_kind(t: str) -> str:
    k = sq(t)
    if k in COMMON or COMMON_RE.search(k):
        return "공통"
    if VALUE_RE.search(t):
        return "범주값"
    if DIM_RE.search(k):
        return "차원"
    if IDENT_RE.search(k):
        return "식별"
    return "측정"


def build_boilerplate(descs: list[str], min_rows: int = 5) -> set[str]:
    """여러 데이터에 반복되는 문장(숫자 무시)을 상투 문장으로 본다."""
    c = Counter()
    for d in descs:
        for s in {re.sub(r"\d+", "#", x.strip()) for x in SPLIT_SENT.split(d or "") if x and x.strip()}:
            if len(s) >= 8:
                c[s] += 1
    return {s for s, n in c.items() if n >= min_rows}


def split_desc(desc: str, boiler: set[str]):
    core, bg, dropped = [], [], []
    for s in SPLIT_SENT.split(desc or ""):
        if not s or not s.strip():
            continue
        s = s.strip()
        key = re.sub(r"\d+", "#", s)
        if key in boiler or BOILER.search(s) or len(s) < 4:
            dropped.append(s); continue
        if BG_MARK.search(s) and not DESC_MARK.search(s):
            bg.append(s)
        else:
            core.append(s)
    return core, bg, dropped


ITEM_CUE = re.compile(r"등\s*의?\s*(항목|정보|내용|데이터|자료)|(항목|정보|내용)\s*(을|를|이|가)?\s*(제공|포함|수록)")


def desc_items(core: list[str]) -> list[str]:
    """「A, B, C 등의 항목/정보를 제공」처럼 설명에 나열된 항목을 뽑는다(정규식 되추적 없이 문자열 처리)."""
    out = []
    for s in core:
        if "," not in s:
            continue
        m = ITEM_CUE.search(s)
        if not m:
            continue
        head = s[: m.start()]
        parts = [p.strip() for p in head.split(",")]
        if len(parts) < 2:
            continue
        first = re.split(r"(?:로|으로|는|은|에는|에|의|이며|하며|및)\s+", parts[0])[-1]
        parts[0] = first
        for t in parts:
            t = re.sub(r"\(.*?\)", "", t)
            t = re.sub(r"(의|를|을|과|와|및|등)$", "", t.strip()).strip()
            if 1 < len(t) <= 20 and " " not in t.strip() or (1 < len(t) <= 12):
                out.append(t)
    return out


def prep_frame(df: pd.DataFrame, broad_kw: set[str]) -> pd.DataFrame:
    boiler = build_boilerplate(list(df["설명"]))
    rows = []
    for _, r in df.iterrows():
        kosis = r["출처"] == "KOSIS"
        name = norm_name(r["데이터명"])
        dept_from_desc = ""
        if kosis:
            m = re.search(r"자료\s*:\s*(.+)$", r["설명"] or "")
            dept_from_desc = m.group(1).strip() if m else ""
            core, bg, dropped = [], [], [r["설명"]]
        else:
            core, bg, dropped = split_desc(r["설명"], boiler)
        items = split_items(r["항목명"], kosis)
        kinds = {t: item_kind(t) for t in items}
        d_items = [t for t in desc_items(core) if item_kind(t) in ("측정", "식별")]
        kw = []
        for k in re.split(r"\s*,\s*", r["키워드"] or ""):
            k = k.strip()
            if k and sq(k) not in broad_kw and sq(k) not in {sq(x) for x in kw}:
                kw.append(k)
        measure = [t for t in items if kinds[t] == "측정"]
        ident = [t for t in items if kinds[t] == "식별"]
        rows.append({
            "관리번호": r["관리번호"], "출처": r["출처"], "데이터명": r["데이터명"], "데이터명_정리": name,
            "서술문장": " ‖ ".join(core), "배경문장": " ‖ ".join(bg), "제외문장": " ‖ ".join(dropped),
            "측정항목": " | ".join(measure), "식별항목": " | ".join(ident),
            "차원항목": " | ".join(t for t in items if kinds[t] == "차원"),
            "제외항목": " | ".join(t for t in items if kinds[t] in ("공통", "범주값")),
            "설명속항목": " | ".join(d_items), "키워드_정리": " | ".join(kw), "분야": r["분야 분류"],
            "자료부서": dept_from_desc,
            "항목정보": "항목명" if (measure or ident) else ("설명 속 항목" if d_items else "없음"),
        })
    return pd.DataFrame(rows)
