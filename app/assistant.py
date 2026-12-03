"""대화형 분석 도우미 — 질문을 정해진 기능 6개(현황 조회·칸 근거·비교·발굴·반영·보고서) 중 하나로 연결해 실행한다.

원칙
- 판단·계산은 규칙과 Python 기능이 한다. LLM(로컬 Kanana)은 ① 규칙으로 못 고른 질문의 기능 선택 보조 ② 결과 문장 다듬기만 한다.
- LLM 문장의 숫자가 기능 결과에 없는 숫자면 버리고 규칙 문장을 쓴다(숫자 검증).
- 데이터를 바꾸는 반영은 사람이 확인 버튼을 눌러야 실행한다.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

OLLAMA = __import__("os").environ.get("KLID_OLLAMA_URL", "http://127.0.0.1:11434")  # 배포 패키지는 내장 Ollama(11435)를 가리킴
_ENV = __import__("os").environ
# 로컬 sLLM: 기본은 Kanana 1.5 2.1B. 모델 시험 화면은 KLID_LLM_MODEL·KLID_LLM_LABEL로 다른 모델을 가리킨다(12-03 「다른 모델을 시도」).
LLM_MODEL = _ENV.get("KLID_LLM_MODEL") or "kanana1.5-2.1b-local:latest"
LLM_LABEL = _ENV.get("KLID_LLM_LABEL") or ("Kanana 2.1B" if LLM_MODEL.startswith("kanana1.5-2.1b") else LLM_MODEL)
LLM_TIMEOUT = int(_ENV.get("KLID_LLM_TIMEOUT") or 30)  # 문장 다듬기 대기 한도(초). 넘으면 규칙 문장을 그대로 쓴다
LLM_THREADS = max(2, min(6, __import__("os").cpu_count() or 6))  # 최대 6코어(업무 PC i5-12500 기준), 코어가 적은 PC는 그만큼
ASK_OTHER = "비교대상 기관을 입력해주세요. 예시 : OO시"
TOOLS = {"status": "현황 조회", "evidence": "칸 근거", "compare": "비교", "discover": "발굴", "apply": "반영", "report": "보고서"}
MY_CITIES = ["구리시", "양산시", "보령시", "순천시"]
OUTSIDE = "주관기관 외 기관"  # Route.reason 머리말 — 도우미가 다루지 않는 기관을 물었을 때


def _josa(word: str, with_final: str, without_final: str) -> str:
    """앞말 받침에 따라 조사를 고른다(예: 김해시는 · 횡성군은)."""
    ch = word[-1] if word else "가"
    return with_final if "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 else without_final


def outside_text(name: str, allowed: list[str]) -> str:
    """주관기관 4개 시·목록을 올린 기관이 아닌 기관을 물었을 때의 안내(12-03: 11-28 시 75곳 비교 자료로 답하던 것을 막음)."""
    extra = [c for c in allowed if c not in MY_CITIES]
    scope = "주관기관 4개 시(" + "·".join(MY_CITIES) + ")" + (f"와 데이터목록을 올린 기관({'·'.join(extra)})" if extra else "와 데이터목록을 올린 기관")
    return (f"{name}{_josa(name, '은', '는')} 도우미가 다루는 기관이 아닙니다. 도우미는 {scope}에 대해서만 답합니다. "
            f"{name}{_josa(name, '과', '와')} 비교하려면 대시보드 「⑤ 기관 비교」의 「목록에 없는 기관과 비교하려면」에서 기관명을 입력하고 그 기관의 데이터목록을 먼저 올려 주세요.")
APP = Path(__file__).resolve().parent

GOAL_ALIAS = [("책임있는 자원 사용", ["책임있는 자원 사용", "책임 있는 자원 사용", "책임있는자원", "자원 사용", "자원사용", "자원이용", "자원"]),
              ("환경보전 및 개선", ["환경보전 및 개선", "환경 보전", "환경보전", "환경개선"]),
              ("사회적 통합", ["사회적 통합", "사회적통합", "사회 통합", "사회통합", "통합"]),
              ("회복력", ["회복력", "회복"]), ("매력", ["매력도", "매력"]), ("복지", ["복지", "웰빙"])]
ISSUE_ALIAS = [("지속가능한 생산과 소비", ["지속가능한 생산과 소비", "생산과 소비", "생산·소비", "생산소비", "생산", "소비"]),
               ("문화·공동체 정체성", ["문화·공동체 정체성", "공동체 정체성", "문화", "정체성"]),
               ("공동체 보건의료", ["공동체 보건의료", "보건의료", "보건 의료", "보건", "의료", "건강"]),
               ("더불어 함께 살기", ["더불어 함께 살기", "함께 살기", "함께살기", "더불어"]),
               ("생활·근로환경", ["생활·근로환경", "근로환경", "생활환경", "근로", "생활"]),
               ("이동성(이동서비스)", ["이동서비스", "이동성", "이동", "교통"]),
               ("거버넌스·참여", ["거버넌스·참여", "거버넌스", "주민참여", "참여"]),
               ("교육·역량개발", ["교육·역량개발", "역량개발", "역량", "교육"]),
               ("혁신·연구", ["혁신·연구", "혁신", "연구"]), ("안전·보안", ["안전·보안", "안전", "보안"]),
               ("공동체 인프라", ["공동체 인프라", "인프라", "기반시설"]), ("생물다양성", ["생물다양성", "생물 다양성", "생태계", "생물"])]
OUT_OF_SCOPE = ["날씨", "점심", "맛집", "주식", "환율", "축구", "야구", "노래", "농담", "번역해", "코딩"]
QUALITY_ASK = ["품질 진단", "품질진단", "결측", "이상치", "값 오류", "데이터 값 검증", "중복 데이터 제거", "정합성 검사"]


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


@dataclass
class Route:
    tool: str
    my_city: str
    other_city: str | None = None
    category: str | None = None
    data_name: str | None = None
    steps: list[str] = field(default_factory=list)
    via: str = "rule"
    reason: str = ""


class Assistant:
    def __init__(self, data: dict, cities75: list[str]):
        self.data = data
        self.cities = sorted(cities75, key=len, reverse=True)
        self.names = {c: data["inventory"][data["inventory"]["city"].eq(c)]["name"].dropna().astype(str).tolist() for c in MY_CITIES}

    @staticmethod
    def allowed_cities() -> list[str]:
        """도우미가 답하는 기관 = 화면 「⑤ 기관 비교」와 같은 기준: 주관기관 4개 시 + 사용자가 기관명을 입력해 목록을 올린 기관.
        city_compare_data에는 11-28 시 75곳 분석 자료가 남아 있으나, 이름 인식에만 쓰고 답에는 쓰지 않는다."""
        from city_compare import load
        try:
            from pipeline import ORG_REGION
        except Exception:
            ORG_REGION = "기관 등록"
        items = load()[0]
        return MY_CITIES + sorted(set(items.loc[items["소속광역"].eq(ORG_REGION), "시"]) - set(MY_CITIES))

    def resolve_city(self, q: str) -> str | None:
        s = re.sub(r"[\s「」\"'.,!?]|(이요|요|입니다|이에요|예요|으로|로|랑|이랑|하고|와|과|이요)$", "", q.strip())
        for c in self.cities:
            if s in (c, c[:-1]) and len(s) >= 2:
                return c
        hit = self.find_cities(q)
        return hit[0][0] if hit else None

    # ───────────── 질문 분석 ─────────────
    def find_cities(self, q: str) -> list[tuple[str, str]]:
        """[(시, 역할)] — 단어 앞머리에서만 인식(「보여주세요」 안의 「여주」 같은 오인식 방지).
        역할: other = 뒤에 보다·대비·에 비해 / with = 뒤에 랑·와·과·하고·vs(둘을 나란히 말함) / named."""
        found = []; taken = [False] * len(q)
        AMBIG = {"고양", "화성", "동해", "수원", "상주", "용인", "오산", "원주", "광주", "통영", "김제", "정읍", "태백", "영주", "경주", "공주"}
        for c in self.cities:  # 긴 이름부터
            stem = c[:-1] if c.endswith("시") and len(c) >= 3 else c
            for token in (c, stem):
                for m in re.finditer(rf"(?<![가-힣]){re.escape(token)}", q):
                    i = m.start()
                    if any(taken[i:i + len(token)]):
                        continue
                    after_with = bool(re.search(r"(랑|이랑|하고|와|과|vs|VS|,)\s*$", q[:i]))
                    nxt = q[i + len(token): i + len(token) + 4]
                    if token == stem and token != c:
                        ok_tail = nxt == "" or re.match(r"^(\s|[,.?!]|시|랑|이랑|하고|보다|대비|와|과|은|는|의|이|가|에|도|만|쪽|기준|vs)", nxt)
                        strong = re.match(r"^(\s*(시|랑|이랑|하고|보다|대비|vs|와|과|기준)|,)", nxt)
                        if not ok_tail or (token in AMBIG and not strong and not after_with):
                            continue
                    if c == "광주시" and q[i + len(token): i + len(token) + 2].startswith("광역"):
                        continue
                    for k in range(i, i + len(token)): taken[k] = True
                    tail = q[i + len(token): i + len(token) + 6].lstrip()
                    tail = tail[1:] if tail.startswith("시") and token == stem else tail
                    role = "other" if re.match(r"^(보다|대비|에\s*비해|에\s*견줘)", tail) else ("with" if re.match(r"^(이랑|랑|와|과|하고|vs|VS|,)", tail) else "named")
                    found.append((i, c, role)); break
                else:
                    continue
                break
        return [(c, role) for _, c, role in sorted(found)]

    @staticmethod
    def find_category(q: str) -> str | None:
        """문장에서 가장 앞·가장 긴 이슈 별칭 → 나머지에서 목표 별칭. 한 단어 별칭은 ×·칸·카테고리·분야·쪽·목표·이슈 문맥이 있을 때만."""
        s = squash(q)
        strong_ctx = bool(re.search(r"×|[xX]|칸|카테고리|분야|쪽|목표|이슈|왜|이유|근거|충족|보강|확보검토|상태|연결", s))
        WEAK = {"통합", "자원", "생활", "교육", "이동", "연구", "참여", "보건", "문화", "의료", "건강", "생산", "소비", "근로", "안전", "보안", "생물", "혁신", "교통", "회복", "환경", "역량", "정체성"}
        hits = []
        for name, al in ISSUE_ALIAS:
            for a in al:
                k = squash(a); i = s.find(k)
                if i >= 0 and (k not in WEAK or strong_ctx):
                    hits.append((i, -len(k), name, k))
        if not hits:
            return None
        _, _, issue, used = sorted(hits)[0]
        rest = s.replace(used, "|", 1)
        g = []
        for name, al in GOAL_ALIAS + [("환경보전 및 개선", ["환경"])]:
            for a in al:
                k = squash(a); i = rest.find(k)
                if i >= 0 and (k not in WEAK or strong_ctx):
                    g.append((i, -len(k), name))
        return f"{sorted(g)[0][2]} × {issue}" if g else None

    def find_data(self, q: str, city: str) -> str | None:
        s = squash(q); best = None
        for n in self.names.get(city, []):
            k = squash(n)
            if len(k) >= 5 and k in s and (best is None or len(k) > len(squash(best))):
                best = n
        return best

    def match_name(self, text: str, city: str) -> str | None:
        k = squash(text)
        for n in self.names.get(city, []):
            if squash(n) == k: return n
        cands = [n for n in self.names.get(city, []) if k in squash(n) or squash(n) in k]
        return min(cands, key=len) if cands else None

    def route(self, q: str, org: str, use_llm: bool = True) -> Route:
        s = squash(q)
        cities = self.find_cities(q)
        ours = bool(re.search(r"우리\s*시|우리시|우리\s*기관|우리\s*쪽|우리꺼|우리가|우리한테|저희", q))
        my, other = org, None
        if len(cities) >= 2 and cities[0][0] not in MY_CITIES and cities[1][0] in MY_CITIES:
            my, other = cities[1][0], cities[0][0]          # 「서산시는 있는데 보령은 없는」 → 주관기관 쪽이 우리 시
        elif len(cities) >= 2 and cities[0][1] != "other" and (not ours or cities[0][0] in MY_CITIES):
            my, other = cities[0][0], cities[1][0]          # 「A랑 B」「A vs B」「A가 B보다」「A 기준으로 B」 → 앞이 우리 시
        else:
            for c, role in cities:
                if c == my and (ours or role != "other"):
                    continue                                 # 「우리 시(=선택 기관)」를 다시 말한 경우
                if role == "other" or ours or c not in MY_CITIES or (role == "with" and len(cities) == 1):  # 「양산시랑 비교해줘」 → 선택 기관과 양산시 비교
                    other = other or c
                else:
                    my = c
        if my not in MY_CITIES:
            other, my = my, org                              # 주관기관이 아닌 시를 먼저 말하면 그 시를 비교 대상으로
        if other == my:
            other = None
        cat = self.find_category(q)
        dname = self.find_data(q, my)
        quoted = re.findall(r"['‘“\"「『]([^'’”\"」』]{3,40})['’”\"」』]", q)
        if quoted and not dname:
            dname = self.match_name(quoted[0], my) or quoted[0]
        where_q = re.search(r"(어느|어떤|무슨)\s*(칸|카테고리|분야)|어디(에|로)?\s*(연결|들어|분류)", q)
        if where_q and not dname and not cat:
            m = re.search(r"(?:우리\s*시|[가-힣]+시)?\s*(.{2,30}?)\s*(?:데이터|자료|목록)?\s*(?:는|은|이|가)\s*(?:어느|어떤|무슨|어디)", q)
            if m:
                cand = m.group(1).strip()
                dname = self.match_name(cand, my) or cand
        r = Route(tool="none", my_city=my, other_city=other, category=cat, data_name=dname)
        allowed = self.allowed_cities()
        outside = [c for c, _ in cities if c not in allowed]
        if outside:                                          # 4개 시·목록을 올린 기관 밖 → 어떤 기능도 실행하지 않음(반영도 막음: 올린 목록이 선택 기관에 섞이지 않게)
            r.other_city = None
            r.reason = f"{OUTSIDE}({outside[0]})"; return r
        if any(k in s for k in map(squash, QUALITY_ASK)):
            r.reason = "데이터 값 품질 진단 요청(범위 밖)"; return r
        if any(k in s for k in OUT_OF_SCOPE):
            r.reason = "기능 범위 밖"; return r
        has = lambda *ks: any(squash(k) in s for k in ks)
        if re.search(r"몇\s*명|명\s*(늘|줄)|(늘었|줄었|증가했|감소했)|얼마나\s*(늘|줄|되)|평균|퍼센트|%|농도|얼마였|얼마예|얼마야|인구가(?!구)|인구는|금액이|수치가|자립도|비율이\s*얼마", q) and not has("칸", "카테고리", "데이터 몇", "목록", "충족", "보강", "확보 검토", "매핑", "몇 개", "몇개", "몇 건", "몇건"):
            r.reason = "데이터 값 질문(범위 밖)"; return r
        if (re.search(r"(정책|사업|인증).{0,12}(뭐부터|무엇부터|어떻게\s*해야|추진\s*방향|절차|추천)", q) or re.search(r"어느\s*(동네|지역|곳|위치)에?\s*.{0,8}(좋|지으|짓|설치|세우)|입지", q)) and not has("데이터", "칸", "카테고리", "목록", "보고서"):
            r.reason = "정책·절차 조언(범위 밖)"; return r
        want_report = has("보고서", "리포트", "레포트", "내려받", "다운로드", "다운 받", "출력", "인쇄", "pdf", "문서로")
        want_apply = has("반영", "업로드", "올린", "올렸", "엑셀", "추가한 목록", "등록한", "등록해", "재분류", "다시 분류", "다시 진단")
        if want_apply and want_report:
            r.tool, r.steps = "report", ["apply", "report"]; return r
        if want_report and other and has("부족", "모아야", "모자", "적은", "채우", "발굴", "확보할"):
            r.tool, r.steps = "report", ["compare", "discover", "report"]; return r
        if not cat and not dname and has("왜", "이유", "근거") and has("확보 검토", "확보검토", "보강 필요", "보강필요", "급한", "우선순위", "1위", "제일"):
            r.tool, r.steps = "evidence", ["status", "evidence"]
            st_ = "확보 검토" if has("확보 검토", "확보검토") else ("보강 필요" if has("보강 필요", "보강필요") else None)
            r.category = self.top_category(my, st_); return r
        if has("반영", "업로드", "올린", "올렸", "엑셀", "추가한 목록", "등록한", "등록해", "재분류", "다시 분류", "다시 진단"):
            r.tool = "apply"
        elif has("보고서", "리포트", "레포트", "내려받", "다운로드", "다운 받", "출력", "인쇄", "pdf", "문서로"):
            r.tool = "report"
        elif other and has("부족", "적은", "모자", "채우", "채울", "발굴", "확보할", "있어야", "없는", "뒤처", "약한", "덜", "예상 데이터", "따라잡"):
            r.tool = "discover"; r.steps = ["compare", "discover"]
        elif not other and has("다른 시", "다른 지역", "다른 데", "다른 곳", "타 시", "타 지자체", "다른 지자체", "전국") and has("부족", "약한", "모자", "채우", "채웠", "어떤 데이터", "무슨 데이터", "쓰는", "확보", "보강할", "후보", "없는"):
            r.tool, r.steps = "discover", ["discover"]
        elif has("발굴", "예상 데이터", "추가로 확보할", "확보할 만한") and not cat:
            r.tool = "discover"; r.steps = ["compare", "discover"] if other else ["discover"]
        elif other and has("비교", "차이", "대비", "vs", "보다", "견줘", "와 달리", "랑", "하고"):
            r.tool = "compare"
        elif other:
            r.tool = "compare"
        elif not cat and has("비교", "견줘", "견주", "vs"):
            r.tool = "compare"                                   # 비교 대상 없이 비교 요청 → 기관부터 물음
        elif (cat or dname) and not has("몇 개", "몇개", "전체 현황", "요약") and not (has("다른 시", "다른 지역", "다른 데", "다른 곳", "타 시", "타 지자체", "다른 지자체") and has("어떤 데이터", "무슨 데이터", "채우", "채웠", "쓰는", "확보")):
            r.tool = "evidence"
        elif has("있어?", "있나", "있는지", "있어요", "현황", "몇", "상태", "충족", "보강", "확보 검토", "우선순위", "요약", "전체", "얼마", "어때", "어떤 칸", "카테고리"):
            r.tool = "status"
        if r.tool == "none" and use_llm:
            t = llm_pick_tool(q)
            if t:
                r.tool, r.via = t, "llm"
                if t in ("compare", "discover") and not other:
                    r.reason = "비교할 시 이름이 필요"
        if r.tool == "none" and not r.reason:
            r.reason = "기능을 특정하지 못함"
        return r

    def top_category(self, city: str, status: str | None = None) -> str | None:
        d = self.data["diagnosis"]; d = d[d["city"].eq(city) & d["priority_rank"].gt(0)]
        if status: d = d[d["status"].eq(status)]
        return d.sort_values("priority_rank").iloc[0]["category"] if len(d) else None

    # ───────────── 기능 ─────────────
    def status(self, city: str) -> dict:
        d = self.data["diagnosis"]; d = d[d["city"].eq(city)]
        inv = self.data["inventory"]; inv = inv[inv["city"].eq(city)]
        c = d["status"].value_counts()
        pr = d[d["priority_rank"].gt(0)].sort_values("priority_rank").head(5)
        facts = {"시": city, "수집 목록": len(inv), "충족": int(c.get("충족", 0)), "보강 필요": int(c.get("보강 필요", 0)), "확보 검토": int(c.get("확보 검토", 0))}
        text = (f"**{city}** 수집 목록 {len(inv):,}건, 72개 카테고리 중 **충족 {facts['충족']}개 · 보강 필요 {facts['보강 필요']}개 · 확보 검토 {facts['확보 검토']}개**입니다. "
                + (f"확보 우선순위 1위는 「{pr.iloc[0]['category']}」({pr.iloc[0]['status']})입니다." if len(pr) else ""))
        table = pr[["priority_rank", "category", "status", "gap_index", "action"]].rename(columns={"priority_rank": "순위", "category": "카테고리", "status": "상태", "gap_index": "공백지수", "action": "확보 조치"})
        return {"text": text, "facts": facts, "table": table, "nav": {"org": city, "view2": "우리 시 진단", "diag_sub": "확보 우선순위", "diag_issue": "전체 이슈"}}

    def evidence(self, city: str, category: str | None, data_name: str | None) -> dict:
        if data_name and not category:
            inv = self.data["inventory"]; row = inv[inv["city"].eq(city) & inv["name"].eq(data_name)].head(1)
            if row.empty: return {"text": f"{city}에서 「{data_name}」를 찾지 못했습니다.", "facts": {}}
            did = row.iloc[0]["data_id"]; p = self.data["pairs"]; p = p[p["data_id"].eq(did)].sort_values("similarity", ascending=False)
            lk = p[p["linked"].eq(1)]
            text = (f"「{data_name}」({did})는 {len(lk)}개 카테고리에 연결됐습니다" + (f": " + ", ".join(lk["category"].head(4)) if len(lk) else "(연결 없음 — 검수 대상)") + ". 판정은 데이터명·키워드·설명과 72개 판정문의 의미 유사도와 용어 사전 일치로 했습니다.")
            table = p[["category", "similarity", "result", "evidence"]].head(6).rename(columns={"category": "카테고리", "similarity": "점수", "result": "결과", "evidence": "근거"})
            return {"text": text, "facts": {"연결 칸": len(lk)}, "table": table, "nav": {"org": city, "view2": "우리 시 진단", "diag_sub": "칸·데이터 근거"}}
        if not category:
            return {"text": "어느 카테고리인지 알려 주세요. 예) 「회복력 × 안전·보안 왜 보강 필요야?」", "facts": {}}
        d = self.data["diagnosis"]; row = d[d["city"].eq(city) & d["category"].eq(category)]
        if row.empty: return {"text": f"「{category}」 카테고리를 찾지 못했습니다.", "facts": {}}
        r = row.iloc[0]; n = self.data["needs"]; n = n[n["city"].eq(city) & n["category"].eq(category)]
        why = {"충족": "필요 데이터 종류를 충족 기준(2/3) 이상 갖췄습니다", "보강 필요": "필요 데이터 일부만 갖춰 빠진 종류를 채워야 합니다", "확보 검토": "필요 데이터 종류를 하나도 갖추지 못해 새로 확보를 검토해야 합니다"}[r["status"]]
        missing = n[n["held"].eq(0)]["need_name"].head(3).tolist()
        text = (f"{city} 「{category}」는 **{r['status']}**입니다. 필요 데이터 {int(r['need_count'])}종 중 {int(r['held_count'])}종을 갖췄고 연결 데이터는 {int(r['linked_count'])}건입니다. {why}."
                + (f" 없는 필요 데이터: {', '.join(missing)}." if missing else ""))
        table = n[["need_name", "held", "best_match", "match_similarity"]].rename(columns={"need_name": "필요 데이터(KSA 지표)", "held": "보유", "best_match": "가장 비슷한 보유 데이터", "match_similarity": "유사도"})
        table["보유"] = table["보유"].map({1: "있음", 0: "없음"})
        return {"text": text, "facts": {"필요": int(r["need_count"]), "보유": int(r["held_count"]), "연결": int(r["linked_count"])}, "table": table,
                "nav": {"org": city, "view2": "우리 시 진단", "diag_sub": "현황", "diag_issue": category.split(" × ")[1]}}

    def _compare_frames(self, my: str, other: str):
        from city_compare import load, long_links
        items, cells, _ = load(); links = long_links(items)
        def share(city):
            l = links[links["시"].eq(city)]; n = max(int(items["시"].eq(city).sum()), 1)
            return l.groupby("칸").size() / n * 100, n, l
        a, na, la = share(my); b, nb, lb = share(other)
        df = cells.set_index("code")[["goal", "issue", "ksa"]].copy()
        df["my"] = a.reindex(df.index).fillna(0); df["other"] = b.reindex(df.index).fillna(0); df["diff"] = (df["my"] - df["other"]).round(1)
        df["my_n"] = la.groupby("칸").size().reindex(df.index).fillna(0).astype(int); df["other_n"] = lb.groupby("칸").size().reindex(df.index).fillna(0).astype(int)
        return df, na, nb, items, lb

    def _pair(self, my: str, other: str):
        """두 시 비교 공통 계산: 이슈별 비중 차이, 칸 단독 보유, 발굴 후보(KSA 지표 칸 중 비교 시보다 적은 칸)."""
        df, na, nb, items, lb = self._compare_frames(my, other)
        iss = df.groupby("issue")[["my", "other"]].sum(); iss["d"] = (iss["my"] - iss["other"]).round(1)
        hi = iss[iss["d"] >= 1].sort_values("d", ascending=False).head(3)   # 1%p 미만 차이는 「뚜렷한 차이 없음」으로 봄
        lo = iss[iss["d"] <= -1].sort_values("d").head(3)
        cand = df[(df["other_n"] > 0) & (df["diff"] < 0) & (df["ksa"] == "Y")].copy()
        cand["o"] = (cand["my_n"] > 0).astype(int); cand = cand.sort_values(["o", "diff"])
        mine = set(items[items["시"].eq(my)]["이름키"])
        rows = []
        for code, r in cand.head(5).iterrows():
            ex = lb[(lb["칸"] == code) & (~lb["이름키"].isin(mine))]["데이터명"].drop_duplicates().head(2).tolist()
            rows.append({"카테고리": f"{r['goal']} × {r['issue']}", f"{my}": int(r["my_n"]), f"{other}": int(r["other_n"]), "차이(%p)": r["diff"], "예상 데이터": " · ".join(ex) or "-"})
        return {"df": df, "na": na, "nb": nb, "iss": iss, "hi": hi, "lo": lo, "cand": cand, "rows": pd.DataFrame(rows),
                "fa": int((df["my_n"] > 0).sum()), "fb": int((df["other_n"] > 0).sum()),
                "only_my": int(((df["ksa"] == "Y") & (df["my_n"] > 0) & (df["other_n"] == 0)).sum()),   # 「비교·발굴」 탭 기본값(KSA 지표 칸)과 같은 기준
                "only_other": int(((df["ksa"] == "Y") & (df["my_n"] == 0) & (df["other_n"] > 0)).sum())}

    @staticmethod
    def _pair_text(my: str, other: str, p: dict, lead: str, n_show: int) -> str:
        """두괄식(결론 한 문장) + 개조식(규모·잘 수집하는 구간·부족한 구간·발굴 대상·다음 조치)."""
        hi, lo, rows, cand = p["hi"], p["lo"], p["rows"], p["cand"]
        strong = "".join(f"「{k}」" for k in hi.index[:2])
        first = f"「{rows.iloc[0]['카테고리']}」 등 {len(cand)}개 카테고리" if len(rows) else ""
        if lead == "discover":
            head = (f"{other} 대비 {my}의 발굴 대상은 {first}입니다." if len(rows) else f"{other} 대비 {my}에 발굴할 카테고리는 없습니다.")
            head += (f" {strong} 구간은 {other}보다 잘 수집하고 있습니다." if len(hi) else "")
        else:
            head = (f"{my}는 {other}보다 {strong} 구간을 잘 수집하고 있고, " if len(hi) else f"{my}가 {other}보다 뚜렷하게 많이 수집한 구간은 없고, ")
            head += (f"발굴 대상은 {first}입니다." if len(rows) else "발굴할 카테고리는 없습니다.")
        L = [f"**{head}**", ""]
        L.append(f"- **수집 규모**: {my} {p['na']:,}건 · 매핑 {p['fa']}/72칸 ｜ {other} {p['nb']:,}건 · 매핑 {p['fb']}/72칸")
        L.append("- **잘 수집하는 구간**: " + (", ".join(f"{k}({v:+.1f}%p)" for k, v in hi["d"].items()) if len(hi) else "뚜렷한 차이(1%p 이상) 없음")
                 + (f" · KSA 지표 칸 중 {my}에만 있는 칸 {p['only_my']}개" if p["only_my"] else ""))
        L.append("- **부족한 구간**: " + (", ".join(f"{k}({v:+.1f}%p)" for k, v in lo["d"].items()) if len(lo) else "뚜렷한 차이(1%p 이상) 없음")
                 + (f" · KSA 지표 칸 중 {other}에만 있는 칸 {p['only_other']}개" if p["only_other"] else ""))
        if len(rows):
            L.append(f"- **발굴 대상**(KSA 지표가 있는 칸 중 {other}보다 적은 칸 {len(cand)}개, 상위 {min(n_show, len(rows))}개):")
            for i, r in enumerate(rows.head(n_show).itertuples(index=False), 1):
                ex = r[4]
                L.append(f"   {i}. 「{r[0]}」 — {my} {r[1]}건 / {other} {r[2]}건(비중 {r[3]:+.1f}%p)" + (f" · 예상 데이터: {ex}" if ex != "-" else ""))
            L.append(f"- **다음 조치**: 「{rows.iloc[0]['카테고리']}」부터 확보를 검토하고, 내부에 있는 데이터는 도우미 「데이터 업로드」에서 엑셀로 추가하면 다시 진단됩니다.")
        L.append("")
        L.append("※ %p: 각 시 전체 목록 중 해당 이슈·칸에 연결된 비중의 차이. 목록 규모가 달라 건수가 비슷해도 비중이 낮으면 발굴 대상으로 봅니다.")
        return "\n".join(L)

    def compare(self, my: str, other: str | None) -> dict:
        if not other: return {"text": ASK_OTHER, "facts": {}, "await": "compare"}
        if other not in (allowed := self.allowed_cities()): return {"text": outside_text(other, allowed), "facts": {}}
        p = self._pair(my, other)
        text = self._pair_text(my, other, p, "compare", 3)
        table = p["iss"].reset_index().rename(columns={"issue": "이슈", "my": f"{my} 구성비(%)", "other": f"{other} 구성비(%)", "d": "차이(%p)"}).round(1).sort_values("차이(%p)")
        return {"text": text, "facts": {"my_n": p["na"], "other_n": p["nb"], "my_map": p["fa"], "other_map": p["fb"]}, "table": table,
                "nav": {"view2": "비교·발굴", "my_city": my, "cmp_city": other, "cc_view": "많은 곳·적은 곳·발굴 대상"},
                "followups": [f"{other}보다 부족한 분야 채우려면?"]}

    def discover_peers(self, my: str, category: str | None = None) -> dict:
        """비교 시 없이 「다른 기관」 기준: 우리 시는 적고(2건 이하) 다른 기관은 많이 가진 칸 + 다른 기관이 쓰는 데이터.
        다른 기관 = 주관기관 4개 시 + 목록을 올린 기관만(12-03: 시 75곳 자료로 답하던 것을 막음)."""
        from city_compare import load, long_links
        items, cells, _ = load(); items = items[items["시"].isin(self.allowed_cities())]; links = long_links(items); n = items["시"].nunique()
        held = links.drop_duplicates(["시", "칸"]).groupby("칸").size() / n
        mine = links[links["시"].eq(my)].groupby("칸").size()
        df = cells.set_index("code")[["goal", "issue", "ksa"]].copy(); df["rate"] = (held.reindex(df.index).fillna(0) * 100).round(0); df["my_n"] = mine.reindex(df.index).fillna(0).astype(int)
        df["cat"] = df["goal"] + " × " + df["issue"]
        cand = df[df["cat"].eq(category)] if category else df[(df["ksa"] == "Y") & (df["my_n"] <= 2) & (df["rate"] >= 25)].sort_values("rate", ascending=False)
        mykeys = set(items[items["시"].eq(my)]["이름키"]); others = links[(links["시"] != my) & (~links["이름키"].isin(mykeys))]
        rows = []
        for code, r in cand.head(5).iterrows():
            top = others[others["칸"] == code].groupby("이름키").agg(데이터명=("데이터명", "first"), 시수=("시", "nunique")).sort_values("시수", ascending=False).head(3)
            rows.append({"카테고리": r["cat"], f"{my} 건수": int(r["my_n"]), "보유 기관 비율(%)": int(r["rate"]), "다른 기관이 쓰는 데이터": " · ".join(f"{a}({b}곳)" for a, b in zip(top["데이터명"], top["시수"])) or "-"})
        table = pd.DataFrame(rows)
        if table.empty: return {"text": f"**{my}에서 다른 기관보다 눈에 띄게 적은 카테고리는 없습니다.**", "facts": {}}
        head = table.iloc[0]
        if category:
            L = [f"**{my} 「{category}」 연결 데이터는 {int(head[f'{my} 건수'])}건이고, {n}개 기관 중 {int(head['보유 기관 비율(%)'])}%가 이 칸 데이터를 갖고 있습니다.**", ""]
        else:
            L = [f"**다른 기관 {n - 1}곳(주관기관 등)과 비교하면 {my}의 발굴 대상은 「{head['카테고리']}」 등 {len(cand)}개 카테고리입니다.**", "",
                 f"- **기준**: KSA 지표가 있는 칸 중 {my}는 2건 이하이고, 기관 25% 이상이 보유한 칸",
                 f"- **발굴 대상**(상위 {len(table)}개):"]
        for i, r in enumerate(table.itertuples(index=False), 1):
            L.append(f"   {i}. 「{r[0]}」 — {my} {r[1]}건 · 보유 기관 {r[2]}%" + (f" · 다른 기관이 쓰는 데이터: {r[3]}" if r[3] != "-" else ""))
        L.append("- **다음 조치**: 내부에 같은 데이터가 있으면 도우미 「데이터 업로드」에서 엑셀로 추가하면 다시 진단됩니다.")
        return {"text": "\n".join(L), "facts": {"발굴": len(cand)}, "table": table, "nav": {"org": my, "view2": "우리 시 진단", "diag_sub": "확보 우선순위"}}

    def discover(self, my: str, other: str | None, category: str | None = None) -> dict:
        if not other: return self.discover_peers(my, category)
        if other not in (allowed := self.allowed_cities()): return {"text": outside_text(other, allowed), "facts": {}}
        p = self._pair(my, other); table = p["rows"]
        if table.empty:
            return {"text": self._pair_text(my, other, p, "discover", 5), "facts": {}, "nav": {"view2": "비교·발굴", "my_city": my, "cmp_city": other, "cc_view": "많은 곳·적은 곳·발굴 대상"}}
        return {"text": self._pair_text(my, other, p, "discover", 5), "facts": {"발굴": len(p["cand"])}, "table": None,  # 발굴 목록은 본문 개조식에 이미 있음
                "nav": {"view2": "비교·발굴", "my_city": my, "cmp_city": other, "cc_view": "많은 곳·적은 곳·발굴 대상"},
                "followups": [f"{table.iloc[0]['카테고리']} 왜 이 상태야?", "데이터목록 엑셀 반영해줘"]}

    def _status_of(self, city, cat):
        d = self.data["diagnosis"]; r = d[d["city"].eq(city) & d["category"].eq(cat)]
        return r.iloc[0]["status"] if len(r) else "그 상태"


# ───────────── LLM(로컬 Kanana) ─────────────
def _chat(messages: list[dict], num_predict: int, timeout: int = 120) -> str:
    body = {"model": LLM_MODEL, "messages": messages, "stream": False, "options": {"temperature": 0, "num_predict": num_predict, "num_thread": LLM_THREADS}}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()


def llm_pick_tool(q: str) -> str | None:
    sys_msg = ("당신은 지방정부 데이터 진단 도우미의 기능 분류기입니다. 질문을 보고 아래 영문 라벨 하나만 답하세요.\n"
               "status=우리 시 현황·상태·우선순위, evidence=특정 카테고리나 데이터가 왜 그 상태인지 근거, compare=다른 시와 비교, "
               "discover=다른 시보다 부족한 분야와 확보할 데이터, apply=엑셀 데이터목록 업로드·반영, report=보고서 만들기, none=해당 없음")
    try:
        out = _chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": q}], 6, 20).lower()
    except Exception:
        return None
    for t in TOOLS:
        if t in out:
            return t
    return None


NUM = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
KNUM = re.compile(r"(한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|스무|절반|대부분)\s*(개|곳|건|종|칸|가지)")


def _nums(s: str) -> list[str]:
    return sorted(x.replace(",", "") for x in NUM.findall(s))


def polish(text: str, timeout: int | None = None) -> tuple[str, bool, float]:
    """규칙 문장을 LLM이 자연스럽게 다듬는다. 새 숫자가 생기면 버린다. (문장, 채택 여부, 초)"""
    t0 = time.time()
    try:
        out = _chat([{"role": "system", "content": "다음 안내문을 공무원에게 설명하듯 2~3문장으로 쉽게 다시 쓰세요. 숫자·기관명·카테고리 이름은 그대로 쓰고 새 숫자나 사실을 추가하지 마세요."},
                     {"role": "user", "content": re.sub(r"\*\*", "", text)}], 220, timeout or LLM_TIMEOUT)
    except Exception:
        return text, False, time.time() - t0
    names = set(re.findall(r"「([^」]+)」", text))
    src, got = _nums(text), _nums(out)
    ok = (bool(out) and len(out) > 20 and set(got) <= set(src) and len(got) >= max(1, len(src) // 2)
          and not KNUM.search(out) and all(n in out for n in names if len(n) >= 2))
    return (out if ok else text), ok, time.time() - t0


def load_cities75() -> list[str]:
    items = pd.read_csv(APP / "city_compare_data" / "items.csv", encoding="utf-8-sig", usecols=["시"], dtype=str)
    return sorted(items["시"].dropna().unique().tolist())
