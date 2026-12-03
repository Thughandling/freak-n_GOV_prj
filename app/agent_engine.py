"""규칙 기반 분석 에이전트(LLM 목업).

외부 LLM이나 API 키 없이 질문의 핵심어·지방정부·카테고리·데이터 이름을 판별하고,
CSV 분석 결과와 정해진 계산 규칙으로 답변·표·그래프·지도를 만든다.
직전 질문의 지방정부·카테고리를 기억해 "그럼 양산시는?", "이 카테고리 필요 데이터는?" 같은 후속 질문에 답한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis import (
    ALL_CITIES,
    BASE_RATIO,
    BASE_THRESHOLD,
    CITIES,
    SELECTED_DATA_COLOR,
    ranked_diagnosis,
    scenario_calculation,
    score_bar_data,
    status_cell,
    status_map,
    status_zoom,
)
from category_map import full_map_svg
from data_access import GOALS, ISSUES
from validation_metrics import MODELS, diagnosis_scores, model_scores


@dataclass
class AgentAnswer:
    text: str
    table: pd.DataFrame | None = None
    chart: pd.DataFrame | None = None
    image: str | None = None
    followups: list[str] = field(default_factory=list)
    source: str = "데이터 관리 목록 · 72개 카테고리 판정·진단 결과"


EXPLAIN_CUES = ["란", "이란", "뭐", "무엇", "뜻", "의미", "정의", "설명", "어떻게", "계산", "산출", "방법", "기준이"]
FOLLOW_FILLERS = ["그럼", "그러면", "그리고", "또", "는요", "은요", "는", "은", "도", "의", "요", "경우", "결과", "어때", "어떄", "어떻게돼", "?", "!", ".", ","]

FAQ = [
    (
        ["공백지수"],
        "**공백지수**는 카테고리별로 `1 − 보유 비율`로 계산합니다(0~1).\n\n"
        "- 보유 비율 = 보유한 필요 데이터 종류 수 ÷ 자문으로 확정한 필요 데이터 종류 수(건수가 아닌 **종류** 비율)\n"
        "- 0이면 필요 데이터를 모두 보유, 1이면 하나도 없는 상태입니다.\n"
        "- 건수 대신 비율을 쓰기 때문에 시별 데이터 규모 차이의 영향을 받지 않습니다.",
    ),
    (
        ["충족도", "충족인정"],
        "**데이터 충족도**는 진단 대상 카테고리 중 **확보** 상태인 카테고리의 비율입니다.\n\n"
        "- 확보: 보유 비율 ≥ 충족 인정 비율(예: 2/3)\n- 부족: 0 < 보유 비율 < 충족 인정 비율\n- 누락: 보유 비율 = 0\n\n"
        "충족 인정 비율은 설명용 가정값이며 전문가 자문으로 확정합니다.",
    ),
    (
        ["판정문"],
        "**72개 판정문**은 카테고리마다 \"이 카테고리에 해당하는가\"를 묻는 기준 문장입니다.\n\n"
        "- ISO 37101의 칸별 질문(표 2~13), 이슈 설명(4.6), 목표 정의(4.5)를 합쳐 같은 이슈의 여섯 목표를 구분합니다.\n"
        "- 예: 복지 × 이동성(이동서비스) — \"교통약자를 포함한 모든 주민이 복지 서비스에 접근할 수 있도록 이동 서비스를 제공하는가\"\n"
        "- 착수 후 1차 자문에서 72개 판정문과 카테고리별 용어 사전을 확정합니다.",
    ),
    (
        ["인코더", "임베딩", "SBERT", "E5", "BGE"],
        "**문장 임베딩 인코더**는 문장의 의미를 숫자 벡터로 바꿔 유사도를 계산하는 언어모델입니다(문장을 새로 만들지 않는 BERT 계열).\n\n"
        "| 후보 | 입력 한도·사용 허가 | 특장점 |\n|---|---|---|\n"
        "| SBERT 다국어 | 128토큰, Apache-2.0 | 가볍고 빨라 사무용 PC에서도 실행 |\n"
        "| multilingual-E5 | 512토큰, MIT | 검색용 학습, 판정문과 데이터 설명 대응에 강함 |\n"
        "| BGE-M3 | 8192토큰, MIT | 긴 입력, 항목이 많은 목록도 나누지 않고 처리 |\n\n"
        "같은 조정용 표본과 정답으로 비교해 1종을 선정합니다.",
    ),
    (
        ["다중매핑", "매핑", "재분류"],
        "**다중 매핑**은 데이터 1건을 근거 있는 여러 카테고리에 연결하는 방식입니다(다층 후보 탐색 3단계).\n\n"
        "1. 후보 카테고리 찾기: 인코더 유사도 상위 k개 + 용어 사전 일치 카테고리\n"
        "2. 유사도로 연결: 후보 판정문과 코사인 유사도를 계산해 기준값 이상이면 연결\n"
        "3. 검수: 기준값 근처와 사전으로만 후보가 된 카테고리만 사람이 확인\n\n"
        "연결마다 근거 항목과 판정문을 남겨 결과를 설명합니다.",
    ),
    (
        ["기준값", "검수구간", "코사인"],
        "**기준값과 검수 구간**\n\n"
        "- 코사인 유사도 = A·B ÷ (‖A‖ × ‖B‖), 1에 가까울수록 뜻이 가깝습니다(A 입력 문장 벡터, B 판정문 벡터).\n"
        "- 기준값(예: 0.70) 이상이면 연결, 검수 구간(예: 0.60~0.80)은 사람이 확인합니다.\n"
        "- 두 값은 설명용 가정값이며 모델별로 조정용 표본의 정밀도·재현율 균형점에서 정하고 자문으로 확정합니다.",
    ),
    (
        ["우선순위"],
        "**확보 우선순위**는 `공백지수 × 정책 중요도(자문 등급 상3·중2·하1)` 순으로 정합니다.\n\n"
        "중요도와 확보 가능성(부서 회신)을 교차해 네 가지로 구분합니다.\n\n"
        "| 구분 | 정책 중요도 | 확보 가능성 |\n|---|---|---|\n| 즉시 확보 | 상 | 높음 |\n| 협의 후 확보 | 상 | 낮음 |\n| 연계 검토 | 중·하 | 높음 |\n| 중장기 검토 | 중·하 | 낮음 |",
    ),
    (
        ["보강필요", "보강", "확보검토", "판정상태"],
        "**진단 상태**는 카테고리마다 필요 데이터 종류를 몇 가지 갖췄는지로 정합니다(데이터 값은 보지 않음).\n\n"
        "- **충족**: 필요 데이터 종류를 충족 기준(예: 3종 중 2종) 이상 갖춤\n"
        "- **보강 필요**: 일부만 갖춤 — 데이터가 적거나 한 종류에 치우침, 갱신 시점 불명·시 전체 단위뿐(활용성 부족)이면 보강 안내\n"
        "- **확보 검토**: 갖춘 종류가 없음 — 새로 확보할 대상",
    ),
    (
        ["ISO37101", "37101", "6대목표", "12대이슈", "72개"],
        "**ISO 37101**은 지역사회 지속가능발전 경영시스템 국제표준(KS X ISO 37101)입니다.\n\n"
        "- 원문 4.6.1은 6대 목표와 12대 이슈를 반복해서 교차 분석하도록 요구합니다.\n"
        "- 6대 목표: 복지, 매력, 사회적 통합, 환경보전 및 개선, 책임있는 자원 사용, 회복력\n"
        "- 12대 이슈를 교차한 **72개 카테고리**를 분류 단위로 삼아 데이터가 기여하는 정책 위치를 판정합니다.",
    ),
    (
        ["검증", "평가지표"],
        "**검증 방안**은 정량 검증과 기술 검증으로 나뉩니다.\n\n"
        "| 대상 | 지표 | 목표값(제안) |\n|---|---|---|\n"
        "| 모델 선정 | 다중 매핑 F1 | 0.80 이상 |\n| 분류 | 판정 정확도(혼동행렬) | 90% 이상 |\n"
        "| 분류 | 재현율 · ROC·AUC | 0.85 이상 |\n| 진단 | 진단 일치율(3 × 3 혼동행렬) | 80% 이상 |\n"
        "| 진단 | 공백지수 RMSE · R² | 0.15 이하 · 0.70 이상 |\n| 활용 | 보유 확인 업무 소요시간 | 30% 이상 감소 |\n\n"
        "별도 검증용 표본, 재표본추출 95% 신뢰구간, 키워드 일치 대비 맥니마 검정, 분석단계별 전문가 자문으로 확인합니다.",
    ),
    (
        ["중복"],
        "**부서 간 중복 관리 후보**는 같은 시의 서로 다른 부서 데이터 쌍을 데이터명·개요·항목명 메타정보 유사도로 비교해 찾습니다.\n\n"
        "- 기준값 이상 쌍은 후보와 근거를 보고서에 표시합니다.\n- 최종 결정은 담당자가 하고, 그 결정으로 후보 정밀도를 측정합니다.",
    ),
]


def _norm(value: object) -> str:
    return str(value).replace(" ", "").replace("×", "").replace("x", "").upper()


def issue_key(issue: str) -> str:
    return _norm(issue.split("(")[0].split("·")[0])


def detect_city(question: str) -> str | None:
    q = question.replace(" ", "")
    for name in CITIES:
        if name in q or name.replace("시", "") + "시" in q:
            return name
    return None


def _city_only_followup(question: str) -> str | None:
    city = detect_city(question)
    if city is None:
        return None
    rest = question.replace(" ", "").replace(city, "")
    for word in FOLLOW_FILLERS:
        rest = rest.replace(word, "")
    return city if len(rest) <= 1 else None


class AgentEngine:
    def __init__(self, data: dict[str, object], context: dict, default_city: str) -> None:
        self.data = data
        self.context = context
        self.default_city = default_city if default_city in CITIES else "구리시"
        self.inventory: pd.DataFrame = data["inventory"]  # type: ignore[assignment]
        self.pairs: pd.DataFrame = data["pairs"]  # type: ignore[assignment]
        self.needs: pd.DataFrame = data["needs"]  # type: ignore[assignment]
        self.diagnosis: pd.DataFrame = data["diagnosis"]  # type: ignore[assignment]
        self.duplicates: pd.DataFrame = data["duplicates"]  # type: ignore[assignment]
        self.validation: pd.DataFrame = data["validation"]  # type: ignore[assignment]
        self.diagnosis_check: pd.DataFrame = data["diagnosis_check"]  # type: ignore[assignment]
        self.work_time: pd.DataFrame = data["work_time"]  # type: ignore[assignment]

    # ------------------------------------------------------------------ 공통
    def answer(self, question: str) -> AgentAnswer:
        follow_city = _city_only_followup(question)
        if follow_city and self.context.get("last_question"):
            previous = str(self.context["last_question"])
            old_city = detect_city(previous)
            question = previous.replace(old_city, follow_city) if old_city else f"{follow_city} {previous}"
        # 사이드바 지방정부가 바뀌면 대화의 기준 시도 새로 잡는다
        if self.context.get("default") != self.default_city:
            self.context["default"] = self.default_city
            self.context["city"] = None
        self.city = detect_city(question) or self.context.get("city") or self.default_city
        self.q = _norm(question)
        answer = self._route(question)
        answer.followups = [item for item in answer.followups if _norm(item) != _norm(question)]
        self.context["city"] = self.city
        self.context["last_question"] = question
        return answer

    def _route(self, question: str) -> AgentAnswer:
        q = self.q
        if any(token in q for token in ["안녕", "도움", "무엇을할수", "뭘할수", "뭐할수", "사용법", "어떤질문"]):
            return self.help()
        explain = any(cue in question.replace(" ", "") for cue in EXPLAIN_CUES)
        if explain:
            for keys, text in FAQ:
                if any(_norm(key) in q for key in keys):
                    return AgentAnswer(text, followups=self._faq_followups(keys[0]), source="제안서 Ⅳ.1.13 분류·진단 방법(방법 설명)")
        if any(token in q for token in ["정확도", "성능", "ROC", "AUC", "F1", "혼동행렬", "RMSE", "결정계수", "R²", "일치율", "모델비교", "어떤모델", "선정모델", "검증결과", "소요시간"]):
            return self.validation_summary()
        if "공통" in q:
            return self.common_gaps()
        if any(token in q for token in ["비교", "4개시", "시별", "지방정부별", "전체시"]):
            return self.compare_cities()
        if "반영률" in q:
            return self.scenario(question)
        if any(token in q for token in ["우선순위", "가장높", "1위", "가장시급", "먼저확보", "시급"]):
            return self.priority()
        for group in ["즉시확보", "협의후확보", "연계검토", "중장기"]:
            if group in q:
                return self.group_list(group)
        if any(token in q for token in ["중복"]):
            return self.duplicate_list()
        if any(token in q for token in ["기준값", "낮추", "높이", "완화", "충족인정", "시나리오", "반영률"]):
            return self.scenario(question)
        context_category = any(token in question for token in ["이 카테고리", "그 카테고리", "해당 카테고리"]) and self.context.get("category")
        goal_match = [goal for goal in GOALS if _norm(goal) in q]
        issue_match = [iss for iss in ISSUES if issue_key(iss) in q]
        if (goal_match and issue_match) or context_category:
            if context_category and not (goal_match and issue_match):
                goal, iss = self.context["category"]
            else:
                goal, iss = goal_match[0], issue_match[0]
            return self.category_detail(goal, iss)
        data_row = self._match_data(question)
        if data_row is not None:
            return self.data_detail(data_row)
        if "확보 검토" in q:
            return self.status_list("확보 검토")
        if "보강 필요" in q:
            return self.status_list("보강 필요")
        if goal_match:
            return self.goal_summary(goal_match[0])
        if issue_match:
            return self.issue_summary(issue_match[0])
        dept = self._match_dept(q)
        if dept:
            return self.dept_summary(dept)
        if any(token in q for token in ["몇건", "몇개", "데이터수", "규모", "수집", "현황", "요약", "종합"]):
            return self.overview()
        if not explain:
            for keys, text in FAQ:
                if any(_norm(key) in q for key in keys):
                    return AgentAnswer(text, followups=self._faq_followups(keys[0]), source="제안서 Ⅳ.1.13 분류·진단 방법(방법 설명)")
        return AgentAnswer(
            "질문을 정확히 이해하지 못했습니다. 이 POC 에이전트는 외부 LLM 없이 분석 결과만 조회하므로, 아래처럼 "
            "**지방정부·카테고리·데이터 이름**이나 **진단 용어**를 넣어 질문해 주세요.\n\n"
            "- 확보 우선순위가 가장 높은 카테고리는?\n- 회복력 × 공동체 인프라 진단 결과\n- 경로당 현황 분류 근거\n- 4개 시 충족도 비교\n- 공백지수는 어떻게 계산해?",
            followups=["확보 우선순위가 가장 높은 카테고리는?", "4개 시 충족도 비교해줘", "공백지수는 어떻게 계산해?"],
        )

    def _faq_followups(self, key: str) -> list[str]:
        mapping = {
            "공백지수": ["확보 우선순위가 가장 높은 카테고리는?", "확보 검토 카테고리만 보여줘"],
            "충족도": ["4개 시 충족도 비교해줘", "충족 인정 비율을 0.5로 낮추면?"],
            "판정문": ["교통약자 이동지원 운행내역 분류 근거는?", "다중 매핑은 어떻게 해?"],
            "인코더": ["모델 성능 비교 결과는?", "기준값은 어떻게 정해?"],
            "다중매핑": ["교통약자 이동지원 운행내역 분류 근거는?", "판정문이란?"],
            "기준값": ["보유 판정 기준값을 0.65로 낮추면?", "모델 성능 비교 결과는?"],
            "우선순위": ["확보 우선순위가 가장 높은 카테고리는?", "즉시 확보 대상은?"],
            "보강필요": ["확보 우선순위가 가장 높은 카테고리는?", "4개 시 충족도 비교해줘"],
            "ISO37101": ["회복력 목표 현황 알려줘", "이동성 이슈 현황 알려줘"],
            "검증": ["모델 성능 비교 결과는?", "진단 일치율은?"],
            "중복": ["부서 간 중복 후보는?", "보강 필요는 어떤 뜻이야?"],
        }
        return mapping.get(key, ["확보 우선순위가 가장 높은 카테고리는?"])

    def _city_frames(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        diag = self.diagnosis[self.diagnosis["city"].eq(self.city)]
        ranked = ranked_diagnosis(self.diagnosis, self.city)
        return diag, ranked, ranked[ranked["rank"].gt(0)]

    def _match_dept(self, q: str) -> str | None:
        depts = self.inventory.loc[self.inventory["city"].eq(self.city), "dept"].unique().tolist()
        found = [dept for dept in depts if _norm(dept) in q or _norm(dept.replace("과", "")) in q and len(dept) > 3]
        return max(found, key=len) if found else None

    def _match_data(self, question: str) -> pd.Series | None:
        city_inventory = self.inventory[self.inventory["city"].eq(self.city)]
        q = _norm(question)
        names = city_inventory["name"].astype(str)
        exact = city_inventory[names.map(lambda value: _norm(value) in q)]
        if exact.empty:
            exact = city_inventory[names.map(lambda value: len(_norm(value.split(" (")[0])) >= 4 and _norm(value.split(" (")[0]) in q)]
        if not exact.empty:
            return exact.assign(name_len=exact["name"].str.len()).sort_values(["name_len", "link_count"], ascending=False).iloc[0]
        best, best_score = None, 0.0
        for row in city_inventory.drop_duplicates("name").itertuples():
            tokens = [token for token in str(row.name).split(" (")[0].split() if len(token) >= 2]
            if len(tokens) < 2:
                continue
            hit = sum(_norm(token) in q for token in tokens) / len(tokens)
            if hit > best_score or (hit == best_score and best is not None and row.link_count > best.link_count):
                best, best_score = row, hit
        if best is not None and best_score >= 0.66:
            return city_inventory[city_inventory["data_id"].eq(best.data_id)].iloc[0]
        return None

    # ------------------------------------------------------------------ 의도별 답변
    def help(self) -> AgentAnswer:
        return AgentAnswer(
            f"안녕하세요. 지속가능발전 데이터 분류·진단 결과를 조회하는 POC 에이전트입니다(현재 기준 **{self.city}**, 질문에 양산시처럼 넣으면 바뀝니다).\n\n"
            "- **조회**: 확보 우선순위, 누락·부족 카테고리, 즉시 확보 대상, 4개 시 비교, 공통 공백\n"
            "- **근거 검색**: 카테고리 진단(예: 회복력 × 이동성), 데이터 분류 근거(예: 경로당 현황), 부서·목표·이슈별 현황\n"
            "- **판정·검증**: 충족·보강 필요·확보 검토 기준, 부서 간 중복 후보, 모델 검증(정답 표본 확정 후)\n"
            "- **시나리오**: 보유 판정 기준값·충족 인정 비율 변경\n- **용어 설명**: 공백지수, 판정문, 인코더, 다중 매핑 등",
            followups=["확보 우선순위가 가장 높은 카테고리는?", "4개 시 충족도 비교해줘", "공백지수는 어떻게 계산해?"],
        )

    def overview(self) -> AgentAnswer:
        inv = self.inventory[self.inventory["city"].eq(self.city)]
        diag, _, _ = self._city_frames()
        links = int(self.pairs[self.pairs["city"].eq(self.city) & self.pairs["linked"].eq(1)].shape[0])
        source = inv["source"].value_counts()
        counts = diag["status"].value_counts()
        text = (
            f"**{self.city} 종합 현황**입니다.\n\n"
            f"- 수집 데이터 **{len(inv):,}건**(포털 {source.get('공공데이터포털', 0)}, KOSIS {source.get('KOSIS', 0)}, 경기데이터드림 {source.get('경기데이터드림', 0)}, 내부 {source.get('내부', 0)}), 분류 보류 {int(inv['hold'].sum())}건\n"
            f"- 72개 카테고리 연결 **{links:,}건**(건당 {links / len(inv):.1f}개)\n"
            f"- 데이터 충족도 **{counts.get('충족', 0) / 72 * 100:.0f}%**: 충족 {counts.get('충족', 0)} · 보강 필요 {counts.get('보강 필요', 0)} · 확보 검토 {counts.get('확보 검토', 0)}"
        )
        chart = inv.groupby("domain").size().rename("데이터_건").reset_index().rename(columns={"domain": "구분"})
        return AgentAnswer(text, chart=chart, followups=["확보 우선순위가 가장 높은 카테고리는?", "회복력 목표 현황 알려줘", "4개 시 충족도 비교해줘"])

    def priority(self) -> AgentAnswer:
        diag, ranked, ranked_gap = self._city_frames()
        top = ranked_gap.head(5)
        first = top.iloc[0]
        self.context["category"] = (str(first["goal"]), str(first["issue"]))
        text = (
            f"{self.city} 기준 확보 우선순위 1위는 **{first['category']}** 카테고리입니다. "
            f"공백지수 {first['gap_index']:.2f}, 정책 중요도 {first['importance']}, 확보 구분은 {first['priority_group']}입니다."
        )
        table = top[["rank", "category", "status", "gap_index", "importance", "priority_group"]].copy()
        table.columns = ["순위", "카테고리", "상태", "공백지수", "중요도", "확보 구분"]
        table["공백지수"] = table["공백지수"].round(2)
        image = status_map(diag, [(r.goal, r.issue) for r in top.itertuples()], (str(first["goal"]), str(first["issue"])))
        others = [c for c in CITIES if c != self.city]
        return AgentAnswer(text, table=table, image=image, followups=["이 카테고리 필요 데이터는?", f"그럼 {others[0]}는?", "즉시 확보 대상은?"])

    def status_list(self, status: str) -> AgentAnswer:
        diag, ranked, ranked_gap = self._city_frames()
        subset = ranked_gap[ranked_gap["status"].eq(status)].head(10)
        text = f"{self.city}의 {status} 카테고리는 **{int(diag['status'].eq(status).sum())}곳**입니다. 확보 우선순위 상위 10곳을 표시합니다."
        table = subset[["rank", "category", "need_count", "held_count", "importance", "priority_group", "action"]].copy()
        table.columns = ["순위", "카테고리", "필요 데이터", "보유", "중요도", "확보 구분", "확보 조치"]
        if not subset.empty:
            self.context["category"] = (str(subset.iloc[0]["goal"]), str(subset.iloc[0]["issue"]))
        return AgentAnswer(text, table=table, followups=["이 카테고리 필요 데이터는?", "공통 공백은?", "부족 카테고리만 보여줘" if status == "확보 검토" else "확보 검토 카테고리만 보여줘"])

    def group_list(self, group_key: str) -> AgentAnswer:
        group = {"즉시확보": "즉시 확보", "협의후확보": "협의 후 확보", "연계검토": "연계 검토", "중장기": "중장기 검토"}[group_key]
        _, _, ranked_gap = self._city_frames()
        subset = ranked_gap[ranked_gap["priority_group"].eq(group)].head(10)
        text = (
            f"{self.city}의 **{group}** 대상은 {int(ranked_gap['priority_group'].eq(group).sum())}개 카테고리입니다. "
            "구분은 정책 중요도와 확보 가능성(부서 회신)을 교차해 정합니다."
        )
        table = subset[["rank", "category", "status", "gap_index", "missing_core", "action"]].copy()
        table.columns = ["순위", "카테고리", "상태", "공백지수", "미보유 핵심", "확보 조치"]
        table["공백지수"] = table["공백지수"].round(2)
        return AgentAnswer(text, table=table, followups=["협의 후 확보 대상은?" if group == "즉시 확보" else "즉시 확보 대상은?", "확보 우선순위는 어떻게 정해?"])

    def duplicate_list(self) -> AgentAnswer:
        subset = self.duplicates[self.duplicates["city"].eq(self.city)]
        text = f"{self.city}의 부서 간 중복 관리 후보는 **{len(subset)}쌍**입니다. 메타정보 유사도로 후보만 제시하며 최종 결정은 담당자가 합니다."
        table = subset[["name_a", "dept_a", "name_b", "dept_b", "similarity", "status"]].copy()
        table.columns = ["데이터 A", "부서 A", "데이터 B", "부서 B", "유사도", "상태"]
        return AgentAnswer(text, table=table, followups=["보강 필요는 어떤 뜻이야?", "부서 간 중복은 어떻게 찾아?"])

    def scenario(self, question: str) -> AgentAnswer:
        numbers = [float(x) for x in re.findall(r"0\.\d+|1\.0+", question)]
        percents = [int(x) for x in re.findall(r"(\d{1,3})\s*%", question)]
        threshold, ratio, secure = BASE_THRESHOLD, BASE_RATIO, 0
        q = self.q
        if "충족인정" in q:
            ratio = next((n for n in numbers if 0.5 <= n <= 1.0), 0.5)
        elif "반영률" in q or "즉시확보" in q:
            secure = percents[0] if percents else 50
        else:
            default = 0.75 if "높이" in q else 0.65
            threshold = next((n for n in numbers if 0.5 <= n <= 0.95), default)
        diag, _, _ = self._city_frames()
        scen = scenario_calculation(self.needs[self.needs["city"].eq(self.city)], diag, secure, ratio, threshold)
        base_rate = diag["status"].eq("충족").mean() * 100
        new_rate = scen["status"].eq("충족").mean() * 100
        changes = []
        if threshold != BASE_THRESHOLD:
            changes.append(f"보유 판정 기준값 {BASE_THRESHOLD:.2f} → {threshold:.2f}")
        if ratio != BASE_RATIO:
            changes.append(f"충족 인정 비율 {BASE_RATIO:.2f} → {ratio:.2f}")
        if secure:
            changes.append(f"즉시 확보 반영률 {secure}%")
        text = (
            f"{', '.join(changes)} 조건에서 {self.city} 데이터 충족도는 **{base_rate:.0f}%에서 {new_rate:.0f}%**로 "
            f"{new_rate - base_rate:+.0f}%p 변합니다.\n\n"
            f"- 확보 {int(diag['status'].eq('충족').sum())} → {int(scen['status'].eq('충족').sum())}개, 누락 {int(diag['status'].eq('확보 검토').sum())} → {int(scen['status'].eq('확보 검토').sum())}개\n"
            "- 인코더 재판정·현업 확인·자문은 다시 반영하지 않은 민감도 결과이며, 낮은 유사도로 보유 판정된 데이터는 현업 확인으로 다시 검증해야 합니다."
        )
        chart = pd.DataFrame({"구분": ["기준", "시나리오"], "충족도_퍼센트": [base_rate, new_rate]})
        return AgentAnswer(text, chart=chart, followups=["충족 인정 비율을 0.5로 낮추면?", "즉시 확보 반영률 100%면?", "기준값은 어떻게 정해?"])

    def category_detail(self, goal: str, iss: str) -> AgentAnswer:
        diag, ranked, _ = self._city_frames()
        row = ranked[ranked["goal"].eq(goal) & ranked["issue"].eq(iss)].iloc[0]
        self.context["category"] = (goal, iss)
        linked = self.pairs[self.pairs["city"].eq(self.city) & self.pairs["category"].eq(row["category"]) & self.pairs["linked"].eq(1)]
        text = (
            f"{self.city}의 **{row['category']}** 카테고리는 **{row['status']}**입니다. 필요 데이터 {int(row['need_count'])}종 중 "
            f"{int(row['held_count'])}종을 보유해 공백지수는 {row['gap_index']:.2f}, 정책 중요도는 {row['importance']}입니다.\n\n"
            f"- 연결된 데이터 {len(linked)}건" + (f"(유사도 최고 {linked['similarity'].max():.2f}, {linked.sort_values('similarity').iloc[-1]['name']})" if not linked.empty else "") + "\n"
            f"- 확보 구분: {row['priority_group']}" + (f" · 우선순위 {int(row['rank'])}위" if int(row['rank']) > 0 else "") + "\n"
            f"- 확보 조치: {row['action']}"
        )
        detail = self.needs[self.needs["city"].eq(self.city) & self.needs["goal"].eq(goal) & self.needs["issue"].eq(iss)][
            ["need_name", "core", "held", "best_match", "match_similarity"]
        ].copy()
        detail["core"] = np.where(detail["core"].eq(1), "핵심", "")
        detail["held"] = np.where(detail["held"].eq(1), "보유", "없음")
        detail.columns = ["필요 데이터", "구분", "보유 여부", "대조 데이터", "유사도"]
        image = status_zoom(diag, self.needs[self.needs["city"].eq(self.city)], iss, goal)
        other = next(c for c in CITIES if c != self.city)
        return AgentAnswer(
            text,
            table=detail,
            chart=score_bar_data(row),
            image=image,
            followups=[f"그럼 {other}는?", f"{goal} 목표 현황 알려줘", f"{iss.split('(')[0]} 이슈 현황 알려줘"],
        )

    def data_detail(self, row: pd.Series) -> AgentAnswer:
        diag, _, _ = self._city_frames()
        data_pairs = self.pairs[self.pairs["data_id"].eq(row["data_id"])].sort_values("similarity", ascending=False)
        links = data_pairs[data_pairs["linked"].eq(1)]
        best = links.iloc[0] if not links.empty else None
        self.context["data_id"] = row["data_id"]
        if best is not None:
            self.context["category"] = (str(best["goal"]), str(best["issue"]))
        text = (
            f"{self.city} {row['dept']}의 **{row['name']}** 데이터는 {len(links)}개 카테고리에 연결되었습니다."
            + (f" 최고 유사도는 {best['similarity']:.2f}({best['category']})입니다." if best is not None else " 설명·항목명이 비어 분류 보류 상태입니다.")
            + f"\n\n- 입력 문장: {row['name']} / {row['overview'] or '개요 미기재'} / {row['items'] or '항목명 미기재'}"
            + "\n- 기준값 근처의 후보는 사람이 검수하고, 연결마다 근거 항목과 판정문을 남깁니다."
        )
        table = data_pairs[["category", "dict_match", "similarity", "result", "evidence"]].copy()
        table.columns = ["카테고리", "용어 사전", "유사도", "결과", "근거 항목과 판정문"]
        chart = pd.DataFrame({"지수": data_pairs["category"], "점수": data_pairs["similarity"] * 100})
        cells = {(r.goal, r.issue): status_cell(pd.Series(r._asdict())) for r in diag.itertuples()}
        outlines = {(link.goal, link.issue): (SELECTED_DATA_COLOR, 7) for link in links.itertuples()}
        image = full_map_svg(cells, outlines)
        return AgentAnswer(text, table=table, chart=chart, image=image, followups=["이 카테고리 필요 데이터는?", "판정문이란?", "부서 간 중복 후보는?"])

    def goal_summary(self, goal: str) -> AgentAnswer:
        diag, ranked, _ = self._city_frames()
        part = ranked[ranked["goal"].eq(goal)]
        counts = part["status"].value_counts()
        links = self.pairs[self.pairs["city"].eq(self.city) & self.pairs["goal"].eq(goal) & self.pairs["linked"].eq(1)]
        worst = part.sort_values(["priority_score", "gap_index"], ascending=False).head(3)
        text = (
            f"{self.city} **{goal}** 목표(12개 카테고리)는 확보 {counts.get('충족', 0)} · 부족 {counts.get('보강 필요', 0)} · 누락 {counts.get('확보 검토', 0)}개이고, "
            f"연결 데이터는 {len(links):,}건입니다.\n\n"
            + "\n".join(f"- {r.category}: {r.status}, 공백지수 {r.gap_index:.2f}, {r.priority_group}" for r in worst.itertuples())
        )
        chart = part[["issue", "gap_index"]].rename(columns={"issue": "구분", "gap_index": "공백지수"})
        if not worst.empty:
            self.context["category"] = (goal, str(worst.iloc[0]["issue"]))
        return AgentAnswer(text, chart=chart, followups=["이 카테고리 필요 데이터는?", "공통 공백은?"])

    def issue_summary(self, iss: str) -> AgentAnswer:
        diag, ranked, _ = self._city_frames()
        part = ranked[ranked["issue"].eq(iss)]
        lines = "\n".join(f"- {r.goal}: {r.status}(필요 {r.need_count}종 중 {r.held_count}종 보유, 연결 {r.linked_count}건)" for r in part.itertuples())
        text = f"{self.city} **{iss}** 이슈의 6대 목표별 진단 결과입니다.\n\n{lines}"
        image = status_zoom(diag, self.needs[self.needs["city"].eq(self.city)], iss, None)
        table = part[["goal", "status", "gap_index", "importance", "priority_group"]].copy()
        table.columns = ["6대 목표", "상태", "공백지수", "중요도", "확보 구분"]
        table["공백지수"] = table["공백지수"].round(2)
        worst = part.sort_values("priority_score", ascending=False).iloc[0]
        self.context["category"] = (str(worst["goal"]), iss)
        return AgentAnswer(text, table=table, image=image, followups=["이 카테고리 필요 데이터는?", "4개 시 충족도 비교해줘"])

    def dept_summary(self, dept: str) -> AgentAnswer:
        inv = self.inventory[self.inventory["city"].eq(self.city) & self.inventory["dept"].eq(dept)]
        links = self.pairs[self.pairs["data_id"].isin(inv["data_id"]) & self.pairs["linked"].eq(1)]
        top = links["category"].value_counts().head(5)
        text = (
            f"{self.city} **{dept}** 관리 데이터는 {len(inv)}건이고, 72개 카테고리 연결은 {len(links)}건입니다. "
            "\n\n"
            + "\n".join(f"- {name}: {count}건" for name, count in top.items())
        )
        table = inv[["data_id", "name", "form", "update_cycle", "link_count"]].head(12).copy()
        table.columns = ["번호", "데이터명", "자료 형태", "갱신주기", "연결"]
        return AgentAnswer(text, table=table, followups=["부서 간 중복 후보는?", "보강 필요는 어떤 뜻이야?"])

    def compare_cities(self) -> AgentAnswer:
        rows = []
        for city in CITIES:
            diag = self.diagnosis[self.diagnosis["city"].eq(city)]
            inv = self.inventory[self.inventory["city"].eq(city)]
            counts = diag["status"].value_counts()
            rows.append(
                {
                    "지방정부": city,
                    "수집 데이터": len(inv),
                    "충족도_퍼센트": round(counts.get("충족", 0) / 72 * 100, 1),
                    "충족": counts.get("충족", 0),
                    "보강 필요": counts.get("보강 필요", 0),
                    "확보 검토": counts.get("확보 검토", 0),
                }
            )
        table = pd.DataFrame(rows)
        common = self._common_gap_frame()
        text = (
            "4개 시 72개 카테고리 충족도 비교입니다. 시별 규모 차이의 영향을 없애기 위해 건수가 아닌 필요 데이터 보유 비율로 진단했습니다.\n\n"
            f"- 충족도 범위: {table['충족도_퍼센트'].min():.0f}~{table['충족도_퍼센트'].max():.0f}%\n"
            f"- 4개 시 모두 확보하지 못한 **공통 공백** {len(common)}개 카테고리(예: {', '.join(common['category'].head(3))})\n"
            "- 비교표는 행정안전부를 거쳐 각 시에 공유하고, 시별 고유 공백은 자기 기관 화면에서 확인합니다."
        )
        chart = table[["지방정부", "충족도_퍼센트"]].rename(columns={"지방정부": "구분"})
        return AgentAnswer(text, table=table, chart=chart, followups=["공통 공백은?", "양산시 확보 우선순위는?"], source="4개 시 카테고리 진단 결과(실제 개방 메타정보·시험 분류)")

    def _common_gap_frame(self) -> pd.DataFrame:
        pivot = self.diagnosis.pivot_table(index="category", columns="city", values="status", aggfunc="first")
        common = pivot[(pivot != "충족").all(axis=1)].copy()
        common["확보 검토 시 수"] = (common == "확보 검토").sum(axis=1)
        return common.sort_values("확보 검토 시 수", ascending=False).reset_index()

    def common_gaps(self) -> AgentAnswer:
        common = self._common_gap_frame()
        text = (
            f"4개 시 모두 **확보하지 못한 공통 공백**은 {len(common)}개 카테고리입니다. "
            "공통 공백은 행정안전부 차원의 데이터 확보·표준화 과제로, 시별 고유 공백은 각 시의 확보 계획으로 연결합니다."
        )
        table = common[["category", *CITIES, "확보 검토 시 수"]].head(12)
        table = table.rename(columns={"category": "카테고리"})
        return AgentAnswer(text, table=table, followups=["회복력 × 이동성 진단 결과 알려줘", "4개 시 충족도 비교해줘"], source="4개 시 카테고리 진단 결과(실제 개방 메타정보·시험 분류)")

    def validation_summary(self) -> AgentAnswer:
        if self.validation.empty:
            return AgentAnswer("실제 4개 시 결과의 모델 검증은 KSA와 정답 표본을 확정한 뒤 제공합니다. 현재 분류기는 정답셋 v0.1(판정자 1인) 보정 매개변수이며, 그때 검증용 F1은 0.50~0.56이었습니다.", followups=["검증 방법은 어떻게 돼?"], source="정답셋 v0.1 분류모델 선정 실측(2026-10-30)")
        rows = []
        for model in MODELS:
            scores = model_scores(self.validation, model, BASE_THRESHOLD)
            rows.append(
                {
                    "모델": model,
                    "판정 정확도": round(scores["판정 정확도"] * 100, 1),
                    "재현율": round(scores["재현율"], 3),
                    "다중 매핑 F1": round(scores["다중 매핑 F1"], 3),
                    "ROC·AUC": round(scores["ROC·AUC"], 3),
                }
            )
        table = pd.DataFrame(rows)
        passed = table[(table["판정 정확도"] >= 90) & (table["재현율"] >= 0.85) & (table["다중 매핑 F1"] >= 0.80) & (table["ROC·AUC"] >= 0.85)]
        check = diagnosis_scores(self.diagnosis_check[self.diagnosis_check["city"].eq(self.city)])
        times = self.work_time[self.work_time["city"].eq(self.city)]
        reduction = 1 - times["after_min"].sum() / times["before_min"].sum()
        text = (
            f"가상 검증용 표본 {self.validation['sample_id'].nunique()}건(후보 판정 쌍 {len(self.validation):,}개), 기준값 0.70 기준 결과입니다.\n\n"
            f"- 목표값(정확도 90%, 재현율 0.85, F1 0.80, AUC 0.85)을 모두 충족한 후보: **{', '.join(passed['모델']) or '없음'}**\n"
            f"- {self.city} 진단 일치율 {check['진단 일치율'] * 100:.0f}%, 공백지수 RMSE {check['RMSE']:.3f}, R² {check['R²']:.2f}\n"
            f"- 보유 확인 업무 소요시간 {reduction * 100:.0f}% 감소(목표 30% 이상)\n\n"
            "실제 모델 선정은 착수 후 조정용·검증용 표본으로 비교해 정합니다."
        )
        chart = table[["모델", "다중 매핑 F1"]].rename(columns={"모델": "구분"})
        return AgentAnswer(text, table=table, chart=chart, followups=["인코더 3종의 차이는 뭐야?", "검증 방법은 어떻게 돼?"], source="모델 검증 표본 · 진단 검증 · 업무 소요시간(가상)")
