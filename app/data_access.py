from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = APP_DIR.parent
DATA_DIR = WORKSPACE_DIR / "output" / "지속가능발전_데이터분류진단_실데이터_4개시_v0.1"  # 2026-11-28 실제 4개 시(가상 예시는 POC_v0.1 폴더에 보존)
INVENTORY_PATH = DATA_DIR / "데이터_관리목록.csv"
PAIRS_PATH = DATA_DIR / "카테고리_판정결과.csv"
NEEDS_PATH = DATA_DIR / "필요데이터_대조결과.csv"
DIAGNOSIS_PATH = DATA_DIR / "카테고리_진단결과.csv"
DUPLICATES_PATH = DATA_DIR / "부서간_중복후보.csv"
CATEGORY_PATH = DATA_DIR / "72개_카테고리_판정문.csv"
SUMMARY_PATH = DATA_DIR / "분석요약.json"
VALIDATION_PATH = DATA_DIR / "모델검증_표본.csv"
DIAGNOSIS_CHECK_PATH = DATA_DIR / "진단검증_현업확인.csv"
WORK_TIME_PATH = DATA_DIR / "업무소요시간_비교.csv"

GOALS = ["복지", "매력", "사회적 통합", "환경보전 및 개선", "책임있는 자원 사용", "회복력"]
ISSUES = [
    "거버넌스·참여",
    "교육·역량개발",
    "혁신·연구",
    "공동체 보건의료",
    "문화·공동체 정체성",
    "더불어 함께 살기",
    "지속가능한 생산과 소비",
    "생활·근로환경",
    "안전·보안",
    "공동체 인프라",
    "이동성(이동서비스)",
    "생물다양성",
]
STATUS_ORDER = ["충족", "보강 필요", "확보 검토"]
STATUS_COLORS = {
    # 진단 상태 전용 색(12-02). ③ 분류 지도의 파랑(데이터 건수)과 겹치지 않게 녹·황·주황으로 구분.
    "충족": [11, 125, 69, 255],  # #0b7d45
    "보강 필요": [242, 182, 50, 255],  # #f2b632
    "확보 검토": [234, 122, 94, 255],  # #ea7a5e
}
PRIORITY_GROUPS = ["즉시 확보", "협의 후 확보", "연계 검토", "중장기 검토"]


@st.cache_data(show_spinner="데이터 관리 목록과 분류·진단 결과를 불러오는 중입니다…")
def load_dashboard_data() -> dict[str, object]:
    """Load and prepare the static POC outputs once per Streamlit session."""
    if not INVENTORY_PATH.exists():
        raise FileNotFoundError(f"데이터 관리 목록을 찾을 수 없습니다: {INVENTORY_PATH}")

    inventory = pd.read_csv(INVENTORY_PATH, encoding="utf-8-sig", keep_default_na=False)
    pairs = pd.read_csv(PAIRS_PATH, encoding="utf-8-sig", keep_default_na=False)
    needs = pd.read_csv(NEEDS_PATH, encoding="utf-8-sig", keep_default_na=False)
    diagnosis = pd.read_csv(DIAGNOSIS_PATH, encoding="utf-8-sig", keep_default_na=False)
    duplicates = pd.read_csv(DUPLICATES_PATH, encoding="utf-8-sig", keep_default_na=False)
    categories = pd.read_csv(CATEGORY_PATH, encoding="utf-8-sig", keep_default_na=False)
    validation = pd.read_csv(VALIDATION_PATH, encoding="utf-8-sig", keep_default_na=False)
    diagnosis_check = pd.read_csv(DIAGNOSIS_CHECK_PATH, encoding="utf-8-sig", keep_default_na=False)
    work_time = pd.read_csv(WORK_TIME_PATH, encoding="utf-8-sig", keep_default_na=False)

    linked = pairs[pairs["linked"].eq(1)]
    link_stats = linked.groupby("data_id").agg(link_count=("category", "size"), top_similarity=("similarity", "max"))
    inventory = inventory.merge(link_stats, how="left", left_on="data_id", right_index=True)
    inventory["link_count"] = inventory["link_count"].fillna(0).astype(int)
    inventory["top_similarity"] = inventory["top_similarity"].fillna(0.0)
    inventory["link_label"] = np.where(inventory["hold"].eq(1), "분류 보류", np.where(inventory["link_count"].gt(0), "연결 데이터", "미연결"))

    pairs = pairs.merge(categories[["category", "statement"]], how="left", on="category")
    pairs = pairs.merge(inventory[["data_id", "name", "dept", "domain"]], how="left", on="data_id")

    return {
        "inventory": inventory,
        "pairs": pairs,
        "needs": needs,
        "diagnosis": diagnosis,
        "duplicates": duplicates,
        "categories": categories,
        "validation": validation,
        "diagnosis_check": diagnosis_check,
        "work_time": work_time,
    }


def validate_sources() -> list[tuple[str, str, str]]:
    checks = [
        ("데이터 관리 목록 CSV", INVENTORY_PATH, "4개 시 메타정보 목록과 기재 속성"),
        ("카테고리 판정 결과 CSV", PAIRS_PATH, "데이터별 후보 카테고리·유사도·검수 결과"),
        ("72개 카테고리 판정문 CSV", CATEGORY_PATH, "판정문·정책 중요도·필요 데이터 초안"),
        ("필요 데이터 대조 CSV", NEEDS_PATH, "필요 데이터별 보유 판정과 대조 유사도"),
        ("카테고리 진단 결과 CSV", DIAGNOSIS_PATH, "충족·보강 필요·확보 검토, 공백지수, 확보 우선순위"),
        ("부서 간 중복 후보 CSV", DUPLICATES_PATH, "메타정보 유사도 기반 중복 관리 후보"),
        ("모델 검증 표본 CSV", VALIDATION_PATH, "인코더 3종·키워드 일치의 후보 판정 점수와 정답"),
        ("진단 검증 CSV", DIAGNOSIS_CHECK_PATH, "1차 진단과 현업 확인 결과(일치율·RMSE·R²)"),
        ("업무 소요시간 CSV", WORK_TIME_PATH, "보유 확인 업무 적용 전후 시간"),
        ("분석 요약 JSON", SUMMARY_PATH, "지방정부별 검증 수치와 가정"),
    ]
    return [(name, "정상" if path.exists() else "없음", description) for name, path, description in checks]
