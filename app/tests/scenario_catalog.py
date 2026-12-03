"""도우미 질문 유형별 답변 정리 — 정해 둔 시험 질문(질문셋/*.json) · 탐색 질문 · 여러 번 주고받는 흐름을
실제 화면과 같은 경로(AppTest로 도우미 대기열 실행)로 묻고, 도우미 대화 기록(qa_log)과 같은 형식으로 결과를 모은다.
사용: python tests/scenario_catalog.py <출력폴더> [--no-polish] [--org 구리시]
출력: <출력폴더>/시나리오_실행결과.jsonl (한 줄 = 답 1건, qa_log 기록 + 질문세트·기대 기능·메모)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
os.chdir(APP)
sys.path.insert(0, str(APP))
os.environ.pop("KLID_APP_MODE", None)
os.environ["KLID_QA_LOG_NOW"] = "0"  # 시험 답은 운영 대화기록 파일에 적지 않고 버퍼에서 바로 읽는다
from streamlit.testing.v1 import AppTest  # noqa: E402

import qa_log  # noqa: E402

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
POLISH = "--no-polish" not in sys.argv
ORG = sys.argv[sys.argv.index("--org") + 1] if "--org" in sys.argv else "구리시"
SETS = {"questions.json": "개발 45문항", "questions_holdout.json": "보류 시험 30문항", "questions_final.json": "최종 20문항", "questions_review_cases.json": "검수 사례 8문항"}

# 질문셋에 없던 유형(개념·기준 설명, 사용법, 이름으로 비교 대상 지정, 데이터 있는지, 부서별, 범위 밖)
PROBES = [
    ("P01", "충족 기준이 뭐야?", "faq", "개념·기준 설명"),
    ("P02", "보강 필요랑 확보 검토는 어떻게 달라?", "faq", "개념·기준 설명"),
    ("P03", "ISO 37101이 뭐야?", "faq", "개념·기준 설명"),
    ("P04", "72개 카테고리는 어떻게 만든 거야?", "faq", "개념·기준 설명"),
    ("P05", "KSA 지표가 뭐야?", "faq", "개념·기준 설명"),
    ("P06", "공백지수는 어떻게 계산해?", "faq", "개념·기준 설명"),
    ("P07", "데이터목록 양식은 어디서 받아?", "faq", "사용법"),
    ("P08", "이 대시보드 어떻게 써?", "faq", "사용법"),
    ("P09", "양산시랑 비교해줘", "compare", "비교 대상을 이름으로 지정(주관기관)"),
    ("P10", "김해시랑 비교해줘", "compare", "비교 대상을 이름으로 지정(주관기관 외)"),
    ("P11", "우리 시에 CCTV 데이터 있어?", "evidence", "특정 데이터가 있는지"),
    ("P12", "교통과가 가진 데이터는 뭐야?", "status", "부서별 데이터"),
    ("P13", "데이터 품질 진단해줘", "none", "범위 밖: 데이터 품질"),
    ("P14", "인구가 작년보다 몇 명 늘었어?", "none", "범위 밖: 데이터 값"),
    ("P15", "태양광 발전소는 어디에 지으면 좋아?", "none", "범위 밖: 정책·입지 조언"),
    ("P16", "오늘 날씨 어때?", "none", "범위 밖: 일상"),
]
# 여러 번 주고받는 흐름: (흐름ID, 설명, [(입력, 방식)]) — 방식 chip = 추천 질문 버튼 누름
FLOWS = [
    ("F1", "추천 「다른 시랑 비교」 → 기관명 입력", [("다른 시랑 비교", "chip"), ("김해시", "prompt")]),
    ("F2", "추천 「다른 시보다 부족한 분야 발굴」 → 기관명 입력", [("다른 시보다 부족한 분야 발굴", "chip"), ("양산시", "prompt")]),
    ("F3", "비교 대상으로 우리 기관을 입력 → 다른 기관 입력", [("다른 시랑 비교", "chip"), (ORG, "prompt"), ("순천시", "prompt")]),
    ("F4", "기관 입력을 기다리는 중에 다른 질문", [("다른 시랑 비교", "chip"), ("오늘 점심 뭐 먹지?", "prompt"), ("우리 시 현황 요약해줘", "prompt")]),
    ("F6", "다른 시를 물은 뒤 「우리 시」를 물음(기준 기관이 바뀌는지)", [("순천시 회복력 × 안전·보안 왜 이 상태야?", "prompt"), ("우리 시 현황 요약해줘", "prompt")]),
    ("F5", "추천 질문 4종(한 번에 답하는 것)", [("우리 시 현황 요약해줘", "chip"), ("확보 우선순위 높은 카테고리는?", "chip"), ("회복력 × 안전·보안 왜 이 상태야?", "chip"), ("진단 보고서 만들어줘", "chip")]),
]


def new_app() -> AppTest:
    at = AppTest.from_file(str(APP / "streamlit_app_v3.py"), default_timeout=600)
    at.session_state["org"] = ORG
    at.session_state["page"] = "분류 현황"
    at.session_state["asst_open"] = True
    at.query_params["polish"] = "1" if POLISH else "0"
    at.run()
    return at


def reset(at: AppTest) -> None:
    """새 대화처럼: 기관 입력 대기·대화 내용을 지우고 기준 기관을 ORG로 되돌린다.
    (도우미가 다른 시를 답하면 화면 이동 정보에 그 시를 넣어 기준 기관을 바꾸므로, 문항마다 되돌려야 문항끼리 섞이지 않는다)"""
    at.session_state["asst_await"] = None
    at.session_state["asst_msgs"] = []
    at.session_state["pending_nav"] = None
    at.session_state["org"] = ORG
    at.session_state["org_input"] = ORG
    at.session_state["page"] = "분류 현황"


def ask(at: AppTest, text: str, how: str, fresh: bool) -> list[dict]:
    """한 번 묻고 이번에 붙은 기록을 돌려준다. fresh면 앞 대화의 기관 입력 대기를 지운다."""
    at.session_state["asst_log"] = []
    if fresh:
        reset(at)
    if how == "chip":
        idx = next(i for i, b in enumerate(at.button) if b.key and b.key.startswith("sg_") and b.label == text)
        at.button[idx].click().run()
    else:
        at.session_state["asst_jobs"] = [qa_log.job(text, None, "prompt")]
        at.run()
    if at.exception:
        return [{"질문": text, "처리결과": "오류", "답변": " / ".join(e.value[:200] for e in at.exception)}]
    return list(at.session_state["asst_log"])


rows, t_all = [], time.time()
fw = (out_dir / "시나리오_실행결과.jsonl").open("w", encoding="utf-8")
at = new_app()
for fname, label in SETS.items():
    for q in json.loads((APP / "tests" / "질문셋" / fname).read_text(encoding="utf-8")):
        for rec in ask(at, q["q"], "prompt", fresh=True):
            rec.update({"구분": "질문셋", "질문세트": label, "질문ID": q["id"], "기대 기능": q["tool"], "기대 우리기관": q.get("my_city") or "",
                        "기대 비교기관": q.get("other_city") or "", "기대 카테고리": q.get("category") or "", "기대 단계": " → ".join(q.get("steps") or []), "메모": q.get("note") or ""})
            fw.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); fw.flush()
        print(f"{q['id']} {q['tool']:>8} → {rec.get('기능')}  {rec.get('처리결과')}  {q['q'][:36]}", flush=True)
for pid, text, exp, kind in PROBES:
    for rec in ask(at, text, "prompt", fresh=True):
        rec.update({"구분": "탐색 질문", "질문세트": "탐색 16문항(12-03 추가)", "질문ID": pid, "기대 기능": exp, "메모": kind})
        fw.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); fw.flush()
    print(f"{pid} {exp:>8} → {rec.get('기능')}  {rec.get('처리결과')}  {text}", flush=True)
for fid, desc, steps in FLOWS:
    reset(at)  # 흐름 안에서는 되돌리지 않는다(실제처럼 이어서 묻는다). F5는 버튼마다 새 대화
    for k, (text, how) in enumerate(steps, start=1):
        for rec in ask(at, text, how, fresh=(fid == "F5")):
            rec.update({"구분": "주고받는 흐름", "질문세트": desc, "질문ID": f"{fid}-{k}", "기대 기능": "", "메모": "추천 질문 버튼" if how == "chip" else "직접 입력"})
            fw.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); fw.flush()
        print(f"{fid}-{k} → {rec.get('기능')}  {rec.get('처리결과')}  {text}", flush=True)
fw.close()
print(f"끝 {time.time() - t_all:.0f}초")
