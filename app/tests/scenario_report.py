"""도우미 질문 유형별 답변 정리 — scenario_catalog.py 결과(jsonl)를 엑셀로 정리한다.
사용: python tests/scenario_report.py <시나리오_실행결과.jsonl> <출력.xlsx>
시트: 요약 · 추천 질문·흐름 · 질문유형별 답변 · 답 못한 유형 · 대화기록 항목
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import qa_log  # noqa: E402
from assistant import ASK_OTHER, TOOLS  # noqa: E402
from xlsx_export import to_xlsx  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
df = pd.DataFrame([json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]).fillna("")
ORG = df["기준기관"].mode().iloc[0]
TOOL_KO = dict(TOOLS) | {"none": "범위 밖", "faq": "개념·사용법 안내(해당 기능 없음)", "": ""}
TYPE_ORDER = ["현황 조회", "칸 근거", "비교", "발굴", "반영", "보고서", "개념·사용법 안내(해당 기능 없음)", "범위 밖"]


def recompute(r):  # 처리결과를 최신 구분(찾지 못함 포함)으로 다시 매긴다
    if r["기능"] == "none":
        return pd.Series([r["처리결과"], r["미답변사유"]])
    return pd.Series(qa_log.result_of({"route": {"tool": r["기능"]}, "text": r["답변"]}, ASK_OTHER))


df[["처리결과", "미답변사유"]] = df.apply(recompute, axis=1)


def verdict(r) -> str:
    exp, got, res = r["기대 기능"], r["기능"], r["처리결과"]
    if r["구분"] == "주고받는 흐름":
        return ""
    if exp == "none":
        return "의도대로 범위 밖 안내" if got == "none" else "범위 밖 질문에 기능 실행"
    if exp == "faq":
        return "답 못함 · 안내 기능 없음" if got == "none" else "답 못함 · 다른 기능 결과로 대신 답함"
    if got == "none":
        return "답 못함 · 범위 밖으로 처리"
    if got != exp:
        return "다른 기능으로 답함"
    if res == "추가 정보 요청":
        return "되물음(비교 대상 기관)"
    if res == "찾지 못함":
        return "답 못함 · 데이터를 목록에서 찾지 못함"
    if r["구분"] == "질문셋":
        if r["우리기관"] != (r["기대 우리기관"] or ORG):
            return "기관 잘못 인식"
        if r["비교기관"] != r["기대 비교기관"]:
            return "비교 기관 잘못 인식"
    return "의도대로 답함"


df["판정"] = df.apply(verdict, axis=1)
df["유형"] = df["기대 기능"].map(TOOL_KO).fillna("")
df["연결된 기능"] = df["기능"].map(TOOL_KO).fillna(df["기능"])
q = df[df["구분"] != "주고받는 흐름"].copy()
q["_o"] = q["유형"].map({t: i for i, t in enumerate(TYPE_ORDER)}).fillna(99)
q = q.sort_values(["_o", "구분", "질문ID"])

# ---------------- 시트: 질문유형별 답변
cols = {"유형": "질문 유형(정해 둔 기능)", "질문세트": "질문 세트", "질문ID": "ID", "질문": "질문", "연결된 기능": "도우미가 고른 기능", "기능선택경로": "기능 선택",
        "우리기관": "인식한 우리 기관", "비교기관": "인식한 비교 기관", "처리결과": "처리결과", "판정": "판정", "답변": "도우미 답변(화면)",
        "규칙답변": "규칙 답변(다듬기 전)", "문장다듬기": "문장 다듬기(sLLM)", "응답초": "응답(초)", "메모": "질문 의도·메모"}
sheet_q = q[list(cols)].rename(columns=cols)
sheet_q.insert(0, "번호", range(1, len(sheet_q) + 1))

# ---------------- 시트: 추천 질문·흐름
f = df[df["구분"] == "주고받는 흐름"].copy()
sheet_f = pd.DataFrame({"흐름": f["질문세트"], "순서": f["질문ID"], "입력": f["질문"], "입력 방식": f["메모"], "도우미가 고른 기능": f["연결된 기능"],
                        "인식한 우리 기관": f["우리기관"], "인식한 비교 기관": f["비교기관"], "처리결과": f["처리결과"], "도우미 답변(화면)": f["답변"]})

# ---------------- 시트: 요약
summ = [("실행 조건", "실행일", str(df["질문시각"].min())[:10]), ("실행 조건", "기준 기관", ORG),
        ("실행 조건", "방법", "화면과 같은 경로(도우미 대기열)로 한 문항씩 새 대화에서 질문 · 문장 다듬기(sLLM Kanana 2.1B) 켬"),
        ("실행 조건", "질문 수", f"정해 둔 질문 {int((q['구분'] == '질문셋').sum())} · 탐색 질문 {int((q['구분'] == '탐색 질문').sum())} · 흐름 {f['질문세트'].nunique()}개({len(f)}번 입력)")]
for k, v in q["판정"].value_counts().items():
    summ.append(("판정별 건수(흐름 제외)", k, f"{v}건"))
for k, v in q["처리결과"].value_counts().items():
    summ.append(("처리결과별 건수(흐름 제외)", k, f"{v}건"))
piv = q.groupby(["유형", "판정"]).size().reset_index(name="n")
for t in TYPE_ORDER:
    part = piv[piv["유형"] == t]
    if len(part):
        summ.append(("질문 유형별", t, " · ".join(f"{r.판정} {r.n}" for r in part.itertuples())))
pol = q[q["문장다듬기"] != "안 함"]["문장다듬기"].value_counts()
summ.append(("문장 다듬기(sLLM)", "적용/시도", " · ".join(f"{k} {v}" for k, v in pol.items()) + " (숫자 검증에 실패하면 규칙 문장을 그대로 씀)"))
sheet_s = pd.DataFrame(summ, columns=["구분", "항목", "값"])

# ---------------- 시트: 답 못한 유형(사람이 원인·처리 방향을 적는다 — GROUPS)
GROUPS = json.loads((Path(__file__).with_name("scenario_groups.json")).read_text(encoding="utf-8")) if Path(__file__).with_name("scenario_groups.json").exists() else []
grows = []
for g in GROUPS:
    hit = df[df["질문ID"].isin(g["ids"])]
    ex = " / ".join(f"[{r.질문ID}] {r.질문}" for r in hit.itertuples())
    ans = hit["답변"].iloc[0][:160] if len(hit) else ""
    grows.append({"구분": g["kind"], "유형": g["name"], "건수": len(hit), "해당 질문": ex, "도우미 응답(예)": ans, "원인": g["cause"], "처리 방향(제안)": g["todo"]})
sheet_g = pd.DataFrame(grows)

# ---------------- 시트: 대화기록 항목(work/도우미_대화기록/도우미_대화기록.jsonl · .parquet)
try:  # 로컬 설정이 붙이는 기록 항목 설명(로컬 전용 모듈, 공개 저장소에는 없음)
    from access_guard import LOG_FIELDS as _LOCAL_FIELDS  # noqa: E402
except ImportError:
    _LOCAL_FIELDS = []
FIELDS = [("질문", "입력한 문장(추천 질문은 버튼 문구) — 맨 앞"), ("답변", "화면에 나간 문장 — 질문 바로 뒤"), ("기록ID", "세션ID-순번"), *_LOCAL_FIELDS,
          ("세션ID", "도우미를 연 브라우저 세션(시각-임의값)"), ("순번", "세션 안 질문 순서"), ("질문시각", "질문을 넣은 시각"), ("답변시각", "답이 나온 시각"),
          ("기준기관", "화면에 입력한 우리 기관"), ("질문방식", "직접 입력 · 엑셀 첨부 · 추천 질문 · 이어 묻기 · 주소로 전달된 질문 · 반영 실행 버튼"),
          ("첨부파일", "함께 올린 엑셀 파일 이름(내용은 저장하지 않음)"), ("기관입력대기", "「비교대상 기관을 입력해주세요」 다음 입력이면 기다리던 기능"),
          ("기능 · 기능명", "도우미가 고른 기능(status 현황 조회 · evidence 칸 근거 · compare 비교 · discover 발굴 · apply 반영 · report 보고서 · none 범위 밖)"),
          ("기능선택경로", "규칙 / sLLM(규칙으로 못 고를 때 Kanana가 고름)"), ("우리기관 · 비교기관 · 카테고리 · 데이터명", "질문에서 알아낸 대상"), ("실행단계", "여러 기능을 이어 실행했으면 그 순서"),
          ("처리결과", " · ".join(qa_log.RESULTS)), ("미답변사유", "답하지 못한 이유(범위 밖 사유 · 찾지 못함 등)"), ("규칙답변", "문장 다듬기를 적용했을 때 다듬기 전 규칙 문장"),
          ("문장다듬기 · 다듬기초", "적용 · 미적용(숫자 검증 실패) · 안 함, 걸린 시간"), ("응답초", "질문부터 답까지 걸린 시간"), ("표행수 · 보고서 · 화면이동 · 이어질문", "답과 함께 나간 표 행 수, 보고서 파일 여부, 대시보드 이동, 이어 묻기 버튼"),
          ("sLLM", "문장 다듬기·기능 선택에 쓴 로컬 sLLM(Ollama 모델 이름). 모델 시험 화면은 다른 모델"),
          ("저장 시점", "답이 나올 때마다 바로 저장(창을 닫지 않고 브라우저를 꺼도 남음). 여러 화면이 같은 파일에 쓰므로 잠금 파일로 한 번에 하나씩 씀")]
sheet_d = pd.DataFrame(FIELDS, columns=["항목", "뜻"])

out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(to_xlsx({"요약": sheet_s, "추천 질문·흐름": sheet_f, "질문유형별 답변": sheet_q, "답 못한 유형": sheet_g, "대화기록 항목": sheet_d}))
print(out, len(sheet_q), len(sheet_f), len(sheet_g))
print(sheet_s.to_string())
