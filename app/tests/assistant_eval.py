"""대화형 분석 도우미 평가 — 시험 질문(JSON)으로 기능 선택·대상 인식·실행·숫자 검증·응답 시간을 잰다.
사용: python tests/assistant_eval.py <questions.json> <출력폴더> [--polish] [--org 구리시]
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from data_access import load_dashboard_data  # noqa: E402
from assistant import Assistant, load_cities75, polish  # noqa: E402

qs_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
do_polish = "--polish" in sys.argv
org = sys.argv[sys.argv.index("--org") + 1] if "--org" in sys.argv else "구리시"
out_dir.mkdir(parents=True, exist_ok=True)
data = load_dashboard_data()
asst = Assistant(data, load_cities75())
qs = json.loads(qs_path.read_text(encoding="utf-8"))
rows = []
for q in qs:
    t0 = time.time()
    r = asst.route(q["q"], org)
    t_route = time.time() - t0
    exp_my = q.get("my_city") or org
    rec = {"id": q["id"], "질문": q["q"], "정답 기능": q["tool"], "선택 기능": r.tool, "선택 경로": r.via, "기능 적중": r.tool == q["tool"],
           "정답 단계": " → ".join(q.get("steps") or []), "선택 단계": " → ".join(r.steps or []),
           "기관 적중": r.my_city == exp_my, "비교 시 정답": q.get("other_city") or "", "비교 시 선택": r.other_city or "",
           "비교 시 적중": (r.other_city or None) == (q.get("other_city") or None) if q["tool"] in ("compare", "discover") or q.get("other_city") else None,
           "카테고리 정답": q.get("category") or "", "카테고리 선택": r.category or "",
           "카테고리 적중": (r.category == q.get("category")) if q.get("category") else None, "분류 초": round(t_route, 2)}
    text, ok_exec = "", True
    try:
        if r.tool == "status": res = asst.status(r.my_city)
        elif r.tool == "evidence": res = asst.evidence(r.my_city, r.category, r.data_name)
        elif r.tool == "compare": res = asst.compare(r.my_city, r.other_city)
        elif r.tool == "discover": res = asst.discover(r.my_city, r.other_city, r.category)
        else: res = {"text": ""}
        text = res.get("text", "")
    except Exception:
        ok_exec = False; text = traceback.format_exc(limit=1)
    rec["실행 오류 없음"] = ok_exec; rec["답변(규칙)"] = text
    if do_polish and text and r.tool in ("status", "evidence", "compare", "discover"):
        new, ok, sec = polish(text)
        rec["다듬기 숫자 검증"] = ok; rec["다듬기 초"] = round(sec, 1); rec["답변(다듬기)"] = new if ok else ""
    rows.append(rec)
    print(f"{q['id']} {q['tool']:>8} → {r.tool:>8} ({r.via}) {'O' if rec['기능 적중'] else 'X'}  {q['q'][:40]}", flush=True)
df = pd.DataFrame(rows)
df.to_csv(out_dir / ("평가결과_다듬기포함.csv" if do_polish else "평가결과.csv"), index=False, encoding="utf-8-sig")
def rate(col):
    s = df[col].dropna(); return f"{int(s.sum())}/{len(s)} ({s.mean() * 100:.0f}%)" if len(s) else "-"
summ = {"질문 수": len(df), "기능 적중": rate("기능 적중"), "기관 적중": rate("기관 적중"), "비교 시 적중": rate("비교 시 적중"), "카테고리 적중": rate("카테고리 적중"),
        "실행 오류 없음": rate("실행 오류 없음"), "sLLM 기능 선택 건수": int((df["선택 경로"] == "llm").sum()),
        "기능별 적중": {t: rate_t for t, rate_t in ((t, f"{int(g['기능 적중'].sum())}/{len(g)}") for t, g in df.groupby("정답 기능"))}}
if do_polish and "다듬기 숫자 검증" in df:
    s = df["다듬기 숫자 검증"].dropna(); sec = df["다듬기 초"].dropna()
    summ.update({"다듬기 숫자 검증 통과": f"{int(s.sum())}/{len(s)}", "다듬기 초 중앙값": float(sec.median()), "다듬기 초 최대": float(sec.max())})
(out_dir / ("평가요약_다듬기포함.json" if do_polish else "평가요약.json")).write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summ, ensure_ascii=False, indent=1))
