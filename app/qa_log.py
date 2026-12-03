"""대화형 분석 도우미 대화 기록(12-03 사용자 지시).

질문과 답을 세션 상태(ss) 안에 모아 두었다가, 도우미 창을 닫을 때 flush()로 한꺼번에 파일에 적는다.
  도우미_대화기록.jsonl   원본. 한 줄 = 질문 1건(질문 · 연결 기능 · 처리결과 · 답변 · 응답 시간). 닫을 때마다 이어 쓴다.
  도우미_대화기록.parquet 분석용. 닫을 때마다 jsonl 전체로 다시 만든다(실패해도 jsonl은 그대로).
ss는 st.session_state 또는 일반 dict(시험용)를 받는다.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import uuid
from pathlib import Path

import pandas as pd

STEM = "도우미_대화기록"
SRC = {"prompt": "직접 입력", "file": "엑셀 첨부", "suggest": "추천 질문", "followup": "이어 묻기", "url": "주소로 전달된 질문", "apply": "반영 실행 버튼", "test": "시험 질문"}
RESULTS = ["답변", "추가 정보 요청", "찾지 못함", "범위 밖 안내", "오류"]
_LOCK = threading.Lock()


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def job(q: str, file: str | None = None, src: str = "prompt") -> dict:
    """도우미 대기열에 넣는 질문 작업(묻는 방식·질문 시각을 함께 둔다)."""
    return {"kind": "ask", "q": q, "file": file, "src": SRC.get(src, src), "ts": now()}


def result_of(msg: dict, ask_other: str) -> tuple[str, str]:
    """처리결과(답변 · 추가 정보 요청 · 찾지 못함 · 범위 밖 안내 · 오류)와 답하지 못한 사유."""
    route, text = msg.get("route") or {}, str(msg.get("text") or "")
    if text.startswith(("처리하지 못했습니다", "반영하지 못했습니다")):
        return "오류", text[:200]
    if not route.get("tool") or route.get("tool") == "none":
        return "범위 밖 안내", route.get("reason") or "기능을 특정하지 못함"
    if text == ask_other or "기관을 입력해주세요" in text:
        if "찾지 못했습니다" in text:
            return "추가 정보 요청", "입력한 기관을 시 75곳 목록에서 찾지 못함"
        if "지금 선택한 기관" in text:
            return "추가 정보 요청", "비교 대상으로 우리 기관을 입력함"
        return "추가 정보 요청", "비교 대상 기관 이름 필요"
    if "찾지 못했습니다" in text:
        return "찾지 못함", "질문한 데이터·대상을 목록에서 찾지 못함"
    return "답변", ""


def add(ss, job_: dict, msg: dict, org: str, tools: dict, ask_other: str, app: str = "분류진단 재설계(v4.2)") -> dict:
    """답 하나를 기록 버퍼(ss["asst_log"])에 넣고 그 기록을 돌려준다."""
    sid = ss.setdefault("asst_sid", f"{dt.datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}")
    n = int(ss.get("asst_turn", 0)) + 1
    ss["asst_turn"] = n
    route, pol, table = msg.get("route") or {}, msg.get("polish"), msg.get("table")
    result, why = result_of(msg, ask_other)
    fpath = job_.get("file") or job_.get("path")
    rec = {
        "기록ID": f"{sid}-{n:03d}", "세션ID": sid, "순번": n, "질문시각": job_.get("ts") or "", "답변시각": now(),
        "기준기관": org, "질문방식": job_.get("src") or "", "질문": job_.get("q") or "",
        "첨부파일": Path(fpath).name.split("_", 2)[-1] if fpath else "",
        "기관입력대기": tools.get(job_.get("_await"), "") if job_.get("_await") else "",
        "기능": route.get("tool") or "none", "기능명": tools.get(route.get("tool"), "범위 밖"),
        "기능선택경로": {"rule": "규칙", "llm": "sLLM"}.get(route.get("via"), route.get("via") or ""),
        "우리기관": route.get("my") or job_.get("city") or "", "비교기관": route.get("other") or "",
        "카테고리": route.get("category") or "", "데이터명": route.get("data") or "",
        "실행단계": " → ".join(tools.get(s, s) for s in (route.get("steps") or [])),
        "처리결과": result, "미답변사유": why,
        "답변": str(msg.get("text") or ""), "규칙답변": str(msg.get("raw") or ""),
        "문장다듬기": ("적용" if pol["ok"] else "미적용(숫자 검증 실패)") if pol else "안 함",
        "다듬기초": pol["sec"] if pol else None, "응답초": msg.get("sec"),
        "표행수": int(len(table)) if isinstance(table, pd.DataFrame) else 0, "보고서": bool(msg.get("report")),
        "화면이동": json.dumps(msg["nav"], ensure_ascii=False) if msg.get("nav") else "",
        "이어질문": " | ".join(msg.get("followups") or []), "앱": app,
    }
    buf = ss.get("asst_log") or []
    buf.append(rec)
    ss["asst_log"] = buf
    return rec


def flush(ss, log_dir: Path) -> int:
    """모아 둔 기록을 파일에 적고 비운다. 적은 건수를 돌려준다."""
    buf = ss.get("asst_log") or []
    if not buf:
        return 0
    with _LOCK:
        log_dir.mkdir(parents=True, exist_ok=True)
        jl = log_dir / f"{STEM}.jsonl"
        with jl.open("a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in buf))
        try:
            frame = read(log_dir)
            tmp = log_dir / f"{STEM}.parquet.tmp"
            frame.to_parquet(tmp, index=False)
            os.replace(tmp, log_dir / f"{STEM}.parquet")
        except Exception:
            pass  # 분석용 parquet를 못 만들어도 원본(jsonl)은 남는다
    ss["asst_log"] = []
    return len(buf)


def read(log_dir: Path) -> pd.DataFrame:
    """쌓인 기록 전체(jsonl)를 표로 읽는다."""
    jl = log_dir / f"{STEM}.jsonl"
    if not jl.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in jl.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)
