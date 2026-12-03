"""외부 공개 주소의 접속 IP 제한(12-03 사용자 지시 「내가 지정한 IP만 접근 가능하도록」).

KLID_EXTERNAL=1 로 띄운 화면(외부 공개 주소가 연결되는 8662)에서만 동작한다. 이 PC 전용 8660에는 영향이 없다.
- 접속 IP: 앞단 프록시(Tailscale Funnel)가 붙이는 X-Forwarded-For의 **마지막 값**. 접속자가 이 헤더를 꾸며 보내도
  프록시가 실제 주소를 맨 뒤에 덧붙이므로 마지막 값은 꾸밀 수 없다. IP를 알 수 없으면 막는다.
- 접속 관리: work/접속관리.json (12-03 사용자 지시 「접속관리 json도 관리하자」) — 항목 하나 = 허용할 IP(또는 대역) 하나.
    {"ip": "203.0.113.7", "이름": "홍길동", "구분": "외부 PC", "메모": "", "추가일": "2026-12-03", "사용": true}
  「사용」을 false로 바꾸면 지우지 않고 막는다. 저장하면 다음 새로고침부터 바로 적용된다(다시 띄울 필요 없음).
  JSON 문법이 틀리면 마지막으로 제대로 읽은 목록을 계속 쓴다(처음부터 틀리면 모두 막음). 검사: access_admin.py check
  접속관리.json이 없을 때만 예전 work/접속허용_IP.txt(한 줄에 IP, # 뒤 메모)를 읽는다.
- 접속 시도(허용·차단)는 work/접속기록.csv 에 남는다. 「사용자」(이름)는 도우미 대화기록에도 붙는다.
- 실제 접속관리.json은 IP·이름이 있어 공개 저장소에 올리지 않는다(양식: 저장소 루트 접속관리_예시.json).
"""
from __future__ import annotations

import csv
import datetime as dt
import ipaddress
import json
import os
import threading
from pathlib import Path

import streamlit as st

WORK = Path(__file__).resolve().parent.parent / "work"
ACCESS_JSON = Path(os.environ.get("KLID_ACCESS_JSON") or WORK / "접속관리.json")
ALLOW_FILE = Path(os.environ.get("KLID_ALLOW_FILE") or WORK / "접속허용_IP.txt")  # 예전 형식(접속관리.json이 없을 때만)
LOG_FILE = Path(os.environ.get("KLID_ACCESS_LOG") or WORK / "접속기록.csv")
EXTERNAL = os.environ.get("KLID_EXTERNAL") == "1"
_LOCK = threading.Lock()
_LAST_GOOD: dict = {}  # 파일 경로 → (수정 시각, 항목) — JSON을 잘못 저장했을 때 직전 목록을 계속 쓰기 위해


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # 메모장에서 ANSI(한글 윈도 기본)로 저장한 경우
        return raw.decode("cp949", errors="replace")


def read_access_json(path: Path | None = None) -> list[dict]:
    """접속관리.json의 항목 목록(사용 여부와 관계없이 전부). 문법 오류면 ValueError."""
    data = json.loads(_decode((path or ACCESS_JSON).read_bytes()))
    rows = data.get("허용", []) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("「허용」은 목록([ … ])이어야 합니다")
    return [r for r in rows if isinstance(r, dict)]


def _entries_from_json() -> list[tuple]:
    out = []
    for r in read_access_json():
        if r.get("사용", True) in (False, "false", "아니오", 0):
            continue
        try:
            net = ipaddress.ip_network(str(r.get("ip", "")).strip(), strict=False)
        except ValueError:
            continue  # 잘못 적은 IP는 건너뜀(허용하지 않음)
        label = str(r.get("이름") or r.get("메모") or "").strip()
        out.append((net, label))
    return out


def _entries_from_txt() -> list[tuple]:
    out = []
    for line in _decode(ALLOW_FILE.read_bytes()).splitlines():
        s, _, memo = line.partition("#")
        if s.strip():
            try:
                out.append((ipaddress.ip_network(s.strip(), strict=False), memo.strip()))
            except ValueError:
                pass
    return out


def allowed_entries() -> list[tuple]:
    """허용 목록의 (대역, 이름) 목록. 접속관리.json 우선, 없으면 예전 txt."""
    if ACCESS_JSON.exists():
        key = str(ACCESS_JSON)
        try:
            entries = _entries_from_json()
            _LAST_GOOD[key] = entries
            return entries
        except (ValueError, OSError):
            return _LAST_GOOD.get(key, [])  # 잘못 저장했으면 직전에 제대로 읽은 목록, 그것도 없으면 모두 막음
    if ALLOW_FILE.exists():
        return _entries_from_txt()
    return []


def allowed_networks() -> list:
    return [n for n, _ in allowed_entries()]


def user_label(raw: str | None) -> str:
    """접속 IP에 해당하는 허용 목록 메모(가장 좁은 대역 기준). 같은 IP에 메모가 여럿이면 함께 적는다."""
    ip = parse_ip(raw)
    if ip is None:
        return ""
    hits = [(n.prefixlen, m) for n, m in allowed_entries() if n.version == ip.version and ip in n]
    if not hits:
        return ""
    best = max(p for p, _ in hits)
    memos = list(dict.fromkeys(m for p, m in hits if p == best and m))
    return " / ".join(memos)[:80]


def access_info() -> dict:
    """대화 기록에 붙일 접속 정보: 이 PC 화면(8660)인지 외부 링크(8662)인지, 접속 IP, 허용 목록 메모."""
    try:
        raw = client_ip()
    except Exception:
        raw = None
    if not EXTERNAL:
        return {"접속경로": "이 PC", "접속IP": raw or "이 PC", "사용자": "이 PC" if not raw else user_label(raw)}
    return {"접속경로": "외부 링크", "접속IP": raw or "확인 불가", "사용자": user_label(raw)}


def parse_ip(raw: str | None):
    if not raw:
        return None
    s = raw.strip().strip("[]")
    if s.count(":") == 1 and "." in s:  # 1.2.3.4:5678
        s = s.split(":")[0]
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        return None
    return ip.ipv4_mapped if ip.version == 6 and ip.ipv4_mapped else ip


def client_ip() -> str | None:
    """프록시가 붙인 X-Forwarded-For의 마지막 값, 없으면 직접 연결 주소(이 PC에서 열면 None)."""
    xff = [p.strip() for p in (st.context.headers.get("X-Forwarded-For") or "").split(",") if p.strip()]
    return xff[-1] if xff else st.context.ip_address


def is_allowed(raw: str | None) -> bool:
    ip = parse_ip(raw)
    return ip is not None and any(ip.version == n.version and ip in n for n in allowed_networks())


def _log(raw: str | None, ok: bool) -> None:
    h = st.context.headers
    row = {"시각": dt.datetime.now().isoformat(timespec="seconds"), "접속IP": raw or "확인 불가", "결과": "허용" if ok else "차단",
           "X-Forwarded-For": h.get("X-Forwarded-For") or "", "직접연결": st.context.ip_address or "localhost",
           "Host": h.get("Host") or "", "브라우저": (h.get("User-Agent") or "")[:120]}
    try:
        with _LOCK:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            new = not LOG_FILE.exists()
            with LOG_FILE.open("a", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
    except OSError:
        pass


def enforce() -> None:
    """외부 공개 화면이면 허용 IP인지 보고, 아니면 안내만 띄우고 멈춘다(앱 내용·데이터는 그리지 않음)."""
    if not EXTERNAL:
        return
    raw = client_ip()
    ok = is_allowed(raw)
    key = f"{raw}|{ok}"
    if st.session_state.get("_guard_logged") != key:  # 세션마다 한 번(IP나 결과가 바뀌면 다시) 기록
        _log(raw, ok)
        st.session_state["_guard_logged"] = key
    if ok:
        return
    st.markdown("### 접속이 허용되지 않은 IP입니다")
    st.markdown(f"접속 IP: **{raw or '확인 불가'}**")
    st.caption("이 화면은 담당자가 지정한 IP에서만 열립니다. 위 IP를 담당자에게 알려 주세요.")
    st.stop()
