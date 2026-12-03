"""외부 공개 주소의 접속 IP 제한(12-03 사용자 지시 「내가 지정한 IP만 접근 가능하도록」).

KLID_EXTERNAL=1 로 띄운 화면(외부 공개 주소가 연결되는 8662)에서만 동작한다. 이 PC 전용 8660에는 영향이 없다.
- 접속 IP: 앞단 프록시(Tailscale Funnel)가 붙이는 X-Forwarded-For의 **마지막 값**. 접속자가 이 헤더를 꾸며 보내도
  프록시가 실제 주소를 맨 뒤에 덧붙이므로 마지막 값은 꾸밀 수 없다. IP를 알 수 없으면 막는다.
- 허용 목록 입력: work/접속허용_IP.txt — 메모장으로 한 줄에 「IP  이름」(예: 203.0.113.7  홍길동, # 는 있어도 없어도 됨).
  맨 앞이 # 인 줄은 설명(허용 안 함). 저장하면 다음 새로고침부터 바로 적용된다(다시 띄울 필요 없음).
  줄바꿈이 빠져 한 줄에 IP가 둘 이상 붙어 있어도 각각 허용한다(12-03 실제로 있었던 실수).
- 관리 기록: work/접속관리.json — txt가 바뀔 때마다 자동으로 다시 만든다(화면이 목록을 읽을 때 · 접속관리_편집.cmd로 검사할 때. 12-03 사용자 지시 「note에 저장하면 네가 변환」).
  항목: ip · 이름 · 구분(Tailscale·사내망·공인, 자동) · 추가일 · 해제일 · 사용. txt에서 지운 IP는 「사용: false」와 해제일로 남는다.
  사람이 직접 고칠 파일이 아니다. txt가 없을 때만 JSON의 사용 중 항목을 읽는다.
- 접속 시도(허용·차단)는 work/접속기록.csv 에 남는다. 「사용자」(이름)는 도우미 대화기록에도 붙는다.
- 실제 txt·JSON은 IP·이름이 있어 공개 저장소에 올리지 않는다(양식: 저장소 루트 접속허용_IP_예시.txt).
"""
from __future__ import annotations

import csv
import datetime as dt
import ipaddress
import json
import os
import re
import threading
from pathlib import Path

import streamlit as st

WORK = Path(__file__).resolve().parent.parent / "work"
ALLOW_FILE = Path(os.environ.get("KLID_ALLOW_FILE") or WORK / "접속허용_IP.txt")  # 사람이 메모장으로 고치는 입력
ACCESS_JSON = Path(os.environ.get("KLID_ACCESS_JSON") or WORK / "접속관리.json")  # 자동으로 만드는 관리 기록
LOG_FILE = Path(os.environ.get("KLID_ACCESS_LOG") or WORK / "접속기록.csv")
EXTERNAL = os.environ.get("KLID_EXTERNAL") == "1"
_LOCK = threading.Lock()
_CACHE: dict = {"mtime": None, "pairs": [], "entries": [], "json_mtime": None}  # txt 수정 시각 · 읽은 목록 · JSON을 맞춘 txt 시각
_IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?)(?![\d.])")
_TAILSCALE = ipaddress.ip_network("100.64.0.0/10")
_PRIVATE = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")]


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # 메모장에서 ANSI(한글 윈도 기본)로 저장한 경우
        return raw.decode("cp949", errors="replace")


def _norm(s: str) -> str:
    """IP·대역 글자를 한 가지 모양으로(단일 주소는 /32 없이). 틀리면 ValueError."""
    net = ipaddress.ip_network(s, strict=False)
    return str(net.network_address) if net.num_addresses == 1 else str(net)


def _clean_name(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("#", " ")).strip(" \t-—:|,")


def parse_allow_text(text: str) -> list[tuple[str, str]]:
    """메모장 txt → [(IP 또는 대역, 이름)]. # 로 시작하는 줄은 설명. 한 줄에 IP가 여럿이면 각각(줄바꿈 빠짐 대비)."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        hits = list(_IPV4.finditer(s))
        if not hits:  # IPv6 등: 첫 낱말이 주소면 받는다
            tok = s.split()[0]
            try:
                out.append((_norm(tok), _clean_name(s[len(tok):])))
            except ValueError:
                pass
            continue
        for k, m in enumerate(hits):
            end = hits[k + 1].start() if k + 1 < len(hits) else len(s)
            try:
                out.append((_norm(m.group(1)), _clean_name(s[m.end():end])))
            except ValueError:
                pass  # 300.1.1.1 처럼 틀린 주소는 건너뜀(허용 안 함)
    return out


def kind_of(ip: str) -> str:
    net = ipaddress.ip_network(ip, strict=False)
    if net.version == 4 and net.subnet_of(_TAILSCALE):
        return "Tailscale"
    if any(net.version == p.version and net.subnet_of(p) for p in _PRIVATE):
        return "사내망(사설)"
    return "공인 IP"


def read_access_json(path: Path | None = None) -> list[dict]:
    """접속관리.json의 항목 목록(사용·해제 모두). 문법 오류면 ValueError."""
    data = json.loads(_decode((path or ACCESS_JSON).read_bytes()))
    rows = data.get("허용", []) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("「허용」은 목록이어야 합니다")
    return [r for r in rows if isinstance(r, dict)]


def sync_json(pairs: list[tuple[str, str]]) -> list[dict]:
    """txt 내용으로 접속관리.json을 다시 만든다. 추가일은 처음 본 날, txt에서 빠진 IP는 사용 false·해제일."""
    today = f"{dt.date.today()}"
    try:
        old_rows = read_access_json() if ACCESS_JSON.exists() else []
    except (ValueError, OSError):
        old_rows = []
    old: dict = {}
    for r in old_rows:  # 같은 주소를 다르게 적은 기록(예: 1.2.3.4 와 1.2.3.4/32)은 하나로, 사용 중인 쪽을 남긴다
        try:
            key = _norm(str(r.get("ip", "")).strip())
        except ValueError:
            key = str(r.get("ip"))
        if key not in old or (r.get("사용") is True and old[key].get("사용") is not True):
            old[key] = {**r, "ip": key, "추가일": min(filter(None, [r.get("추가일"), old.get(key, {}).get("추가일")]), default="")}
    rows, seen = [], set()
    for ip, name in pairs:
        if ip in seen:
            continue
        seen.add(ip)
        prev = old.get(ip, {})
        rows.append({"ip": ip, "이름": name or prev.get("이름", ""), "구분": kind_of(ip), "추가일": prev.get("추가일") or today,
                     "해제일": "", "사용": True})
    for ip, prev in old.items():
        if ip not in seen:
            rows.append({"ip": ip, "이름": prev.get("이름", ""), "구분": prev.get("구분") or "", "추가일": prev.get("추가일", ""),
                         "해제일": prev.get("해제일") or today, "사용": False})
    if rows == old_rows:
        return rows  # 바뀐 것이 없으면 다시 쓰지 않는다
    head = {"안내": ["자동 생성 파일 — 직접 고치지 마세요. 허용 IP는 같은 폴더의 접속허용_IP.txt(메모장)에 「IP 이름」 한 줄씩 적습니다.",
                   "txt가 바뀔 때마다 이 파일을 다시 만듭니다. txt에서 지운 IP는 「사용: false」와 해제일로 남습니다."],
            "갱신": dt.datetime.now().isoformat(timespec="seconds"), "원본": ALLOW_FILE.name}
    body = ",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in rows)
    text = json.dumps(head, ensure_ascii=False, indent=2)[:-2] + ",\n  \"허용\": [\n" + body + "\n  ]\n}\n"
    tmp = ACCESS_JSON.with_name(f"{ACCESS_JSON.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, ACCESS_JSON)
    return rows


def allowed_entries() -> list[tuple]:
    """허용 목록의 (대역, 이름). txt를 읽고(바뀌었을 때만 다시 읽음) JSON 관리 기록을 맞춘다. txt가 없으면 JSON의 사용 중 항목."""
    if ALLOW_FILE.exists():
        try:
            mtime = ALLOW_FILE.stat().st_mtime
        except OSError:
            return _CACHE["entries"]
        if mtime != _CACHE["mtime"]:
            pairs = parse_allow_text(_decode(ALLOW_FILE.read_bytes()))
            _CACHE.update(mtime=mtime, pairs=pairs, entries=[(ipaddress.ip_network(ip), name) for ip, name in pairs], json_mtime=None)
        if _CACHE["json_mtime"] != mtime:  # JSON 기록은 txt가 바뀐 뒤 한 번만(실패하면 다음에 다시)
            try:
                with _LOCK:
                    sync_json(_CACHE["pairs"])
                _CACHE["json_mtime"] = mtime
            except OSError:
                pass
        return _CACHE["entries"]
    if ACCESS_JSON.exists():
        try:
            return [(ipaddress.ip_network(str(r["ip"]), strict=False), str(r.get("이름", ""))) for r in read_access_json()
                    if r.get("사용", True) is True]
        except (ValueError, OSError, KeyError):
            return []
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
