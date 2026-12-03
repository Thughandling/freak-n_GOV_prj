"""접속관리.json 편집·검사(12-03 사용자 지시 「접속관리 json도 관리하자」).

사용(재설계 폴더의 접속관리_편집.cmd가 부른다):
  python access_admin.py edit    메모장으로 열고, 메모장을 닫으면 바로 검사
  python access_admin.py check   검사만: 문법 · IP 형식 · 같은 IP 중복 · 허용 목록 표 · 최근 막힌 IP
접속관리.json이 없으면 예전 접속허용_IP.txt에서 만들어 준다(한 번만).
"""
from __future__ import annotations

import csv
import datetime as dt
import ipaddress
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import access_guard as ag  # noqa: E402


def _w(s: int, text: str) -> str:
    """한글 폭을 2칸으로 보고 오른쪽을 공백으로 채운다(표 정렬용)."""
    width = sum(2 if ord(ch) > 0x1100 else 1 for ch in text)
    return text + " " * max(0, s - width)


def migrate_txt() -> bool:
    if ag.ACCESS_JSON.exists() or not ag.ALLOW_FILE.exists():
        return False
    rows = [{"ip": str(n), "이름": m, "구분": "", "메모": "접속허용_IP.txt에서 옮김", "추가일": f"{dt.date.today()}", "사용": True}
            for n, m in ag._entries_from_txt()]
    body = ",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in rows)
    ag.ACCESS_JSON.write_text("{\n  \"허용\": [\n" + body + "\n  ]\n}\n", encoding="utf-8")
    return True


def recent_blocked(limit: int = 8) -> list[tuple[str, str, int]]:
    """접속기록.csv에서 지금 목록으로도 막히는 IP(최근 순): (IP, 마지막 시각, 횟수)."""
    if not ag.LOG_FILE.exists():
        return []
    seen: dict[str, list] = {}
    with ag.LOG_FILE.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ip = r.get("접속IP") or ""
            if r.get("결과") == "차단" and ag.parse_ip(ip) and not ag.is_allowed(ip):
                s = seen.setdefault(ip, [ip, "", 0])
                s[1], s[2] = r.get("시각", ""), s[2] + 1
    return sorted((tuple(v) for v in seen.values()), key=lambda t: t[1], reverse=True)[:limit]


def check() -> int:
    path = ag.ACCESS_JSON
    print(f"접속관리 파일: {path}")
    if not path.exists():
        print("  파일이 없습니다. 외부 링크는 모두 막힙니다.")
        return 1
    try:
        rows = ag.read_access_json()
    except ValueError as e:
        print("\n[오류] JSON 문법이 틀렸습니다. 고치기 전까지는 직전에 제대로 읽은 목록을 계속 씁니다.")
        print(f"  위치: {e.lineno}번째 줄 {e.colno}번째 글자 근처" if hasattr(e, "lineno") else f"  {e}")
        print("  흔한 원인: 항목 사이 쉼표(,) 빠짐 · 마지막 항목 뒤 쉼표 · 따옴표(\") 짝이 안 맞음 · true/false 대신 다른 글자")
        return 1
    problems, seen = [], {}
    print(f"\n{'번호':<4}{_w(20, 'IP')}{_w(30, '이름')}{_w(18, '구분')}사용")
    for k, r in enumerate(rows, start=1):
        ip, use = str(r.get("ip", "")).strip(), r.get("사용", True)
        try:
            net = ipaddress.ip_network(ip, strict=False)
        except ValueError:
            problems.append(f"{k}번 IP 형식이 틀렸습니다: 「{ip}」(이 항목은 허용되지 않음)")
            net = None
        if use not in (True, False):
            problems.append(f"{k}번 「사용」은 true 또는 false로 적어야 합니다: 「{use}」")
        if net is not None:
            if str(net) in seen:
                problems.append(f"{k}번 IP가 {seen[str(net)]}번과 같습니다: {net}")
            seen.setdefault(str(net), k)
        mark = "예" if use is True else ("아니오(막음)" if use is False else "?")
        print(f"{k:<4}{_w(20, ip)}{_w(30, str(r.get('이름', ''))[:15])}{_w(18, str(r.get('구분', ''))[:9])}{mark}")
    on = sum(1 for r in rows if r.get("사용", True) is True)
    print(f"\n허용 {on}개 · 막음 {len(rows) - on}개")
    if problems:
        print("\n[확인 필요]")
        for p in problems:
            print("  - " + p)
    else:
        print("오류 없음 — 저장한 내용이 다음 새로고침부터 적용됩니다.")
    rb = recent_blocked()
    if rb:
        print("\n최근 막힌 IP(지금 목록으로도 막힘, 최근 순) — 아는 사람이면 위 목록에 추가하세요")
        for ip, ts, n in rb:
            print(f"  {_w(18, ip)} 마지막 {ts.replace('T', ' ')} · {n}회")
    return 1 if problems else 0


def edit() -> int:
    if migrate_txt():
        print(f"예전 접속허용_IP.txt를 {ag.ACCESS_JSON.name}로 옮겼습니다.")
    if not ag.ACCESS_JSON.exists():
        ag.ACCESS_JSON.write_text("{\n  \"허용\": [\n  ]\n}\n", encoding="utf-8")
    print("메모장을 닫으면 바로 검사합니다…")
    subprocess.run(["notepad.exe", str(ag.ACCESS_JSON)])
    return check()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    sys.exit(edit() if cmd == "edit" else check())
