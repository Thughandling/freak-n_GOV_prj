"""허용 IP 목록 편집·검사(12-03 사용자 지시: 「편하게 note에 저장하면 그걸 변환」).

사람은 work/접속허용_IP.txt 만 메모장으로 고친다(한 줄에 「IP  이름」). 관리 기록 work/접속관리.json은 자동으로 맞춘다.
사용(재설계 폴더의 접속관리_편집.cmd가 부른다):
  python access_admin.py edit    메모장으로 txt를 열고, 메모장을 닫으면 검사 + JSON 갱신
  python access_admin.py check   검사 + JSON 갱신만: 인식한 목록 · IP를 못 찾은 줄 · 중복 · 최근 막힌 IP
txt가 없고 JSON만 있으면 JSON의 사용 중 항목으로 txt를 만들어 준다.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import access_guard as ag  # noqa: E402

for _s in (sys.stdout, sys.stderr):  # 명령 창(코드 949)에서 못 쓰는 글자가 있어도 멈추지 않게
    try:
        _s.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

HEADER = """# 외부 링크(8662) 접속 허용 목록 — 한 줄에 「IP  이름」. 저장하면 다음 새로고침부터 바로 적용됩니다.
# 예) 203.0.113.7   홍길동        대역은 203.0.113.0/24 처럼 적습니다.
# 빼려면 그 줄을 지우거나 맨 앞에 # 을 붙입니다. # 으로 시작하는 줄은 설명입니다.
# 추가일·해제일 같은 관리 기록은 같은 폴더의 접속관리.json에 자동으로 남습니다(그 파일은 고치지 않아도 됩니다).
"""


def _w(s: int, text: str) -> str:
    """한글 폭을 2칸으로 보고 오른쪽을 공백으로 채운다(표 정렬용)."""
    width = sum(2 if ord(ch) > 0x1100 else 1 for ch in text)
    return text + " " * max(0, s - width)


def ensure_txt() -> bool:
    """txt가 없으면 접속관리.json의 사용 중 항목으로 만든다."""
    if ag.ALLOW_FILE.exists():
        return False
    rows = []
    if ag.ACCESS_JSON.exists():
        try:
            rows = [r for r in ag.read_access_json() if r.get("사용", True) is True]
        except (ValueError, OSError):
            rows = []
    body = "".join(f"{_w(18, str(r.get('ip', '')))} {r.get('이름', '')}\n" for r in rows)
    ag.ALLOW_FILE.write_text(HEADER + "\n" + body, encoding="utf-8")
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
    path = ag.ALLOW_FILE
    print(f"허용 목록: {path}")
    if not path.exists():
        print("  파일이 없습니다. 외부 링크는 모두 막힙니다.")
        return 1
    text = ag._decode(path.read_bytes())
    pairs, problems, first = [], [], {}
    for no, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        got = ag.parse_allow_text(line)
        if not got:
            why = "IP 형식이 틀려(숫자는 0~255)" if ag._IPV4.search(s) else "IP를 찾지 못해"
            problems.append(f"{no}번째 줄은 {why} 허용하지 않습니다: 「{s[:40]}」")
        if len(got) > 1:
            problems.append(f"{no}번째 줄에 IP가 {len(got)}개 붙어 있습니다(각각 허용함). 한 줄에 하나씩 나누면 보기 쉽습니다.")
        for ip, name in got:
            if ip in first:
                problems.append(f"{no}번째 줄 {ip}는 {first[ip]}번째 줄과 같은 IP입니다(앞 줄 이름을 씀)")
                continue
            first[ip] = no
            pairs.append((ip, name))
    print(f"\n{'번호':<4}{_w(20, 'IP')}{_w(30, '이름')}구분")
    for k, (ip, name) in enumerate(pairs, start=1):
        print(f"{k:<4}{_w(20, ip)}{_w(30, name[:15] or '(이름 없음)')}{ag.kind_of(ip)}")
    print(f"\n허용 {len(pairs)}개")
    if problems:
        print("\n[확인 필요]")
        for p in problems:
            print("  - " + p)
    else:
        print("문제 없음 - 다음 새로고침부터 적용됩니다.")
    try:
        rows = ag.sync_json(pairs)
        off = sum(1 for r in rows if r.get("사용") is False)
        print(f"관리 기록 갱신: {ag.ACCESS_JSON}" + (f" (목록에서 뺀 IP {off}개는 해제일과 함께 보관)" if off else ""))
    except OSError as e:
        print(f"관리 기록(JSON)을 쓰지 못했습니다: {e}")
    rb = recent_blocked()
    if rb:
        print("\n최근 막힌 IP(지금 목록으로도 막힘, 최근 순) - 아는 사람이면 위 목록에 한 줄 추가하세요")
        for ip, ts, n in rb:
            print(f"  {_w(18, ip)} 마지막 {ts.replace('T', ' ')} · {n}회")
    return 1 if problems else 0


def edit() -> int:
    if ensure_txt():
        print(f"{ag.ALLOW_FILE.name}를 만들었습니다(접속관리.json의 사용 중 항목).")
    print("메모장을 닫으면 바로 검사합니다…")
    subprocess.run(["notepad.exe", str(ag.ALLOW_FILE)])
    return check()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "init":
        print("만듦" if ensure_txt() else "이미 있음")
        sys.exit(0)
    sys.exit(edit() if cmd == "edit" else check())
