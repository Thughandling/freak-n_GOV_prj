"""질문·답변 쌍 검색 — 검수된 질문 표현 가운데 들어온 질문과 가장 가까운 것을 찾아 그 쌍을 돌려준다(12-03 시험판).

점수 = alpha × 의미 점수(로컬 Ollama 임베딩 코사인) + (1 − alpha) × 글자 점수(글자 2개 묶음 TF-IDF 코사인).
벡터 DB 없이 메모리에서 계산한다(쌍 수백~수천 개 규모). 기준선(threshold) 아래면 「쌍 없음」으로 돌려준다.
아직 화면(assistant_reply)에 연결하지 않았다 — 쌍 검수와 기준선 확정 뒤에 연결한다.
"""
from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

OLLAMA = __import__("os").environ.get("KLID_OLLAMA_URL", "http://127.0.0.1:11434")
_STRIP = re.compile(r"[\s「」『』'\"‘’“”.,!?~·…()\[\]/]+")
_TAIL = re.compile(r"(해\s*주세요|해주세요|해\s*줘|알려\s*주세요|알려\s*줘|부탁드립니다|부탁드려요|부탁|인가요|인지요|입니까|나요|예요|이에요|이야|야|요|죠|임|함)$")


def norm(q: str) -> str:
    """띄어쓰기·문장부호·말끝(해줘·인가요 등)을 덜어 낸 비교용 문자열."""
    s = _STRIP.sub("", q.strip().lower())
    for _ in range(2):
        s = _TAIL.sub("", s)
    return s


def grams(q: str) -> Counter:
    s = norm(q)
    return Counter(s[i:i + 2] for i in range(len(s) - 1)) if len(s) > 1 else Counter([s])


def ollama_embed(texts: list[str], model: str) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 64):
        req = urllib.request.Request(f"{OLLAMA}/api/embed", data=json.dumps({"model": model, "input": texts[i:i + 64]}).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out += json.loads(r.read().decode("utf-8"))["embeddings"]
    a = np.asarray(out, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


class PairBank:
    """entries: [{"pair_id", "text"(질문 표현), "answer", ...}] — 한 쌍에 표현이 여러 개면 entry도 여러 개."""

    def __init__(self, entries: list[dict], embed=None, alpha: float = 0.5):
        self.entries, self.embed, self.alpha = entries, embed, alpha
        docs = [grams(e["text"]) for e in entries]
        df = Counter(g for d in docs for g in d)
        n = max(len(docs), 1)
        self.idf = {g: math.log(1 + n / c) for g, c in df.items()}
        self.idf_new = math.log(1 + n)  # 저장된 표현에 없던 글자 묶음
        self.kw = [self._weigh(d) for d in docs]
        self.vec = embed([e["text"] for e in entries]) if embed and alpha > 0 else None

    def _weigh(self, d: Counter) -> tuple[dict, float]:
        w = {g: (1 + math.log(c)) * self.idf.get(g, self.idf_new) for g, c in d.items()}
        return w, math.sqrt(sum(v * v for v in w.values())) or 1.0

    def scores(self, q: str, qvec: np.ndarray | None = None) -> np.ndarray:
        w, nq = self._weigh(grams(q))
        kw = np.array([sum(v * dw.get(g, 0.0) for g, v in w.items()) / (nq * dn) for dw, dn in self.kw], dtype=np.float32)
        if self.vec is None:
            return kw
        if qvec is None:
            qvec = self.embed([q])[0]
        return self.alpha * (self.vec @ qvec) + (1 - self.alpha) * kw

    def search(self, q: str, threshold: float = 0.0, qvec: np.ndarray | None = None) -> dict | None:
        """가장 가까운 쌍(점수 포함). 기준선 아래면 None."""
        s = self.scores(q, qvec)
        i = int(np.argmax(s))
        return {**self.entries[i], "score": float(s[i])} if s[i] >= threshold else None


def load_bank(path: Path, embed=None, alpha: float = 0.5, only_reviewed: bool = True) -> PairBank:
    """jsonl(id · question · variants[] · answer · reviewed)에서 쌍 은행을 만든다. 기본은 검수된 쌍만."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        if only_reviewed and not p.get("reviewed"):
            continue
        for t in [p["question"], *p.get("variants", [])]:
            entries.append({"pair_id": p["id"], "text": t, "answer": p["answer"], "store_as": p.get("store_as", ""), "tool_call": p.get("tool_call", "")})
    return PairBank(entries, embed, alpha)


# ───────────────────────── 되묻기(12-04) ─────────────────────────
# 바로 답하지 않고 「어느 화면·어느 칸인지」 또는 「이 질문이 맞는지」를 되묻는 경우를 가려낸다.
MAP_SCREENS = {"③": "③ 분류 현황 지도", "④": "④ 공백 진단 지도", "⑤": "⑤ 기관 비교 지도"}
_ELEM = re.compile(r"칸|지도|색|숫자|테두리|점선|실선|진하|연하|/\s*\d")           # 지도 요소를 가리키는 말
_SCREEN = {"③": re.compile(r"③|3\s*번|분류\s*(지도|현황|화면)"), "④": re.compile(r"④|4\s*번|진단|공백"), "⑤": re.compile(r"⑤|5\s*번|비교")}


def screens_in(q: str) -> set[str]:
    return {k for k, p in _SCREEN.items() if p.search(q)}


def decide(bank: PairBank, q: str, qvec: np.ndarray | None = None, t_answer: float = 0.70, t_ask: float = 0.60, margin: float = 0.03) -> dict:
    """action = answer(쌍으로 답함) · clarify(되묻기) · none(쌍 없음 → 다음 단계).
    entries 선택 키: group(같은 답으로 묶는 쌍) · fixed(고정 답 쌍인지, 기본 True) · screens(이 답이 해당하는 지도 화면 ③④⑤).
    되묻기 ① 화면: 지도 요소를 묻는데 어느 화면인지 말하지 않았고, 찾은 답이 일부 화면에만 해당할 때
    되묻기 ② 후보: 점수가 t_ask~t_answer 사이이거나, 1·2순위 쌍 점수 차가 margin 안일 때 후보 질문을 보여 줌."""
    s = bank.scores(q, qvec)
    best: dict[str, tuple[float, int]] = {}
    for i, e in enumerate(bank.entries):
        g = e.get("group") or e["pair_id"]
        if g not in best or s[i] > best[g][0]:
            best[g] = (float(s[i]), i)
    rank = sorted(best.items(), key=lambda kv: -kv[1][0])
    (g1, (s1, i1)), top = rank[0], bank.entries[rank[0][1][1]]
    cands = [{"group": g, "score": sc, "text": bank.entries[i]["text"], "fixed": bank.entries[i].get("fixed", True)} for g, (sc, i) in rank[:3]]
    out = {"group": g1, "score": s1, "entry": top, "candidates": cands}
    if not top.get("fixed", True):                     # 기능 연결·안내 쌍이 1순위 → 고정 답으로는 답하지 않음
        return {**out, "action": "none"}
    if s1 < t_ask:
        return {**out, "action": "none"}
    named, scr = screens_in(q), set(top.get("screens") or [])
    if scr and _ELEM.search(q):
        if named and not (named & scr):                # 다른 화면을 물었는데 그 화면용 답이 없음
            return {**out, "action": "none", "why": "물은 화면용 답이 없음"}
        if not named and scr != set(MAP_SCREENS):
            return {**out, "action": "clarify", "kind": "화면", "options": list(MAP_SCREENS.values()),
                    "message": "어느 화면의 칸을 말씀하시는지 알려 주세요. " + " / ".join(MAP_SCREENS.values())}
    fx = [c for c in cands if c["fixed"]]
    close = len(fx) > 1 and fx[0]["score"] - fx[1]["score"] < margin
    if s1 < t_answer or close:
        opts = [c["text"] for c in (fx[:3] if close else fx[:2])]
        return {**out, "action": "clarify", "kind": "후보", "options": opts + ["해당 없음"],
                "message": "질문을 아래 가운데 어느 것으로 이해하면 될지 골라 주세요. " + " / ".join(f"{k}) {t}" for k, t in enumerate(opts + ["해당 없음"], 1))}
    return {**out, "action": "answer"}


# ───────────────────────── 범위 밖 안내 쌍 · 화면/영역/요소 표시 · 현재 화면(12-04 오후) ─────────────────────────
# entries 선택 키: kind(fixed 고정 답 · guide 범위 밖 안내 · func 기능으로 넘길 질문) · tags{screens, area, elements} · answer
# ctx = {"page": 사용자가 지금 보고 있는 화면(입력 · 분류 현황 · 공백 진단 · 기관 비교)}
PAGE_CODE = {"입력": "입력", "분류 현황": "③", "공백 진단": "④", "기관 비교": "⑤"}
SCREEN_NAME = {"입력": "①② 기관명 · 데이터목록", "③": "③ 분류 현황", "④": "④ 공백 진단", "⑤": "⑤ 기관 비교", "도우미": "도우미", "업로드": "데이터 업로드"}
AREA_LABEL = {"지도": "지도의 칸", "요약 띠": "화면 위쪽 요약 숫자", "표": "선택 카테고리 표", "목록": "목록", "현황 탭": "아래 현황 그래프"}
_EL = {"숫자": re.compile(r"숫자|\d\s*/\s*\d|슬래시|분수"),
       "색": re.compile(r"색|파랑|파란|푸른|초록|녹색|노랑|노란|황색|주황|빨강|빨간|적색|회색|진하|진한|연하|연한|짙"),
       "테두리": re.compile(r"테두리|점선|실선|외곽선|굵은\s*선"),
       "클릭": re.compile(r"누르|눌러|눌렀|클릭|찍으면|선택하면"),
       "그래프": re.compile(r"그래프|막대|차트")}
_AR_BAND = re.compile(r"맨\s*위|위쪽|위에|상단|윗부분|윗줄|꼭대기|나란히")


def area_in(q: str) -> str | None:
    """질문이 가리키는 화면 안 영역. 못 읽으면 None."""
    if "띠" in q:
        return "요약 띠"
    if re.search(r"그래프|막대|차트|탭", q):
        return "현황 탭"
    if re.search(r"목록|리스트", q) and re.search(r"행|줄", q) and "데이터목록" not in q.replace(" ", ""):
        return "목록"
    if re.search(r"지도|격자|타일", q):
        return "지도"
    if re.search(r"표(?![준시현])", q) and not re.search(r"지도", q):
        return "표"
    if _AR_BAND.search(q) and "칸" not in q:
        return "요약 띠"
    if re.search(r"칸|네모", q):
        return "지도"
    return None


_OTHER_SCREEN = re.compile(r"(앞|이전|전|다른|다음|아까)\s*(화면|단계|페이지)|아까")   # 지금 화면이 아닌 곳을 가리키는 말


def _kind(e: dict) -> str:
    return e.get("kind") or ("fixed" if e.get("fixed", True) else "func")


def decide2(bank: PairBank, q: str, qvec: np.ndarray | None = None, ctx: dict | None = None,
            t_answer: float = 0.70, t_ask: float = 0.60, margin: float = 0.03, near: float = 0.05, page_gap: float = 0.10) -> dict:
    """action = answer(고정 답) · guide(범위 밖 안내) · clarify(되묻기: 화면 · 영역 · 후보) · none(다음 단계로).
    ① 1순위가 안내 쌍이고 점수가 t_answer 이상이면 안내.
    ② 질문이 화면 요소(숫자·색·테두리·클릭·그래프)를 가리키고 1순위 쌍에 그 요소 표시가 있으면, 같은 요소 표시를 가진 쌍 가운데
       질문이 말한 화면 → 없으면 지금 보고 있는 화면(ctx)의 쌍으로 좁힌다. 좁혀지지 않으면 빠진 단계(화면 또는 영역)만 되묻는다.
    ③ 그 밖에는 점수가 t_ask~t_answer 사이이거나 1·2순위가 margin 안이면 후보를 되묻되, 두 후보의 화면 표시가 갈리고 한쪽만 지금 화면이면 그쪽으로 답한다.
    ④ 질문이 화면을 말하지 않았는데 1순위가 다른 결과 화면(③④⑤) 전용 답이고, 지금 보는 화면용 답이 page_gap 안에 있으면 지금 화면용 답으로 답한다(12-05)."""
    s = bank.scores(q, qvec)
    best: dict[str, tuple[float, int]] = {}
    for i, e in enumerate(bank.entries):
        g = e.get("group") or e["pair_id"]
        if g not in best or s[i] > best[g][0]:
            best[g] = (float(s[i]), i)
    rank = sorted(best.items(), key=lambda kv: -kv[1][0])
    ent = lambda g: bank.entries[best[g][1]]
    tags = lambda g: ent(g).get("tags") or {}
    (g1, (s1, _)), top = rank[0], ent(rank[0][0])
    cands = [{"group": g, "score": sc, "text": bank.entries[i]["text"], "kind": _kind(bank.entries[i]), "fixed": _kind(bank.entries[i]) == "fixed", "answer": bank.entries[i].get("answer", "")} for g, (sc, i) in rank[:5]]
    out = {"group": g1, "score": s1, "entry": top, "candidates": cands, "via": ""}
    k = _kind(top)
    if k == "guide":
        return {**out, "action": "guide" if s1 >= t_answer else "none", "message": top.get("answer", "")}
    if k != "fixed" or s1 < t_ask:
        return {**out, "action": "none"}
    page = PAGE_CODE.get((ctx or {}).get("page", ""))
    named = screens_in(q)
    el = next((e for e, p in _EL.items() if p.search(q) and e in (tags(g1).get("elements") or [])), None)
    if el:
        area = area_in(q)
        pool = {g: sc for g, (sc, i) in best.items() if _kind(bank.entries[i]) == "fixed" and el in (tags(g).get("elements") or [])}
        if area:
            pool = {g: sc for g, sc in pool.items() if tags(g).get("area") == area}
            if not pool:
                return {**out, "action": "none", "why": f"「{area}」의 {el}에 대한 답이 없음"}
        scr = named or ({page} if page in MAP_SCREENS else set())
        label = lambda g, only=None: " · ".join(x for x in ("/".join(SCREEN_NAME[c] for c in tags(g).get("screens", []) if not only or c in only), AREA_LABEL.get(tags(g).get("area", ""), "")) if x)
        ask = lambda kind, gs, head: {**out, "action": "clarify", "kind": kind, "option_groups": gs, "options": [label(g, scr or None) for g in gs] + ["해당 없음"],
                                      "message": head + " " + " / ".join(f"{n}) {t}" for n, t in enumerate([label(g, scr or None) for g in gs] + ["해당 없음"], 1))}
        if scr:
            hit = {g: sc for g, sc in pool.items() if set(tags(g).get("screens", [])) & scr}
            if not hit:
                if named:
                    return {**out, "action": "none", "why": "물은 화면용 답이 없음"}
                scr = set()                              # 지금 화면에는 그 요소에 대한 답이 없음 → 화면을 되물음
            else:
                pool = hit
        order = sorted(pool, key=lambda g: -pool[g])
        b = order[0]
        if pool[b] < t_ask:
            return {**out, "action": "none"}
        if not scr and len({tuple(tags(g).get("screens", [])) for g in order}) > 1:
            return ask("화면", order[:4], f"어느 화면의 {el}{'을' if el in ('색', '클릭') else '를'} 말씀하시는지 골라 주세요.")
        rivals = [g for g in order[1:] if tags(g).get("area") != tags(b).get("area") and pool[b] - pool[g] < near]
        if rivals and not area:
            return ask("영역", [b] + rivals[:2], f"화면의 어느 부분에 있는 {el}인지 골라 주세요.")
        return {**out, "action": "answer", "group": b, "score": pool[b], "entry": ent(b), "via": "named" if named else ("ctx" if scr else "tag"),
                "note": "" if named or not scr else f"지금 보고 계신 {SCREEN_NAME[page]} 화면 기준으로 답했습니다. 다른 화면을 말씀하신 것이면 화면 이름을 함께 적어 주세요."}
    s_top = set(tags(g1).get("screens") or [])
    if page in MAP_SCREENS and not named and not _OTHER_SCREEN.search(q) and s_top and s_top <= set(MAP_SCREENS) and page not in s_top:
        here = next((c for c in cands[1:3] if c["fixed"] and page in (tags(c["group"]).get("screens") or []) and c["score"] >= t_ask and s1 - c["score"] <= page_gap), None)
        if here:
            return {**out, "action": "answer", "group": here["group"], "score": here["score"], "entry": ent(here["group"]), "via": "ctx",
                    "note": f"지금 보고 계신 {SCREEN_NAME[page]} 화면 기준으로 답했습니다. 다른 화면을 말씀하신 것이면 화면 이름을 함께 적어 주세요."}
    fx = [c for c in cands if c["fixed"]]
    close = len(fx) > 1 and fx[0]["score"] - fx[1]["score"] < margin
    if close and page and not named:
        a, b2 = set(tags(fx[0]["group"]).get("screens", [])), set(tags(fx[1]["group"]).get("screens", []))
        if a and b2 and (page in a) != (page in b2):
            pick = fx[0] if page in a else fx[1]
            if pick["score"] >= t_answer:
                return {**out, "action": "answer", "group": pick["group"], "score": pick["score"], "entry": ent(pick["group"]), "via": "ctx", "note": ""}
    if s1 < t_answer or close:
        ops = fx[:3] if close else fx[:2]
        texts = [c["text"] for c in ops] + ["해당 없음"]
        return {**out, "action": "clarify", "kind": "후보", "option_groups": [c["group"] for c in ops], "options": texts,
                "message": "질문을 아래 가운데 어느 것으로 이해하면 될지 골라 주세요. " + " / ".join(f"{n}) {t}" for n, t in enumerate(texts, 1))}
    return {**out, "action": "answer", "note": ""}


def load_store(folder: Path, model: str = "bge-m3:latest") -> PairBank:
    """화면에서 쓰는 쌍 저장소(store.json + 미리 계산한 벡터 vec.npy). 벡터가 없거나 표현 수가 다르면 다시 계산해 저장한다."""
    folder = Path(folder)
    entries = json.loads((folder / "store.json").read_text(encoding="utf-8"))
    vp = folder / "vec.npy"
    vec = np.load(vp) if vp.exists() else None
    if vec is None or len(vec) != len(entries):
        vec = ollama_embed([e["text"] for e in entries], model)
        np.save(vp, vec)
    return PairBank(entries, lambda ts: vec if len(ts) == len(entries) else ollama_embed(ts, model), 1.0)


_FOLLOW = re.compile(r"안\s*나오|나오지\s*않|안\s*나와|그게\s*아니|그거\s*말고|그것\s*말고|아니\s*그|다시\s|다시$|전체|전부|다\s*보여|더\s*자세|자세히|그럼|그러면|그건|그거|그래서|왜\s*안|말고")


def respond(bank: PairBank, asst, q: str, org: str, page: str | None, pending: dict | None, verify=None, rag=None, rescue=None, strong: float = 0.75,
            prev: dict | None = None) -> tuple[dict | None, dict | None]:
    """도우미 화면용. prev = 바로 앞 질문 {"q": 질문, "group": 그때 답한 쌍 묶음 또는 ""}.
    짧은 뒷말(「전체가 다 나오지 않아」「그거 말고」)인데 그 말만으로는 답을 정하지 못하면, 앞 질문과 이어 붙여 한 번 더 찾는다(12-07).
    사용자의 입력 글은 바꾸지 않는다 — 이어 붙인 글은 검색에만 쓴다."""
    m, nxt = _respond_once(bank, asst, q, org, page, pending, verify, rag, rescue, strong)
    if not prev or not prev.get("q") or (pending and q.strip() in pending) or len(q.strip()) > 30 or not _FOLLOW.search(q):
        return m, nxt
    why = (m or {}).get("route", {}).get("reason", "")
    sc = re.search(r" (\d\.\d\d)", why)
    sure = why.startswith("고정 답") and sc and float(sc.group(1)) >= strong
    if sure or (m is None and asst.route(q, org, use_llm=False).tool != "none"):
        return m, nxt
    m2, _ = _respond_once(bank, asst, prev["q"].strip() + " " + q.strip(), org, page, None, verify, None, rescue, strong)
    why2 = (m2 or {}).get("route", {}).get("reason", "")
    if why2.startswith("고정 답") and why2.split()[2] != prev.get("group"):
        m2["route"]["reason"] = why2 + " · 앞 질문과 이어서"
        return m2, None
    return m, nxt


_ASKS_MEANING = re.compile(r"뭐|뭘|뭔|무슨|무엇|뜻|의미|이란|란\??$|말하는|가리키|어떻게|왜|차이|어디")
_SHOW = re.compile(r"보여|띄워|요약")


def _respond_once(bank: PairBank, asst, q: str, org: str, page: str | None, pending: dict | None, verify=None, rag=None, rescue=None, strong: float = 0.75) -> tuple[dict | None, dict | None]:
    """도우미 화면용(시험 화면에서만 켬): (답 메시지 또는 None, 다음 질문에서 쓸 되묻기 선택지).
    None이면 기존 흐름(기능 선택)으로 넘긴다. pending = 직전에 되물은 선택지 {보기 글: 쌍 묶음}."""
    by_group = {}
    for e in bank.entries:
        by_group.setdefault(e.get("group") or e["pair_id"], e)
    mk = lambda text, why, follow=None: {"text": text, "followups": follow or [], "route": {"tool": "pair", "via": "쌍 검색", "my": org, "reason": why}}
    if pending and q.strip() in pending:
        g = pending[q.strip()]
        if g is None:
            return mk("알겠습니다. 이 질문은 답을 찾지 못한 질문으로 기록해 두겠습니다. 다른 말로 다시 물어보시거나 화면 이름을 함께 적어 주세요.", "되물음 → 해당 없음"), None
        return mk(by_group[g]["answer"], f"되물음 → 고정 답 {g}"), None
    from assistant import OUTSIDE
    r = asst.route(q, org, use_llm=False)
    if r.reason.startswith(OUTSIDE):
        return None, None
    rest = q
    for c, _ in asst.find_cities(q):                       # 기관명만 입력한 경우(「순천시」)는 쌍 검색을 하지 않는다 — 저장된 예시의 기관명에 끌려 엉뚱한 안내가 나가던 문제(12-07)
        rest = rest.replace(c, "").replace(c[:-1] if c.endswith("시") and len(c) >= 3 else c, "")
    if asst.find_cities(q) and len(norm(rest)) <= 1:
        return None, None
    d = decide2(bank, q, None, ctx={"page": page} if page else None)
    why = lambda: f"{d['group']} {d['score']:.2f}"
    func = bool(asst.find_cities(q) or r.category)
    top = d["candidates"][0]
    # 처리 순서(12-07 고도화)
    # ① 범위 밖 안내 쌍이 1순위(t_answer 이상)면 안내가 먼저 — 시 이름이 든 「값을 알려 달라」는 질문이 현황 조회로 넘어가 틀린 답을 내는 것보다 안내가 안전하다.
    if d["action"] == "guide":
        return mk(d["message"], f"범위 밖 안내 {why()}"), None
    # ② 기능 요청(시 이름·카테고리가 있고 규칙이 기능을 고름)은 기능이 먼저.
    #    다만 시 이름이 없는데 카테고리로만 읽힌 질문은, 고정 답 쌍이 1순위로 뚜렷하면(strong 이상) 고정 답으로 답한다(「왜 확보 검토로 나와요」 같은 화면 질문이 칸 근거 기능으로 가던 문제).
    #    시 이름은 있는데 규칙이 기능을 고르지 못한 질문도 「기능 밖」으로 보내지 않고 쌍 검색을 이어 간다.
    strong_fixed = d["action"] == "answer" and top["kind"] == "fixed" and d["score"] >= strong and not asst.find_cities(q)
    if func and r.tool != "none" and not strong_fixed:
        return None, None
    if verify:                                             # 재순위 모델로 쌍 검색 결과 확인(rag_search.verify_pair)
        d = verify(d, q)
    # 결과를 보여 달라는 요청(「분류 지도 보여줘」「확보 우선순위 높은 카테고리는?」)이 용어 정의 답에 가로채이지 않게 한다(12-07).
    # 규칙이 현황 조회를 골랐고 뜻·방법·까닭을 묻는 말이 없을 때: 보여 달라는 말이 있거나 걸린 쌍이 용어 정의(GL)면 기능으로 넘긴다.
    if r.tool == "status" and not _ASKS_MEANING.search(q) and (_SHOW.search(q) or (d["action"] in ("answer", "clarify") and str(d.get("group", "")).startswith("GL-"))):
        return None, None
    if _SHOW.search(q) and not _ASKS_MEANING.search(q) and d["action"] in ("answer", "clarify") and str(d.get("group", "")).startswith("GL-"):
        return None, None                                  # 「분류 지도 보여줘」: 규칙이 기능을 못 골라도 용어 정의로 답하지 않고 기능 선택(sLLM)으로 넘긴다
    if d["action"] == "guide":                             # 재순위 확인에서 범위 밖 안내로 바뀐 경우
        return mk(d["message"], f"범위 밖 안내(재순위) {why()}"), None
    if d["action"] == "clarify" and d.get("kind") == "후보" and d.get("rr_p") is not None and d["rr_p"] < 0.02 and d["score"] < 0.70:
        d = {**d, "action": "none", "why": "후보가 질문과 맞지 않음"}   # 맞지 않는 보기로 되묻지 않는다
    if d["action"] == "none":
        if r.tool == "none":                               # 규칙이 기능을 고르지 못한 질문 → 바로 「기능 밖」으로 보내지 않고 후보를 한 번 더 살핀다
            resc = rescue(d, q) if rescue else None
            if resc and resc["action"] == "answer":
                return mk(by_group[resc["group"]]["answer"], f"고정 답 {resc['group']} {resc['score']:.2f} · 후보 재확인"), None
            if resc and resc["action"] == "guide":
                return mk(resc["message"], f"범위 밖 안내 {resc['group']} {resc['score']:.2f} · 후보 재확인"), None
            if rag:                                        # 쌍도 기능도 아닌 질문 → 문서 조각 검색 + sLLM 생성
                g = rag(q)
                if g["action"] == "rag":
                    return mk(g["text"] + "\n\n(검수된 고정 답이 없어 설계서·화면 설명에서 찾아 로컬 sLLM이 작성한 답입니다. 참고한 자료: " + " · ".join(dict.fromkeys(h["title"] for h in g["hits"] if h["id"] in g.get("used", []))) + ")",
                              f"RAG 생성 p={g['p']:.2f} {g['sec']}초"), None
        return None, None
    if d["action"] == "answer":
        return mk(by_group[d["group"]]["answer"] + (("\n\n" + d["note"]) if d.get("note") else ""), f"고정 답 {why()}" + (f" · {d['via']}" if d.get("via") else "")), None
    if d.get("kind") == "후보":                             # 보기 글에 저장된 예시의 기관명이 섞여 나가지 않게 한다(12-07): 같은 쌍의 기관명 없는 표현으로 바꿔 보여 준다
        neutral = lambda g, t: next((e["text"] for e in bank.entries if (e.get("group") or e["pair_id"]) == g and not asst.find_cities(e["text"])), t) if asst.find_cities(t) else t
        d = {**d, "options": [neutral(g, t) if g else t for t, g in zip(d["options"], list(d["option_groups"]) + [None])]}
    opts = dict(zip(d["options"], list(d["option_groups"]) + [None]))
    return mk(d["message"].split(" 1) ")[0] + "\n\n" + "\n".join(f"- {o}" for o in d["options"]), f"되물음({d['kind']}) {why()}", list(d["options"])), opts
