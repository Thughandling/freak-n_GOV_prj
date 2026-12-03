"""v4.1 분류·보유 판정 — 근거 이중 확인(이슈 어휘 근거 + 의미 점수 순위), 이슈 → 목표 2단계.

③ 분류
  1) 필드별 의미 점수: 데이터명 0.5 · 서술 문장 0.3 · 측정·식별 항목 0.2 가중 평균(없는 필드는 재배분).
     긴 글은 180자 안쪽 조각으로 나눠 임베딩한 뒤 평균(최댓값 집계는 쓰지 않음).
  2) 이슈 후보는 어휘 근거가 있어야 한다. 근거 세기: 강 = 데이터명 / 중 = 측정·식별·설명 속 항목(서로 다른 낱말 2개 이상) / 약 = 서술 문장·키워드.
     관문(의미 점수 순위): 강 R_STRONG(5) · 중 R_MID(3) · 약 R_WEAK(1) 이내. 근거 없는 연결은 하지 않는다(TAU_HIGH 비활성, v4.1).
     같은 낱말이 여러 이슈를 지지하면 의미 순위가 높은 이슈에만 근거로 남긴다. 업소 인허가 명부는 강 근거 + 의미 1위일 때만.
  3) 목표: 데이터명·항목(2점)·서술 문장(1점)의 목표 단서어 점수 → 칸 질문 의미 점수 순으로 1개.
④ 보유 판정(칸에 분류된 데이터가 1건 이상일 때, 같은 이슈 행에 분류된 데이터 안에서)
     보유: 지표 핵심어가 데이터명·측정/식별 항목에 일치. 예외: 데이터명이 KSA 지표를 직접 가리키면 시 전체 목록에서 찾음(그 데이터는 ③에 「KSA 지표 근거」로 표시).
     보유 추정: 핵심어가 서술 문장에만 있음 / 참고 후보: 의미 유사도만 0.60 이상. 둘 다 진단 상태 계산에서 제외. 필요 데이터는 칸별 KSA 지표 앞 5개.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

W = {"name": 0.5, "desc": 0.3, "item": 0.2}
GOAL_CUES: dict[str, list[str]] = {}


def load_goal_cues(path: Path) -> None:
    GOAL_CUES.clear()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                g, cues = line.split("\t")[:2]
                GOAL_CUES[g] = [c for c in cues.split("|") if c]
TAU_STRONG, TAU_WEAK, TAU_HIGH, DELTA, MAX_ISSUES = 0.0, 0.0, 9.0, 0.0, 3   # v4.1 확정값(TAU_HIGH 9 = 근거 없는 연결 안 함)
NEED_TAU = 0.60
TOKEN_SPLIT = re.compile(r"[\s,·/|()\[\]<>:;‖_\-~]+")


def sq(s: str) -> str:
    return re.sub(r"\s+", "", str(s))


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN_SPLIT.split(text or "") if t]


def term_hit(term: str, toks: list[str], excl: list[str]) -> str:
    """낱말(어절) 앞 또는 끝 일치. 제외 문맥이 들어간 낱말은 건너뛴다. 일치한 낱말을 돌려준다."""
    k = sq(term)
    if not k:
        return ""
    for n, t in enumerate(toks):
        span = t + (toks[n + 1] if n + 1 < len(toks) else "")   # 띄어 쓴 「건강 가정」도 제외 문맥 「건강가정」으로 거른다
        if any(x and (x in t or x in span) for x in excl):
            continue
        if t == k or t.startswith(k) or (t.endswith(k) and len(t) > len(k)):
            return t
    return ""


def chunk(prefix: str, parts: list[str], lim: int = 180) -> list[str]:
    segs, cur = [], prefix
    for p in parts:
        if not p:
            continue
        if len(cur) + 1 + len(p) > lim and cur != prefix:
            segs.append(cur); cur = prefix
        cur = f"{cur} {p}".strip()
    if cur and cur != prefix:
        segs.append(cur)
    return segs


def load_lexicon(design: Path, ref: dict, kwtab: dict, use_dict: bool = True, ver: str = "v0.2") -> dict[str, list[dict]]:
    """이슈별 어휘: 이슈 어휘집 + 용어 사전 v0.2(칸 → 이슈) + 지표 핵심어(칸 → 이슈). 출처를 남긴다."""
    lex: dict[str, list[dict]] = {}
    code2cell = {c["code"]: c for c in ref["cells"]}
    p = design / f"이슈어휘집_{ver}.tsv"
    if p.exists():
        t = pd.read_csv(p, sep="\t", dtype=str).fillna("")
        for _, r in t.iterrows():
            lex.setdefault(r["이슈"], []).append({"term": r["어휘"], "excl": [sq(x) for x in r["제외문맥"].split(",") if x.strip()], "src": "이슈 어휘집"})
    for d in (ref["dict"] if use_dict else []):
        for code in d["cells"]:
            c = code2cell.get(code)
            if c:
                lex.setdefault(c["issue"], []).append({"term": d["term"], "excl": d.get("excl", []), "src": "용어 사전", "goal": c["goal"]})
    # KSA 지표 핵심어는 주제 어휘로 쓰지 않는다(KSA가 지표를 주제와 다른 칸에도 배치하므로 오탐의 주원인, 12-01 평가).
    # 지표 핵심어는 ① 데이터명이 지표를 가리킬 때의 「지표 연결」 ② ④ 보유 판정에만 쓴다.
    for k in lex:  # 같은 어휘 중복 제거(첫 출처 유지)
        seen, uniq = set(), []
        for e in lex[k]:
            key = (sq(e["term"]), e.get("goal", ""))
            if key not in seen:
                seen.add(key); uniq.append(e)
        lex[k] = uniq
    return lex


def load_kwtab(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        nm, kw = cols[0], cols[1]
        excl = [sq(x) for x in (cols[2] if len(cols) > 2 else "").split(",") if x.strip()]
        out[nm] = {"groups": [[a for a in g.split("|") if a] for g in kw.split(";")], "excl": excl}
    return out


def need_hit(spec: dict, toks: list[str]) -> str:
    found = []
    for g in spec["groups"]:
        h = next((term_hit(a, toks, spec["excl"]) for a in g if term_hit(a, toks, spec["excl"])), "")
        if not h:
            return ""
        found.append(h)
    return " + ".join(dict.fromkeys(found))


def classify_city(P: pd.DataFrame, ref: dict, lex: dict, kwtab: dict, emb, params: dict | None = None) -> dict:
    prm = {"TAU_STRONG": TAU_STRONG, "TAU_WEAK": TAU_WEAK, "TAU_HIGH": TAU_HIGH, "DELTA": DELTA, "MAX_ISSUES": MAX_ISSUES, "GOAL_MODE": "question",
           "R_STRONG": 5, "R_MID": 3, "R_WEAK": 1, "MID_MIN_TERMS": 2, "REGISTRY": True, "GOAL_CUE": True, "CUE_DESC": True, "INDICATOR_LINK": False, **(params or {})}
    cells = ref["cells"]
    issues = list(dict.fromkeys(c["issue"] for c in cells))
    goals = list(dict.fromkeys(c["goal"] for c in cells))
    idx = {(c["issue"], c["goal"]): j for j, c in enumerate(cells)}
    dv = emb.embed([c["statement"] for c in cells])
    dq = emb.embed([c["question_ko"] for c in cells])   # 목표 선택용: 칸 질문만(긴 판정문은 이슈 설명이 점수를 지배)
    sp = lambda s: [x for x in (s or "").split(" | ") if x]
    texts = []
    for _, r in P.iterrows():
        name = r["데이터명_정리"]
        desc = chunk("", [x for x in (r["서술문장"] or "").split(" ‖ ") if x])
        items = sp(r["측정항목"]) + sp(r["식별항목"]) + sp(r["설명속항목"])
        itc = chunk(f"{name} 항목:", items)
        texts.append((name, desc, itc))
    allt = list(dict.fromkeys([t for n, d, i in texts for t in [n] + d + i]))
    V = dict(zip(allt, emb.embed(allt)))
    vec = lambda arr: (lambda m: m / (np.linalg.norm(m) or 1.0))(np.mean([V[t] for t in arr], axis=0)) if arr else None

    pairs, links, evid, dbg, reasons = [], [], [], [], []
    for k, (_, r) in enumerate(P.iterrows()):
        name, desc, itc = texts[k]
        fv = {"name": V[name], "desc": vec(desc), "item": vec(itc)}
        wsum = sum(W[f] for f in fv if fv[f] is not None)
        s = sum(W[f] * (dv @ fv[f]) for f in fv if fv[f] is not None) / wsum
        sg = sum(W[f] * (dq @ fv[f]) for f in fv if fv[f] is not None) / wsum if prm.get("GOAL_MODE", "statement") == "question" else s
        # 근거 세기: 강 = 데이터명 / 중 = 측정·식별·설명 속 항목(통계표는 항목 열에 분류 체계가 들어 있어 데이터명보다 약함) / 약 = 서술 문장·키워드
        lv_toks = [("강", tokens(name)),
                   ("중", [t for it in sp(r["측정항목"]) + sp(r["식별항목"]) + sp(r["설명속항목"]) for t in tokens(it)]),
                   ("약", tokens(r["서술문장"].replace("‖", " ")) + [t for kw in sp(r["키워드_정리"]) for t in tokens(kw)])]
        issue_s = {i: max(s[idx[(i, g)]] for g in goals) for i in issues}
        irank = {i: n + 1 for n, i in enumerate(sorted(issues, key=lambda i: -issue_s[i]))}
        cand = []
        # 업소 인허가 명부(인허가일자·영업상태 등 항목)는 주제 근거가 약하다 → 데이터명 근거(강)가 있고 의미 1위일 때만
        registry = bool(re.search(r"인허가일자|영업상태|업태구분|폐업일자|허가일자", (r["측정항목"] + r["식별항목"] + r["제외항목"] + r["서술문장"]))) and bool(re.search(r"(업|업소|판매업|영업)$|업\(|업소|판매업", name))
        registry = registry and prm.get("REGISTRY", True)
        found = {}
        for i in issues:
            for lvl, toks in lv_toks:
                ev = [(e, h) for e, h in ((e, term_hit(e["term"], toks, e["excl"])) for e in lex.get(i, [])) if h]
                if lvl == "중" and len({h for _, h in ev}) < prm.get("MID_MIN_TERMS", 2):
                    ev = []   # 항목 근거는 서로 다른 일치 낱말 2개 이상일 때만(통계표 분류 체계 한 칸에 걸리는 오탐 방지)
                if ev:
                    found[i] = (lvl, ev)
                    break
        # 같은 낱말이 여러 이슈를 지지하면 의미 순위가 가장 높은 이슈 하나에만 근거로 남긴다
        owner = {}
        for i, (lvl, ev) in found.items():
            for _, h in ev:
                if h not in owner or irank[i] < irank[owner[h]]:
                    owner[h] = i
        lexlv = {}
        for i in issues:
            lvl, ev = found.get(i, ("", []))
            ev = [(e, h) for e, h in ev if owner.get(h) == i]
            if registry and not (lvl == "강" and irank[i] == 1):
                ev = []
            if ev:
                lexlv[i] = lvl
            # 어휘 근거가 있으면 절대 점수 대신 「의미 점수 순위」로 확인한다(짧은 데이터명은 코사인 값 자체가 낮아 절대 기준이 불안정, 12-01 조정용 진단)
            if ev and lvl == "강" and irank[i] <= prm.get("R_STRONG", 4):
                cand.append((i, "강", ev, 0.0))
            elif ev and lvl == "중" and irank[i] <= prm.get("R_MID", 3):
                cand.append((i, "중", ev, 0.0))
            elif ev and lvl == "약" and irank[i] <= prm.get("R_WEAK", 2):
                cand.append((i, "약", ev, 0.0))
            elif irank[i] == 1 and issue_s[i] >= prm["TAU_HIGH"] and not registry:
                cand.append((i, "없음", [], prm["TAU_HIGH"]))
        cand.sort(key=lambda x: ({"강": 0, "중": 1, "약": 2, "없음": 3}[x[1]], -issue_s[x[0]]))
        dbg.append({"data_id": r["관리번호"], "lex": {i: lvl2 for i, lvl2 in lexlv.items()}, "rank": irank, "score": {i: round(float(issue_s[i]), 3) for i in issues}})
        lc = []
        # 목표 단서어: 데이터명·항목(2점)·서술 문장(1점)에서 맞은 수. 있으면 단서 점수 → 질문 의미 점수 순, 없으면 질문 의미 점수 순
        cue = {g: 0 for g in goals}; cue_words = {g: [] for g in goals}
        if GOAL_CUES and prm.get("GOAL_CUE", True):
            for g in goals:
                for lvl2, toks in lv_toks:
                    w = 2 if lvl2 in ("강", "중") else (1 if prm.get("CUE_DESC", True) else 0)
                    hits = [a for a in GOAL_CUES.get(g, []) if term_hit(a, toks, [])]
                    cue[g] += w * len(hits); cue_words[g] += [a for a in hits if a not in cue_words[g]]
        goal_basis = {}
        for i, lvl, ev, tau in cand[: prm["MAX_ISSUES"]]:
            gs = sorted(goals, key=lambda g: (-cue[g], -sg[idx[(i, g)]]))
            top = sg[idx[(i, gs[0])]]
            goal_basis[i] = (f"목표 단서어 「{', '.join(cue_words[gs[0]][:2])}」") if cue[gs[0]] > 0 else "ISO 질문과 가장 가까움"
            dict_goals = {e.get("goal") for e, _ in ev if e.get("goal")}
            for g in gs:
                v = s[idx[(i, g)]]
                vg = sg[idx[(i, g)]]
                if prm.get("GOAL2", "delta") == "cue_any":   # 단서어가 맞은 목표는 최대 2개까지
                    ok = g == gs[0] or (cue[g] > 0 and gs.index(g) < 2)
                else:
                    ok = (g == gs[0] and max(s[idx[(i, x)]] for x in goals) >= tau) or (v >= tau and cue[g] == cue[gs[0]] and (vg >= top - prm["DELTA"] or (prm.get("DICT_GOAL", True) and g in dict_goals)))
                if not ok:
                    continue
                code = cells[idx[(i, g)]]["code"]
                lc.append(code)
                pairs.append({"data_id": r["관리번호"], "goal": g, "issue": i, "category": f"{g} × {i}", "similarity": round(float(v), 4), "linked": 1, "result": "연결",
                              "evidence_level": lvl, "evidence": ", ".join(dict.fromkeys(e["term"] for e, _ in ev[:4])) or "일치한 말 없음(의미 점수만) · 검수 우선",
                              "evidence_raw": ", ".join(dict.fromkeys(h for _, h in ev[:4])),
                              "dict_match": (ev[0][1] + " 일치") if ev else "일치 없음", "goal_basis": goal_basis[i]})
        # 지표 연결: 데이터명이 KSA 지표 핵심어를 모두 담으면 KSA가 그 지표를 둔 칸에 연결(주제 연결과 구분해 표시)
        if prm.get("INDICATOR_LINK", True):
            ntoks = tokens(name)
            for code, arr in ref["ind"].items():
                if code in lc:
                    continue
                hit = next(((n["nm"], need_hit(kwtab[n["nm"]], ntoks)) for n in arr if n["nm"] in kwtab and need_hit(kwtab[n["nm"]], ntoks)), None)
                if hit:
                    c = next(x for x in cells if x["code"] == code)
                    lc.append(code)
                    pairs.append({"data_id": r["관리번호"], "goal": c["goal"], "issue": c["issue"], "category": f"{c['goal']} × {c['issue']}", "similarity": round(float(s[idx[(c['issue'], c['goal'])]]), 4),
                                  "linked": 1, "result": "연결", "evidence_level": "지표", "evidence": f"KSA 지표 「{hit[0]}」 ← 데이터명 「{hit[1]}」", "dict_match": f"{hit[1]} 일치"})
        links.append(lc)
        if not lc:
            fiscal = bool(re.search(r"세출|세입|결산|예산|재정|지방세|국세|부채|채무|기금|회계|교부세|세외수입|공유재산", name))
            if registry:
                why = "업소 인허가 목록"
            elif fiscal:
                why = "예산·재정 자료"
            elif found:
                why = "주제가 분명하지 않음"
            else:
                why = "주제를 알 수 있는 말이 없음"
            reasons.append((r["관리번호"], why))
    return {"pairs": pd.DataFrame(pairs), "links": links, "texts": texts, "V": V, "debug": dbg, "unclassified": reasons}


CONFIRM: dict = {}
POOL_MODE: list = ["row"]
PRODUCER: list = []


def load_confirm(path: Path) -> None:
    """담당자 「보유 확인」 입력(city, category, need_name, 확인결과=보유 확인/해당 없음)."""
    CONFIRM.clear()
    if path.exists():
        t = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        for r in t.itertuples():
            if r.확인결과 in ("보유 확인", "해당 없음"):
                CONFIRM[(r.city, r.category, r.need_name)] = (r.확인결과, getattr(r, "데이터", ""))


def load_producer(path: Path) -> None:
    PRODUCER.clear()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                pat, who, route = (line.split("\t") + ["", ""])[:3]
                PRODUCER.append((re.compile(pat), who, route))


def producer_of(nm: str) -> tuple[str, str]:
    for pat, who, route in PRODUCER:
        if pat.search(nm):
            return who, route
    return "시(기관 자체)", "기관 데이터목록"


def judge_needs(city: str, P: pd.DataFrame, res: dict, ref: dict, kwtab: dict, emb) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = ref["cells"]
    sp = lambda s: [x for x in (s or "").split(" | ") if x]
    by_cell, by_issue = {}, {}
    code_issue = {c["code"]: c["issue"] for c in cells}
    for k, codes in enumerate(res["links"]):
        for c in codes:
            by_cell.setdefault(c, []).append(k)
            by_issue.setdefault(code_issue[c], set()).add(k)
    names = sorted({n["nm"] for a in ref["ind"].values() for n in a})
    NV = dict(zip(names, emb.embed(names)))
    V, texts = res["V"], res["texts"]
    strong = [tokens(r["데이터명_정리"]) + [t for it in sp(r["측정항목"]) + sp(r["식별항목"]) + sp(r["설명속항목"]) for t in tokens(it)] for _, r in P.iterrows()]
    weak = [tokens(r["서술문장"].replace("‖", " ")) for _, r in P.iterrows()]
    names_tok = [tokens(r["데이터명_정리"]) for _, r in P.iterrows()]
    rows, diag = [], []
    for c in cells:
        arr = ref["ind"].get(c["code"], [])
        lk = by_cell.get(c["code"], [])
        pool = sorted(by_issue.get(c["issue"], set())) if lk else []
        needs = arr[:5] if arr else [{"nm": f"{c['goal']} × {c['issue']} 연결 데이터", "core": True, "generic": True}]
        held = est = 0; miss = []
        for n in needs:
            level, best, basis, simv = "미보유", "", "", 0.0
            if n.get("generic"):
                if lk:
                    level, best, basis, simv = "보유", P.iloc[lk[0]]["데이터명"], "칸에 분류된 데이터 있음", 1.0
            else:
                spec = kwtab.get(n["nm"], {"groups": [], "excl": []})
                for i in pool:
                    h = need_hit(spec, strong[i]) if spec["groups"] else ""
                    if h:
                        level, best, basis, simv = "보유", P.iloc[i]["데이터명"], f"항목 일치: {h}", 1.0
                        break
                if level != "보유" and spec["groups"] and POOL_MODE[0] != "row" and lk:
                    # 핵심어가 데이터명·항목에 모두 맞으면 다른 이슈로 분류된 데이터도 근거로 인정(③에 KSA 지표 근거로 표시)
                    wide = sorted(set().union(*by_issue.values())) if POOL_MODE[0] == "classified" else range(len(P))
                    for i in wide:
                        if i in pool:
                            continue
                        h = need_hit(spec, strong[i])
                        if h:
                            level, best, basis, simv = "보유", P.iloc[i]["데이터명"], f"KSA 지표 항목 일치: {h}", 1.0
                            break
                if level != "보유" and spec["groups"]:
                    # 데이터명이 KSA 지표를 직접 가리키는 데이터는 주제 분류와 관계없이 보유 근거로 인정(근거를 그대로 표시)
                    for i in range(len(P)):
                        h = need_hit(spec, names_tok[i])
                        if h:
                            level, best, basis, simv = "보유", P.iloc[i]["데이터명"], f"KSA 지표명 일치: {h}", 1.0
                            break
                if level != "보유":
                    for i in pool:
                        h = need_hit(spec, weak[i]) if spec["groups"] else ""
                        name, _, itc = texts[i]
                        sv = max([float(V[t] @ NV[n["nm"]]) for t in [name] + itc] or [0.0])
                        if h and level != "보유 추정":
                            level, best, simv, basis = "보유 추정", P.iloc[i]["데이터명"], sv, f"설명 일치: {h}"
                        elif sv >= NEED_TAU and level not in ("보유 추정",) and sv > simv:
                            level, best, simv, basis = "참고 후보", P.iloc[i]["데이터명"], sv, f"의미 유사 {sv:.2f}(낱말 근거 없음)"
            ck = CONFIRM.get((city, f"{c['goal']} × {c['issue']}", n["nm"]))
            if ck and not n.get("generic"):
                if ck[0] == "보유 확인":
                    level, basis, best = "보유", "담당자 확인", ck[1] or best
                else:
                    level, basis, best = "미보유", "담당자 확인: 해당 없음", ""
            h1 = level == "보유"; held += h1; est += level == "보유 추정"
            who, route = producer_of(n["nm"]) if not n.get("generic") else ("—", "")
            spec2 = kwtab.get(n["nm"], {"groups": []})
            how = ""
            if level in ("보유 추정", "참고 후보") and best:
                how = f"「{best}」의 항목(컬럼)에 「{'·'.join(g[0] for g in spec2['groups'])}」 값이 있으면 보유 확인"
            if not h1:
                miss.append(n)
            rows.append({"city": city, "goal": c["goal"], "issue": c["issue"], "category": f"{c['goal']} × {c['issue']}", "need_name": n["nm"], "core": int(n["core"]),
                         "best_match": best, "match_similarity": round(simv, 4), "held": int(h1), "held_level": level, "held_basis": basis,
                         "producer": who, "route": route, "how_to_confirm": how})
        nc = len(needs); ratio = held / nc; gap = 1 - ratio
        status = "확보 검토" if held == 0 else ("충족" if ratio + 1e-9 >= 0.665 else "보강 필요")
        imp = "상" if any(x["core"] for x in arr) else ("중" if arr else "하")
        imp_s = {"상": 3, "중": 2, "하": 1}[imp]; feas = "높음" if ref["peer"].get(c["code"], 0) >= 0.5 else "낮음"
        group = "현행 유지" if gap == 0 else (("즉시 확보" if feas == "높음" else "협의 후 확보") if imp == "상" else ("연계 검토" if feas == "높음" else "중장기 검토"))
        act = "현행 유지, 해마다 재판정" if gap == 0 else f"{miss[0]['nm']} " + {"즉시 확보": "즉시 확보", "협의 후 확보": "관계 부서 협의 후 확보", "연계 검토": "공공데이터 연계 검토", "중장기 검토": "중장기 검토"}[group]
        diag.append({"city": city, "goal": c["goal"], "issue": c["issue"], "category": f"{c['goal']} × {c['issue']}", "need_count": nc, "held_count": held, "held_est_count": est,
                     "held_ratio": round(ratio, 4), "gap_index": round(gap, 4), "status": status, "importance": imp, "importance_score": imp_s, "feasibility": feas,
                     "priority_score": round(gap * imp_s, 4), "priority_group": group, "missing_core": " | ".join(m["nm"] for m in miss if m["core"]),
                     "missing_count": len(miss), "action": act, "linked_count": len(lk), "priority_rank": 0})
    gaps = sorted([d for d in diag if d["gap_index"] > 0], key=lambda d: (-d["priority_score"], -d["importance_score"], -d["gap_index"], -d["missing_count"]))
    for i, d in enumerate(gaps, start=1):
        d["priority_rank"] = i
    return pd.DataFrame(rows), pd.DataFrame(diag)
