"""RAG 시험판(12-04): 문서 조각 검색(bge-m3) → 재순위(bge-reranker-v2-m3, ONNX) → 로컬 sLLM(Kanana) 생성 → 근거 대조.

쌍 검색(pair_search)이 답하지 못한 질문에만 쓴다. 저장소는 로컬 파일(work/도우미_RAG/chunks.json · vec.npy · reranker/).
시험 화면에서만 켠다(KLID_RAG=1). 재순위 모델이나 sLLM을 못 쓰면 None을 돌려주어 기존 흐름으로 넘긴다.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from pair_search import OLLAMA, ollama_embed

GEN_MODEL = os.environ.get("KLID_RAG_MODEL") or "kanana1.5-8b-local:latest"
NOT_FOUND = "자료에서 답을 찾지 못했습니다."
SYSTEM = ("당신은 지방정부 담당자가 쓰는 「지속가능발전 데이터 분류·진단」 대시보드의 도우미입니다. "
          "아래 [자료]에 적힌 내용만으로 질문에 답합니다. 자료에 없는 내용, 숫자, 절차는 쓰지 않습니다. "
          f"자료로 답할 수 없으면 다른 말 없이 「{NOT_FOUND}」라고만 답합니다. "
          "답은 공손한 문장 2~4개로 쓰고, 질문에 대한 답부터 말합니다. 자료 번호나 파일 이름, 내부 작업 표시([근거·자사] 등)는 쓰지 않습니다.")


class Reranker:
    """질문과 글을 함께 읽고 맞는 정도(0~1)를 내는 재순위 모델."""

    def __init__(self, folder: Path, threads: int = 6):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.tok.enable_truncation(512); self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(Path(folder) / "model_quant.onnx"), so, providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.sess.get_inputs()}

    def logits(self, q: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0, dtype=np.float32)
        out = []
        for k in range(0, len(docs), 8):
            enc = self.tok.encode_batch([(q, d) for d in docs[k:k + 8]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64), "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            out.append(self.sess.run(None, {n: v for n, v in feed.items() if n in self.names})[0].reshape(-1))
        return np.concatenate(out)

    def probs(self, q: str, docs: list[str]) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(q, docs)))


class RagStore:
    def __init__(self, folder: Path, reranker: Reranker | None = None, embed_model: str = "bge-m3:latest", sources: tuple[str, ...] | None = None):
        """sources를 주면 그 출처의 조각만 쓴다(예: ("질문·답변 쌍",))."""
        folder = Path(folder)
        self.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        self.vec = np.load(folder / "vec.npy")
        if sources:
            keep = [i for i, c in enumerate(self.chunks) if c["source"] in sources]
            self.chunks, self.vec = [self.chunks[i] for i in keep], self.vec[keep]
        self.rr = reranker or Reranker(folder / "reranker")
        self.embed_model = embed_model

    def retrieve(self, q: str, qvec: np.ndarray | None = None, k_embed: int = 12, k_final: int = 3) -> list[dict]:
        """임베딩으로 k_embed개를 뽑고 재순위 모델로 다시 순위를 매겨 k_final개."""
        if qvec is None:
            qvec = ollama_embed([q], self.embed_model)[0]
        s = self.vec @ qvec
        idx = np.argsort(-s)[:k_embed]
        p = self.rr.probs(q, [f"{self.chunks[i]['title']}\n{self.chunks[i]['text']}" for i in idx])
        order = np.argsort(-p)[:k_final]
        return [{**self.chunks[idx[j]], "emb": float(s[idx[j]]), "p": float(p[j]), "emb_rank": int(j) + 1} for j in order]


def _chat(messages: list[dict], model: str, num_predict: int = 280, timeout: int = 240) -> str:
    body = {"model": model, "messages": messages, "stream": False, "options": {"temperature": 0, "num_predict": num_predict, "num_ctx": 4096}}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()


_NUM = re.compile(r"\d+(?:[.,/]\d+)*")


def ungrounded_numbers(answer: str, context: str) -> list[str]:
    """답에 나온 숫자 가운데 자료·질문에 없는 것(①②③ 같은 번호 매김과 한 자리 순번은 뺌)."""
    have = set(_NUM.findall(context.replace(",", "")))
    return [n for n in _NUM.findall(answer.replace(",", "")) if n not in have and not (len(n) == 1 and n in "123456789")]


def answer(store: RagStore, q: str, qvec: np.ndarray | None = None, p_min: float = 0.30, model: str | None = None) -> dict:
    """action = rag(생성한 답) · abstain(자료에 근거가 약하거나 모델이 못 찾음 · 근거 대조 탈락)."""
    t0 = time.time()
    hits = store.retrieve(q, qvec)
    out = {"hits": hits, "p": hits[0]["p"] if hits else 0.0, "sec_retrieve": round(time.time() - t0, 2)}
    if not hits or hits[0]["p"] < p_min:
        return {**out, "action": "abstain", "why": "가까운 자료 없음", "text": "", "sec": round(time.time() - t0, 1)}
    use = [h for h in hits if h["p"] >= min(p_min, hits[0]["p"]) * 0.5][:3]
    ctx = "\n\n".join(f"[자료 {k}] {h['title']}\n{h['text']}" for k, h in enumerate(use, 1))
    raw = _chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"[자료]\n{ctx}\n\n[질문]\n{q}"}], model or GEN_MODEL)
    text = re.sub(r"\[자료\s*\d+\]|\[근거[^\]]*\]|\[판단\]", "", raw).strip()
    out = {**out, "used": [h["id"] for h in use], "raw": raw, "sec": round(time.time() - t0, 1)}
    if NOT_FOUND[:12] in text or not text:
        return {**out, "action": "abstain", "why": "모델이 자료에서 못 찾음", "text": ""}
    bad = ungrounded_numbers(text, ctx + " " + q)
    if bad:
        return {**out, "action": "abstain", "why": "자료에 없는 숫자: " + ", ".join(bad[:5]), "text": ""}
    return {**out, "action": "rag", "text": text}


def verify_pair(rr: Reranker, d: dict, q: str, p_ok: float = 0.5, guide_check: bool = True) -> dict:
    """쌍 검색 결과(decide2)를 재순위 모델로 확인한다. 요소·화면으로 좁힌 답(via 있음)과 안내·되묻기(화면·영역)는 그대로 둔다.
    · 바로 답하려던 쌍이 재순위 1순위와 다르면 둘을 보기로 되묻는다.
    · 후보를 되물으려던 경우, 재순위 1순위가 질문 표현과 맞는 정도 p_ok 이상이면 그 쌍으로 바로 답한다."""
    if guide_check and d["action"] in ("answer", "clarify"):  # 답하려던 쌍 가까이에 범위 밖 안내 쌍이 있으면 어느 쪽 질문인지 재순위로 가린다(12-05)
        me = next((c for c in d["candidates"] if c["group"] == d["group"]), None)
        gd = next((c for c in d["candidates"] if c.get("kind") == "guide" and c.get("answer") and me and me["score"] - c["score"] <= 0.05), None)
        if gd:
            pm, pg = (float(1 / (1 + np.exp(-x))) for x in rr.logits(q, [me["text"], gd["text"]]))
            if pg >= 0.9 and pm < 0.5:
                return {**d, "action": "guide", "group": gd["group"], "score": gd["score"], "message": gd["answer"], "via": "재순위 안내", "rr_group": gd["group"], "rr_p": round(pg, 3)}
    if d["action"] not in ("answer", "clarify") or d.get("via") or (d["action"] == "clarify" and d.get("kind") != "후보"):
        return d
    fx = [c for c in d["candidates"] if c["fixed"] and c.get("answer")]
    if len(fx) < 2:
        return d
    lq, la = rr.logits(q, [c["text"] for c in fx]), rr.logits(q, [c["answer"] for c in fx])
    k = int(np.argmax(lq + la)); top = fx[k]; pq = float(1 / (1 + np.exp(-lq[k])))
    d = {**d, "rr_group": top["group"], "rr_p": round(pq, 3)}
    if d["action"] == "answer":
        if top["group"] == d["group"]:
            return d
        me = next((c for c in fx if c["group"] == d["group"]), None)
        ops = [c for c in (me, top) if c]
        texts = [c["text"] for c in ops] + ["해당 없음"]
        return {**d, "action": "clarify", "kind": "후보", "option_groups": [c["group"] for c in ops], "options": texts, "via": "재순위 불일치",
                "message": "질문을 아래 가운데 어느 것으로 이해하면 될지 골라 주세요. " + " / ".join(f"{n}) {t}" for n, t in enumerate(texts, 1))}
    if pq >= p_ok:
        return {**d, "action": "answer", "group": top["group"], "score": top["score"], "via": "재순위", "note": "", "answer_text": top["answer"]}
    return d


def rescue_pair(rr: Reranker, d: dict, q: str, t_fixed: float = 0.65, t_guide: float = 0.60, p_ok: float = 0.5) -> dict | None:
    """쌍 검색이 「쌍 없음」으로 끝났고 규칙도 기능을 고르지 못한 질문을 한 번 더 살핀다(12-07).
    · 1순위가 기능 요청 쌍·안내 쌍이어도, 점수 t_fixed 이상인 고정 답 후보가 재순위에서 1순위보다 질문에 더 맞고 p_ok 이상이면 그 답으로 답한다.
    · 그렇지 않고 안내 쌍이 1순위이거나 1순위와 0.03 안에 있으면(점수 t_guide 이상) 범위 밖 안내를 한다."""
    cs = d["candidates"]; top = cs[0]
    fx = [c for c in cs if c["fixed"] and c.get("answer") and c["score"] >= t_fixed]
    if fx:
        lq = np.asarray(rr.logits(q, [top["text"]] + [c["text"] for c in fx]), dtype=float); la = np.asarray(rr.logits(q, [c["answer"] for c in fx]), dtype=float)
        k = int(np.argmax(lq[1:] + la)); pq = float(1 / (1 + np.exp(-lq[1 + k])))
        if pq >= p_ok and (top["fixed"] or lq[1 + k] > lq[0]):
            return {"action": "answer", "group": fx[k]["group"], "score": fx[k]["score"], "rr_p": round(pq, 3)}
    gd = next((c for c in cs if c.get("kind") == "guide" and c.get("answer") and c["score"] >= t_guide and top["score"] - c["score"] <= 0.03), None)
    if gd:
        return {"action": "guide", "group": gd["group"], "score": gd["score"], "message": gd["answer"]}
    return None
