"""Provider-agnostic LLM + embedding client for OpenAI-compatible servers (default: LM Studio).

- Disk cache keyed by sha256(model, messages/params) -> deterministic reruns cost nothing.
- Usage log (tokens, latency) appended to experiments/logs/llm_usage.jsonl.
- No third-party deps (urllib) for the default OpenAI-compatible provider. Config in configs/models.yaml;
  API key (if any) from env var.
- provider: anthropic (official SDK) or gemini (REST generateContent) for the post-hoc API planners.
  For these the cache key is built from the provider-neutral request (`chat_request`), so a batch job
  (scripts/api_batch.py) can fill the cache and run_generation.py then reads every reply from it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
_THINK = re.compile(r"<think>.*?</think>", re.S)


def load_models_config(path: Path = ROOT / "configs/models.yaml") -> dict:
    return yaml.safe_load(open(path))


class _Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, check_same_thread=False)
        self.lock = threading.Lock()  # chat calls may run in a thread pool (LM Studio parallel slots)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, k: str):
        with self.lock:
            row = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, json.dumps(v)))
            self.db.commit()


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class LLMClient:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or load_models_config()
        self.base = cfg["base_url"].rstrip("/")
        self.chat_model = cfg["chat_model"]
        self.embed_model = cfg["embed_model"]
        self.temperature = cfg.get("temperature", 0.0)
        self.seed = cfg.get("seed", 0)
        self.reasoning_effort = cfg.get("reasoning_effort")  # "none" disables thinking (Qwen3.5 in LM Studio)
        self.timeout = cfg.get("timeout_s", 300)
        self.api_key = os.environ.get(cfg.get("api_key_env", ""), "") if cfg.get("api_key_env") else ""
        self.doc_prefix = cfg.get("embed_doc_prefix", "")
        self.query_prefix = cfg.get("embed_query_prefix", "")
        self.provider = cfg.get("provider", "openai")
        self.thinking = cfg.get("thinking")            # anthropic: "off" | "adaptive"; gemini: thinking level or None
        self.effort = cfg.get("effort")                # anthropic output_config.effort
        self.max_tokens_min = int(cfg.get("max_tokens_min", 0))  # thinking counts toward max_tokens
        self._anthropic = None
        self.cache = _Cache(ROOT / cfg.get("cache_path", "experiments/cache/llm_cache.sqlite"))
        self.log_path = ROOT / "experiments/logs/llm_usage.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ http
    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")

    # ------------------------------------------------------- API providers
    def chat_request(self, system: str, user: str, max_tokens: int = 512) -> tuple[str, dict]:
        """(cache key, native request body) for the anthropic / gemini providers."""
        mt = max(max_tokens, self.max_tokens_min)
        if self.provider == "anthropic":
            body = {"model": self.chat_model, "max_tokens": mt, "system": system,
                    "messages": [{"role": "user", "content": user}]}
            if self.thinking == "off":
                body["thinking"] = {"type": "between_tools"}  # Sonnet 5.5: thinking off (effort <= high)
            elif self.thinking:
                body["thinking"] = {"type": self.thinking}
            if self.effort:
                body["output_config"] = {"effort": self.effort}
        elif self.provider == "gemini":
            gen = {"maxOutputTokens": mt}
            if self.thinking:
                gen["thinkingConfig"] = {"thinkingLevel": self.thinking}
            body = {"system_instruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        else:
            raise ValueError(self.provider)
        return _key("chat", self.provider, self.chat_model, body), body

    def anthropic_client(self):
        if self._anthropic is None:
            import anthropic  # official SDK; reads ANTHROPIC_API_KEY
            self._anthropic = anthropic.Anthropic(max_retries=6)
        return self._anthropic

    @staticmethod
    def anthropic_text(msg) -> tuple[str, dict]:
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        u = msg.usage
        return text, {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
                      "stop_reason": msg.stop_reason}

    @staticmethod
    def gemini_text(resp: dict) -> tuple[str, dict]:
        cand = (resp.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        u = resp.get("usageMetadata", {})
        return text, {"prompt_tokens": u.get("promptTokenCount"), "completion_tokens": u.get("candidatesTokenCount"),
                      "reasoning_tokens": u.get("thoughtsTokenCount"), "stop_reason": cand.get("finishReason")}

    def _api_chat(self, system: str, user: str, max_tokens: int, tag: str) -> str:
        k, body = self.chat_request(system, user, max_tokens)
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        t = time.time()
        if self.provider == "anthropic":
            text, usage = self.anthropic_text(self.anthropic_client().messages.create(**body))
        else:
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/{self.chat_model}:generateContent")
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
                "Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        resp = json.loads(r.read())
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** (attempt + 1))
            text, usage = self.gemini_text(resp)
        if text:
            self.cache.put(k, text)
        with self.cache.lock, open(self.log_path, "a") as f:
            f.write(json.dumps({"tag": tag, "model": self.chat_model, "provider": self.provider, "batch": False,
                                "latency_s": round(time.time() - t, 3), "usage": usage}) + "\n")
        return text

    # ------------------------------------------------------------------ chat
    def chat(self, system: str, user: str, max_tokens: int = 512, tag: str = "") -> str:
        if self.provider != "openai":
            return self._api_chat(system, user, max_tokens, tag)
        payload = {
            "model": self.chat_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        k = _key("chat", payload)
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        t = time.time()
        resp = self._post("/chat/completions", payload)
        text = _THINK.sub("", resp["choices"][0]["message"]["content"]).strip()
        if text:  # never cache an empty reply (e.g. budget spent on reasoning)
            self.cache.put(k, text)
        with self.cache.lock, open(self.log_path, "a") as f:
            f.write(json.dumps({"tag": tag, "model": self.chat_model, "latency_s": round(time.time() - t, 3),
                                "usage": resp.get("usage", {})}) + "\n")
        return text

    # ------------------------------------------------------------- embeddings
    def embed(self, texts: list[str], is_query: bool = False, batch: int = 64) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.doc_prefix
        out: list[list[float] | None] = [None] * len(texts)
        missing = []
        for i, t in enumerate(texts):
            hit = self.cache.get(_key("emb", self.embed_model, prefix + t))
            if hit is None:
                missing.append(i)
            else:
                out[i] = hit
        for s in range(0, len(missing), batch):
            ids = missing[s : s + batch]
            resp = self._post("/embeddings", {"model": self.embed_model, "input": [prefix + texts[i] for i in ids]})
            for i, d in zip(ids, sorted(resp["data"], key=lambda d: d["index"])):
                out[i] = d["embedding"]
                self.cache.put(_key("emb", self.embed_model, prefix + texts[i]), d["embedding"])
        return np.asarray(out, dtype=np.float32)


def parse_json(text: str) -> dict | None:
    """Extract the first JSON object from an LLM reply (tolerates code fences / prose)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        pass
    # Ministral 3 writes JS-style `// ...` comments after values (2026-11-28). Strip them and retry.
    # Fallback only: no reply that parsed before changes, and none of the earlier unparsed replies had `//`.
    try:
        return json.loads(re.sub(r'(?m)(?<=[,\]\}"\d])[ \t]*//[^\n]*$', "", m.group(0)))
    except json.JSONDecodeError:
        return None
