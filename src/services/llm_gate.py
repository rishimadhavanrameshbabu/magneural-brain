import os, yaml, httpx
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger("llm_gate")

_registry: list = []
_active_model: str | None = None
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

def load_registry(path: str = "config/model_registry.yaml") -> None:
    global _registry
    try:
        cfg = yaml.safe_load(Path(path).read_text())
        _registry = sorted(cfg["groq_models"], key=lambda m: m["priority"])
        log.info("Model registry loaded",
                 extra={"extra": {"models": [m["id"] for m in _registry]}})
    except Exception as e:
        log.error(f"Failed to load registry from {path}: {e}")

async def call_llm_with_fallback(text: str) -> str | None:
    global _active_model
    candidates = sorted(_registry, key=lambda m: 0 if m["id"] == _active_model else 1)

    for model in candidates:
        try:
            log.info("LLM call attempt", extra={"extra": {"model": model["id"]}})
            result = await _call_groq(text, model["id"])
            if _active_model != model["id"]:
                log.info("Pinning winning model", extra={"extra": {"model": model["id"]}})
                _active_model = model["id"]
            return result
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (404, 410):
                log.warning("Model deprecated -- falling through registry",
                            extra={"extra": {"model": model["id"], "http_status": e.response.status_code}})
                if _active_model == model["id"]:
                    _active_model = None
                continue
            log.error("Groq API error",
                      exc_info=True,
                      extra={"extra": {"model": model["id"], "http_status": e.response.status_code}})
            raise
        except httpx.TimeoutException:
            log.warning("Groq timeout -- falling through",
                        extra={"extra": {"model": model["id"]}})
            continue

    try:
        cfg = yaml.safe_load(Path("config/model_registry.yaml").read_text())
        if cfg.get("fallback_behavior") == "local_ollama":
            log.warning("All Groq models exhausted -- falling back to local Ollama")
            return await _call_ollama(text, cfg["local_ollama_model"], cfg["local_ollama_endpoint"])
    except Exception:
        pass

    log.error("All LLM models exhausted -- returning None")
    return None


async def _call_groq(text: str, model_id: str) -> str:
    # Use prompt logic similar to old brain_engine.py
    prompt = f"""
You are a cognitive gatekeeper for an AI Brain system. 
Analyze the following telemetry chunk from a developer's workspace.
Classify it as either 'Transient' (routine fixes, typos, basic debugging) or 'Structural' (architecture changes, DB schemas, strategic logic pivots).
Also provide a high-level `semantic_module` name that best categorizes this code. Keep the module name short (1-3 words).
Respond ONLY with a JSON object: {{"classification": "Transient" or "Structural", "semantic_module": "Module Name", "reason": "brief reason"}}

Chunk:
{text}
"""
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={"model": model_id,
                  "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 512},
        )
        resp.raise_for_status()
        reply = resp.json()["choices"][0]["message"]["content"]
        import json
        try:
            parsed = json.loads(reply)
            if "Structural" in parsed.get("classification", ""):
                return text # or whatever structure we return
        except:
            pass
        return None

async def _call_ollama(text: str, model: str, endpoint: str) -> str | None:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{endpoint}/api/generate",
                json={"model": model, "prompt": text, "stream": False},
            )
            resp.raise_for_status()
            return text # Simplification for now
    except Exception:
        log.error("Ollama fallback also failed", exc_info=True)
        return None
