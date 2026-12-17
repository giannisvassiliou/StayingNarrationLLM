"""Claude calls with structured output.

Structured output is obtained by forcing a single tool call: the tool's
input_schema is the output schema, and tool_choice pins the model to it.
"""
from __future__ import annotations

from .config import SETTINGS, api_key


class LLMError(RuntimeError):
    pass


_client = None
_no_temperature: set[str] = set()  # models that rejected the parameter this session
_no_forced_tool: set[str] = set()  # models that reject tool_choice "tool"/"any" (use "auto" + instruction)


def _anthropic():
    global _client
    if _client is None:
        import anthropic

        key = api_key()
        if not key:
            raise LLMError("No API key: set ANTHROPIC_API_KEY or put the key in anthropic_key.txt.")
        _client = anthropic.Anthropic(api_key=key)
    return _client


def call_tool(model: str, system: str, user: str, tool: dict, max_tokens: int = 4096) -> tuple[dict, dict]:
    """Return (tool_input, usage) for a forced call of `tool`.

    For hf:<repo> and openrouter:<model> (non-Claude verifiers) the tool's input schema is sent as a
    JSON specification instead and the JSON reply is parsed, with one repair attempt."""
    if model.startswith(("openrouter:", "hf:")):
        spec = ("Return only a JSON object that matches this JSON schema, with no other text:\n"
                + _json.dumps(tool["input_schema"]))
        return call_json(model, system, user, spec, max_tokens=max_tokens)
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
    )
    if SETTINGS.temperature is not None and model not in _no_temperature:
        kwargs["temperature"] = SETTINGS.temperature
    if model in _no_forced_tool:
        _unforce(kwargs, tool)
    resp = None
    for _ in range(3):  # at most: drop temperature, then drop forced tool choice
        try:
            resp = _anthropic().messages.create(**kwargs)
            break
        except Exception as exc:
            msg = str(exc).lower()
            if "temperature" in kwargs and "temperature" in msg:
                _no_temperature.add(model)
                kwargs.pop("temperature")
            elif "tool_choice" in msg and kwargs["tool_choice"].get("type") != "auto":
                _no_forced_tool.add(model)
                _unforce(kwargs, tool)
            else:
                raise LLMError(f"Claude API call failed: {exc}") from exc
    if resp is None:
        raise LLMError("Claude API call failed after adjusting parameters.")

    if resp.stop_reason == "max_tokens":
        raise LLMError("Claude hit max_tokens before finishing; reduce the budget or sentence count.")
    usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    for block in resp.content:
        if block.type == "tool_use" and block.name == tool["name"]:
            if kwargs["tool_choice"].get("type") == "auto":
                usage["tool_choice"] = "auto"
            return block.input, usage
    # tool_choice "auto": the model may have answered in text; accept a JSON object there
    text = "".join(getattr(b, "text", "") for b in resp.content if b.type == "text")
    if text:
        try:
            return extract_json(text), dict(usage, tool_choice="auto", from_text=True)
        except Exception:
            pass
    raise LLMError("Claude returned no structured output.")


def _unforce(kwargs: dict, tool: dict) -> None:
    """For models that only allow tool_choice auto: keep the tool, instruct the model to call it."""
    kwargs["tool_choice"] = {"type": "auto"}
    note = (f"\n\nRespond only by calling the tool `{tool['name']}` exactly once, "
            "with your complete answer as its input. Do not write any other text.")
    if not kwargs["system"].endswith(note):
        kwargs["system"] = kwargs["system"] + note


# ---------------------------------------------------------------- writers other than Claude
#
# A writer is named by a string:
#   "claude-..."            Claude through the Anthropic API (forced tool call)
#   "hf:<repo>"             a local Hugging Face model, e.g. hf:Qwen/Qwen2.5-7B-Instruct,
#                           loaded in-process with transformers on the GPU(s) in
#                           CUDA_VISIBLE_DEVICES; weights are fetched automatically on first use
#   "openrouter:<model>"    a hosted model through OpenRouter's OpenAI-compatible API, e.g.
#                           openrouter:qwen/qwen-2.5-72b-instruct:free; key in OPENROUTER_API_KEY
#                           (or --openrouter-key-file); KGN_OPENROUTER_PROVIDER pins a provider
# Local models return JSON as plain text; it is parsed, and one repair attempt is made.

import json as _json
import re as _re

_hf_cache: dict = {}


def is_claude(writer: str) -> bool:
    return not writer.startswith(("hf:", "openrouter:"))


def _hf_model(repo: str):
    if repo not in _hf_cache:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMError("Local writers need: pip install torch transformers accelerate") from exc
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto", device_map="auto")
        model.eval()
        _hf_cache[repo] = (tok, model)
    return _hf_cache[repo]


def _hf_chat(repo: str, messages: list[dict], max_new_tokens: int) -> tuple[str, dict]:
    import torch

    tok, model = _hf_model(repo)
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = enc["input_ids"].to(model.device)
    mask = enc.get("attention_mask")
    mask = mask.to(model.device) if mask is not None else torch.ones_like(ids)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    new = out[0, ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True)
    return text, {"input_tokens": int(ids.shape[1]), "output_tokens": int(new.shape[0]),
                  "hit_limit": int(new.shape[0]) >= max_new_tokens}


# Test hook: replace with a function (messages, max_new_tokens) -> (text, usage)
hf_chat_impl = _hf_chat

# ---------------------------------------------------------------- OpenRouter (OpenAI-compatible)

import os as _os
import threading as _threading
import time as _time

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_or_lock = _threading.Lock()
_or_last = [0.0]
_OR_MIN_INTERVAL = float(_os.environ.get("KGN_OPENROUTER_MIN_INTERVAL", "3.2"))  # free tier: 20 req/min


def _or_chat(model: str, messages: list[dict], max_tokens: int) -> tuple[str, dict]:
    import requests

    key = _os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise LLMError("No OpenRouter key: set OPENROUTER_API_KEY or pass --openrouter-key-file.")
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    effort = _os.environ.get("KGN_OPENROUTER_REASONING", "").strip()  # e.g. low; for reasoning models
    if effort:
        body["reasoning"] = {"effort": effort}
    prov = _os.environ.get("KGN_OPENROUTER_PROVIDER", "").strip()
    if prov:
        body["provider"] = {"order": [p.strip() for p in prov.split(",") if p.strip()], "allow_fallbacks": False}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last = None
    for attempt in range(8):
        with _or_lock:  # stay under the per-minute limit
            wait = _OR_MIN_INTERVAL - (_time.time() - _or_last[0])
            if wait > 0:
                _time.sleep(wait)
            _or_last[0] = _time.time()
        try:
            r = requests.post(OPENROUTER_URL, json=body, headers=headers, timeout=180)
        except requests.RequestException as exc:
            last = str(exc)
            _time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 429 and "per-day" in r.text.lower().replace(" ", "-"):
                raise LLMError(f"OpenRouter daily limit reached: {r.text[:300]}")
            try:
                ra = float(r.headers.get("Retry-After", ""))
            except ValueError:
                ra = 0.0
            _time.sleep(min(120, max(ra, 5 * 2 ** attempt)))
            continue
        if r.status_code != 200:
            raise LLMError(f"OpenRouter HTTP {r.status_code}: {r.text[:500]}")
        data = r.json()
        if data.get("error"):
            last = str(data["error"])[:300]
            _time.sleep(min(60, 5 * 2 ** attempt))
            continue
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            last = f"unexpected reply: {str(data)[:300]}"
            _time.sleep(5)
            continue
        u = data.get("usage") or {}
        return text, {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                      "hit_limit": choice.get("finish_reason") == "length",
                      "provider": data.get("provider"), "served_model": data.get("model")}
    raise LLMError(f"OpenRouter call failed after retries: {last}")


or_chat_impl = _or_chat  # test hook


def _chat(writer: str, messages: list[dict], max_tokens: int) -> tuple[str, dict]:
    if writer.startswith("openrouter:"):
        return or_chat_impl(writer[len("openrouter:"):], messages, max_tokens)
    return hf_chat_impl(writer[3:], messages, max_tokens)


def extract_json(text: str):
    """Parse the first JSON object in a model reply (tolerates ``` fences and chatter)."""
    t = _re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=_re.M).strip()
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(t[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return _json.loads(t[start:i + 1])
    raise ValueError("unterminated JSON object")


def call_json(writer: str, system: str, user: str, json_spec: str, max_tokens: int = 2048) -> tuple[dict, dict]:
    """Structured output from a local or OpenRouter model: JSON in the reply, one repair attempt."""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"{user}\n\n{json_spec}"}]
    text, usage = _chat(writer, messages, max_tokens)
    usage = dict(usage, repairs=0, raw_first=text[:4000])
    try:
        return extract_json(text), usage
    except ValueError:
        pass
    messages += [{"role": "assistant", "content": text},
                 {"role": "user", "content": "That was not a valid JSON object. Return only the JSON object, "
                                             "with no other text."}]
    text2, usage2 = _chat(writer, messages, max_tokens)
    usage["repairs"] = 1
    usage["output_tokens"] = usage.get("output_tokens", 0) + usage2.get("output_tokens", 0)
    try:
        return extract_json(text2), usage
    except ValueError as exc:
        raise LLMError(f"{writer} returned no valid JSON after one repair ({exc})") from exc
