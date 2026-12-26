#!/usr/bin/env python3
"""``relexp run`` with the server made to enforce the schema of whole-document requests.

vLLM's gemma4 tool parser skips that for forced tool calls, so MedGemma could answer with
ids outside a mention's list, or leave a mention out. Only decoding changes: the same request
is sent with ``structured_outputs`` added, and the reply may then arrive as plain JSON text.
Other requests are sent as before. No file of the experiment is changed.

  docjson.py probe --model M --base-url U --api-key-file F   exit 0 if the server obeys
  docjson.py run ...            same arguments as ``python -m eval.debate.relexp run``

Run from the code folder.
"""
import argparse
import functools
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.getcwd())
from eval.debate import llm, relexp  # noqa: E402
from eval.debate.__main__ import _key  # noqa: E402


def constrained(endpoint, request, timeout):
    if request.meta.get("stage") != "document":
        return llm.openai_transport(endpoint, request, timeout)
    body = {
        "model": request.model, "max_tokens": request.max_tokens or llm.MAX_TOKENS,
        "temperature": request.temperature,
        "messages": [{"role": "system", "content": request.system},
                     {"role": "user", "content": request.user}],
        "tools": [{"type": "function", "function": {
            "name": llm.TOOL, "description": llm.TOOL_DESCRIPTION,
            "parameters": request.parameters}}],
        "tool_choice": {"type": "function", "function": {"name": llm.TOOL}},
        "structured_outputs": {"json": request.parameters},
        **llm.EXTRA_BODY,
    }
    if request.seed is not None:
        body["seed"] = request.seed
    headers = {"Content-Type": "application/json"}
    if endpoint.get("api_key"):
        headers["Authorization"] = "Bearer " + endpoint["api_key"]
    url = endpoint["base_url"].rstrip("/") + "/chat/completions"
    http = urllib.request.Request(url, json.dumps(body).encode("utf-8"), headers)
    try:
        with urllib.request.build_opener(llm._NoRedirect).open(http, timeout=timeout) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read()[:300]!r}") from error
    choice = reply["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    if calls:
        text = calls[0]["function"]["arguments"]
    else:
        text = choice["message"].get("content") or ""
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise RuntimeError(f"no JSON in the reply (finish_reason {choice.get('finish_reason')})")
        text = text[start:end + 1]
    return json.loads(text), reply.get("usage") or {}


def probe(argv) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-file")
    args = parser.parse_args(argv)
    only = "QX-ONLY-7731"      # a value the model would not write unless it had to
    request = llm.Request(
        args.model, "Record your answer.", "Say hello.", [], meta={"stage": "document"},
        tool_schema={"type": "object", "properties": {"m1": {"type": "string", "enum": [only]}},
                     "required": ["m1"], "additionalProperties": False},
        max_tokens=100)
    endpoint = {"base_url": args.base_url, "api_key": _key(args.api_key_file)}
    try:
        got, _ = constrained(endpoint, request, 300.0)
    except Exception as error:
        print(f"probe failed: {type(error).__name__}: {error}")
        return 1
    print("probe reply:", got)
    return 0 if got == {"m1": only} else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        sys.exit(probe(sys.argv[2:]))
    relexp.Caller = functools.partial(llm.Caller, transport=constrained)
    sys.exit(relexp.main(sys.argv[1:]))
