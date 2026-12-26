#!/usr/bin/env python3
"""``python -m eval.debate run`` with the server made to enforce every request's schema.

For MedGemma: vLLM's gemma4 tool parser skips that for forced tool calls, and one answer
outside the candidates leaves a whole document without graph-step and team decisions. Only
decoding changes: each request is sent with ``structured_outputs`` added, and the reply may
then arrive as plain JSON text. No file of the experiment is changed.

  jsonrun.py probe --model M --base-url U --api-key-file F   exit 0 if the server obeys
  jsonrun.py run ...            same arguments as ``python -m eval.debate run``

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
from eval.debate import llm, prompts  # noqa: E402
from eval.debate.__main__ import _key, main  # noqa: E402


def send(endpoint, request, schema, timeout):
    body = {
        "model": request.model,
        "max_tokens": getattr(request, "max_tokens", None) or llm.MAX_TOKENS,
        "temperature": request.temperature,
        "messages": [{"role": "system", "content": request.system},
                     {"role": "user", "content": request.user}],
        "tools": [{"type": "function", "function": {
            "name": llm.TOOL, "description": llm.TOOL_DESCRIPTION, "parameters": schema}}],
        "tool_choice": {"type": "function", "function": {"name": llm.TOOL}},
        "structured_outputs": {"json": schema},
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
            raise llm.UnusableReply(f"no JSON in the reply (finish_reason {choice.get('finish_reason')})")
        text = text[start:end + 1]
    return json.loads(text), reply.get("usage") or {}


def constrained(endpoint, request, timeout):
    schema = getattr(request, "parameters", None) or prompts.schema(request.ids)
    return send(endpoint, request, schema, timeout)


def probe(argv) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-file")
    args = parser.parse_args(argv)
    only = "QX-ONLY-7731"      # a value the model would not write unless it had to
    schema = {"type": "object", "properties": {"m1": {"type": "string", "enum": [only]}},
              "required": ["m1"], "additionalProperties": False}
    request = llm.Request(args.model, "Record your answer.", "Say hello.", [])
    endpoint = {"base_url": args.base_url, "api_key": _key(args.api_key_file)}
    try:
        got, _ = send(endpoint, request, schema, 300.0)
    except Exception as error:
        print(f"probe failed: {type(error).__name__}: {error}")
        return 1
    print("probe reply:", got)
    return 0 if got == {"m1": only} else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        sys.exit(probe(sys.argv[2:]))
    llm.Caller = functools.partial(llm.Caller, transport=constrained)
    sys.exit(main(sys.argv[1:]))
