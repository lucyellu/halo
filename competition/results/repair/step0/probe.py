"""One arithmetic request to see where the reasoning goes: probe.py <served name> <out.json> [effort]."""
import json
import sys
import urllib.request

name, out = sys.argv[1], sys.argv[2]
body = {
    "model": name,
    "messages": [{"role": "user", "content": "Compute 47 * 13 + 512. End with a line 'Answer: <number>'."}],
    "temperature": 0,
    "max_tokens": 2048,
}
if len(sys.argv) > 3:
    body["chat_template_kwargs"] = {"reasoning_effort": sys.argv[3]}
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
)
with urllib.request.urlopen(req, timeout=300) as r:
    reply = json.load(r)
open(out, "w").write(json.dumps(reply, indent=1))
msg = reply["choices"][0]["message"]
print(json.dumps({
    "effort": body.get("chat_template_kwargs"),
    "usage": reply.get("usage"),
    "finish": reply["choices"][0].get("finish_reason"),
    "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "")[:600],
    "content": (msg.get("content") or "")[:600],
}, indent=1))
