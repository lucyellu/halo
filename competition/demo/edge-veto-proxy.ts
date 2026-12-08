// Supabase / Lovable Cloud edge function "veto-proxy": the browser calls this, never Modal directly, so the
// Modal key stays server-side. Secrets: HALO_LIVE_URL (https://lucyellu--halo-live.us-east.modal.run),
// HALO_LIVE_API_KEY (assets/keys/modal_halo_live_demo_key_1.txt). Deploy: supabase functions deploy veto-proxy
//
// Browser -> POST {action: "status" | "wake" | "veto", messages?: [...] }
// The Modal gateway re-validates the prompt and enforces the $5 GPU cap; this layer adds a per-IP rate limit.

const LIVE_URL = Deno.env.get("HALO_LIVE_URL")!;
const LIVE_KEY = Deno.env.get("HALO_LIVE_API_KEY")!;
const PER_IP_PER_MIN = 12;
const MAX_BODY = 16_000;

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const hits = new Map<string, number[]>(); // best effort: per edge-function instance

function limited(ip: string): boolean {
  const now = Date.now();
  const recent = (hits.get(ip) ?? []).filter((t) => now - t < 60_000);
  recent.push(now);
  hits.set(ip, recent);
  return recent.length > PER_IP_PER_MIN;
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { ...cors, "Content-Type": "application/json" } });

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return json({ error: "POST only" }, 405);
  const ip = req.headers.get("x-forwarded-for")?.split(",")[0].trim() ?? "unknown";
  if (limited(ip)) return json({ error: "rate limited, try again in a minute" }, 429);

  const raw = await req.text();
  if (raw.length > MAX_BODY) return json({ error: "request too large" }, 413);
  let body: { action?: string; messages?: { role: string; content: string }[] };
  try {
    body = JSON.parse(raw);
  } catch {
    return json({ error: "bad json" }, 400);
  }

  const auth = { Authorization: `Bearer ${LIVE_KEY}`, "Content-Type": "application/json" };
  let upstream: Response;
  if (body.action === "status") {
    upstream = await fetch(`${LIVE_URL}/v1/status`, { headers: auth });
  } else if (body.action === "wake") {
    upstream = await fetch(`${LIVE_URL}/v1/wake`, { method: "POST", headers: auth, body: "{}" });
  } else if (body.action === "veto" && Array.isArray(body.messages)) {
    upstream = await fetch(`${LIVE_URL}/v1/veto`, {
      method: "POST",
      headers: auth,
      body: JSON.stringify({ messages: body.messages }),
      signal: AbortSignal.timeout(120_000),
    });
  } else {
    return json({ error: "action must be status, wake or veto (with messages)" }, 400);
  }
  return new Response(await upstream.text(), {
    status: upstream.status,
    headers: { ...cors, "Content-Type": "application/json" },
  });
});
