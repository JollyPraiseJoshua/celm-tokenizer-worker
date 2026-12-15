import "jsr:@supabase/functions-js/edge-runtime.d.ts";

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-client-info",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const DATASET_IDS = [
  "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f",
  "a8fe9d2a-768a-4a61-91b6-5e4c3bf27b98",
];

function json(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { ...CORS, "Content-Type": "application/json" },
  });
}
function roleFromJwt(token: string): string | null {
  try {
    const part = token.split(".")[1];
    if (!part) return null;
    const normalized = part.replace(/-/g, "+").replace(/_/g, "/");
    const payload = JSON.parse(atob(normalized.padEnd(Math.ceil(normalized.length / 4) * 4, "=")));
    return payload.role ?? null;
  } catch { return null; }
}
function clean(value: unknown, max = 500): string {
  return typeof value === "string" ? value.replace(/\s+/g, " ").trim().slice(0, max) : "";
}
function termsOf(query: string): string[] {
  const stop = new Set(["the","and","for","with","from","that","this","what","when","where","which","who","how","does","can","could","should","would","about","into","your","you","are","was","were"]);
  return [...new Set(query.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? [])]
    .filter((word) => !stop.has(word)).slice(0, 8);
}
async function callExistingFunction(base: string, key: string, slug: string, body: unknown) {
  const response = await fetch(`${base}/functions/v1/${slug}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "apikey": key, "Authorization": `Bearer ${key}` },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(25000),
  });
  const raw = await response.text();
  let data: any;
  try { data = JSON.parse(raw); } catch { data = { error: raw.slice(0, 300) }; }
  if (!response.ok) throw new Error(`${slug} returned HTTP ${response.status}: ${clean(data?.error || data?.message, 250)}`);
  return data;
}
async function searchInternal(base: string, key: string, query: string) {
  const terms = termsOf(query);
  if (!terms.length) return { success: true, action: "search_internal", query, result_count: 0, results: [], reason: "No searchable terms." };
  const url = new URL(`${base}/rest/v1/training_examples`);
  url.searchParams.set("select", "id,dataset_id,text_content,source_label,content_type,created_at");
  url.searchParams.set("dataset_id", `in.(${DATASET_IDS.join(",")})`);
  url.searchParams.set("review_status", "eq.approved");
  url.searchParams.set("pretraining_split", "eq.train");
  url.searchParams.set("language_code", "eq.en");
  url.searchParams.set("or", `(${terms.map((term) => `text_content.ilike.*${term}*`).join(",")})`);
  url.searchParams.set("limit", "100");
  const response = await fetch(url, {
    headers: {
      "apikey": key, "Authorization": `Bearer ${key}`,
      "Accept-Profile": "celm",
    },
    signal: AbortSignal.timeout(15000),
  });
  if (!response.ok) throw new Error(`Internal corpus search failed with HTTP ${response.status}: ${(await response.text()).slice(0, 250)}`);
  const rows = await response.json();
  const ranked = (Array.isArray(rows) ? rows : []).map((row: any) => {
    const text = clean(row.text_content, 5000);
    const lower = text.toLowerCase();
    const matched = terms.filter((term) => lower.includes(term));
    return {
      id: row.id, dataset_id: row.dataset_id,
      title: clean(row.source_label, 220) || "CELM approved Q&A",
      content: text.slice(0, 1400),
      content_type: row.content_type ?? null,
      matched_terms: matched,
      relevance: matched.length / terms.length,
    };
  }).filter((row: any) => row.relevance > 0)
    .sort((a: any, b: any) => b.relevance - a.relevance)
    .slice(0, 8);
  return { success: true, action: "search_internal", query, result_count: ranked.length, results: ranked };
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: CORS });
  if (req.method !== "POST") return json({ success: false, error: "POST required" }, 405);

  const auth = req.headers.get("Authorization") ?? "";
  const jwt = auth.replace(/^Bearer\s+/i, "");
  const role = roleFromJwt(jwt);
  if (!jwt || !["authenticated", "service_role"].includes(role ?? "")) {
    return json({ success: false, error: "A valid signed-in user or trusted backend JWT is required." }, 401);
  }

  const base = Deno.env.get("SUPABASE_URL");
  const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY");
  if (!base || !serviceKey) return json({ success: false, error: "Server configuration is missing." }, 500);

  if (role === "authenticated") {
    const check = await fetch(`${base}/auth/v1/user`, {
      headers: { "apikey": serviceKey, "Authorization": `Bearer ${jwt}` },
      signal: AbortSignal.timeout(10000),
    });
    if (!check.ok) return json({ success: false, error: "User session could not be verified." }, 401);
  }

  try {
    const body = await req.json();
    const action = clean(body?.action, 40);
    const query = clean(body?.query, 500);
    const actionId = clean(body?.action_id, 80) || null;

    if (action === "search_internal") {
      if (query.length < 2) return json({ success: false, error: "A query of at least two characters is required." }, 400);
      return json({ ...await searchInternal(base, serviceKey, query), action_id: actionId });
    }

    if (action === "search_web") {
      if (query.length < 2) return json({ success: false, error: "A query of at least two characters is required." }, 400);
      const result = await callExistingFunction(base, serviceKey, "code-easier-web-search", { query });
      return json({
        success: result?.success === true,
        action: "search_web",
        action_id: actionId,
        query,
        result_count: Number(result?.resultCount) || (Array.isArray(result?.results) ? result.results.length : 0),
        results: Array.isArray(result?.results) ? result.results.slice(0, 10) : [],
        diagnostics: result?.searchDiagnostics ?? null,
        error: result?.success === true ? null : clean(result?.error || result?.message, 300) || "Web search returned no usable results.",
      }, result?.success === true ? 200 : 502);
    }

    if (action === "read_webpage") {
      let pageUrl: URL;
      try { pageUrl = new URL(clean(body?.url, 2000)); }
      catch { return json({ success: false, error: "A valid webpage URL is required." }, 400); }
      if (!["http:", "https:"].includes(pageUrl.protocol) || pageUrl.username || pageUrl.password) {
        return json({ success: false, error: "Only public HTTP/HTTPS webpage URLs are allowed." }, 400);
      }
      const result = await callExistingFunction(base, serviceKey, "code-easier-web-reader", { url: pageUrl.toString() });
      if (result?.success === false || !(result?.content || result?.text || result?.body)) {
        return json({ success: false, action: "read_webpage", action_id: actionId, url: pageUrl.toString(), error: clean(result?.error || result?.message, 300) || "The page could not be read." }, 502);
      }
      return json({
        success: true, action: "read_webpage", action_id: actionId,
        title: clean(result?.title, 300) || "Retrieved webpage",
        url: clean(result?.url, 2000) || pageUrl.toString(),
        content: clean(result?.content || result?.text || result?.body, 12000),
      });
    }

    return json({
      success: false,
      error: "Unknown action. Supported actions: search_internal, search_web, read_webpage.",
    }, 400);
  } catch (error) {
    return json({ success: false, error: clean(error instanceof Error ? error.message : String(error), 500) }, 502);
  }
});
