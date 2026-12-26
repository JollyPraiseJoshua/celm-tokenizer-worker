import "jsr:@supabase/functions-js/edge-runtime.d.ts";

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-client-info",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

function json(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { ...CORS, "Content-Type": "application/json" },
  });
}

function getDefaultSecretKey(): string | null {
  const direct = Deno.env.get("SUPABASE_SECRET_KEY");
  if (direct) return direct;
  const all = Deno.env.get("SUPABASE_SECRET_KEYS");
  if (!all) return null;
  try {
    const parsed = JSON.parse(all);
    const value = parsed?.default;
    if (typeof value === "string") return value;
    if (value && typeof value.api_key === "string") return value.api_key;
    if (value && typeof value.key === "string") return value.key;
  } catch { return null; }
  return null;
}
async function isAuthorized(req: Request, base: string, secretKey: string): Promise<boolean> {
  // Trusted backend calls authenticate with the Supabase secret key in apikey.
  if ((req.headers.get("apikey") ?? "") === secretKey) return true;

  // User calls authenticate with their Supabase Auth access token.
  const auth = req.headers.get("Authorization") ?? "";
  const userJwt = auth.match(/^Bearer\\s+(.+)$/i)?.[1] ?? "";
  if (!userJwt) return false;

  try {
    const response = await fetch(`${base}/auth/v1/user`, {
      headers: { "apikey": secretKey, "Authorization": `Bearer ${userJwt}` },
      signal: AbortSignal.timeout(10000),
    });
    return response.ok;
  } catch {
    return false;
  }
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
    headers: { "Content-Type": "application/json", "apikey": key },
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
  url.searchParams.set("review_status", "eq.approved");
  url.searchParams.set("pretraining_split", "eq.train");
  url.searchParams.set("language_code", "eq.en");
  url.searchParams.set("or", `(${terms.map((term) => `text_content.ilike.*${term}*`).join(",")})`);
  url.searchParams.set("limit", "100");
  const response = await fetch(url, {
    headers: {
      "apikey": key,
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

  const base = Deno.env.get("SUPABASE_URL");
  const serviceKey = getDefaultSecretKey();
  if (!base || !serviceKey) return json({ success: false, error: "Supabase secret-key configuration is missing." }, 500);
  if (!(await isAuthorized(req, base, serviceKey))) {
    return json({ success: false, error: "A valid signed-in user or Supabase secret API key is required." }, 401);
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

    if (action === "search_web" || action === "search_images" || action === "search_videos") {
      if (query.length < 2) return json({ success: false, error: "A query of at least two characters is required." }, 400);
      const isImages = action === "search_images";
      const isVideos = action === "search_videos";
      const searchedQuery = isVideos
        ? query + " video site:youtube.com/watch OR site:youtube.com/shorts OR site:vimeo.com OR site:dailymotion.com/video"
        : query;
      const result = await callExistingFunction(base, serviceKey, "code-easier-web-search", {
        query: searchedQuery,
        include_images: isImages,
      });
      const allResults = Array.isArray(result?.results) ? result.results : [];
      const videos = isVideos ? allResults.filter((item: any) => {
        try {
          const url = new URL(item.url);
          const host = url.hostname.toLowerCase().replace(/^www\./, "");
          return (
            (host === "youtube.com" && (/^\/(watch|shorts)\b/.test(url.pathname))) ||
            host === "youtu.be" ||
            host === "vimeo.com" || host.endsWith(".vimeo.com") ||
            host === "dailymotion.com" || host.endsWith(".dailymotion.com")
          );
        } catch { return false; }
      }).slice(0, 10).map((item: any) => {
        let platform = "web_video";
        let videoId: string | null = null;
        let embedUrl: string | null = null;
        try {
          const url = new URL(item.url);
          const host = url.hostname.toLowerCase().replace(/^www\./, "");
          if (host === "youtube.com" || host === "youtu.be") {
            platform = "youtube";
            videoId = host === "youtu.be" ? url.pathname.slice(1) : url.searchParams.get("v");
            if (videoId) embedUrl = "https://www.youtube.com/embed/" + videoId;
          } else if (host.includes("vimeo.com")) platform = "vimeo";
          else if (host.includes("dailymotion.com")) platform = "dailymotion";
        } catch {}
        return {
          title: clean(item.title, 250),
          url: clean(item.url, 2000),
          description: clean(item.snippet || item.content, 1000),
          platform,
          video_id: videoId,
          embed_url: embedUrl,
          thumbnail_url: videoId && platform === "youtube"
            ? "https://i.ytimg.com/vi/" + videoId + "/hqdefault.jpg"
            : null,
          source: clean(item.source, 120) || "Web search",
        };
      }) : [];
      const images = isImages && Array.isArray(result?.images) ? result.images.slice(0, 20) : [];
      const outputResults = isVideos ? videos : allResults.slice(0, 10);
      const success = result?.success === true && (isVideos ? videos.length > 0 : isImages ? images.length > 0 : true);
      return json({
        success,
        action,
        action_id: actionId,
        query,
        searched_query: searchedQuery,
        result_count: isVideos ? videos.length : isImages ? images.length : outputResults.length,
        results: isVideos ? [] : outputResults,
        images,
        videos,
        diagnostics: result?.searchDiagnostics ?? null,
        error: success ? null : clean(result?.error || result?.message, 300) ||
          (isImages ? "No image results were returned." : isVideos ? "No video results were returned." : "Web search returned no usable results."),
      }, success ? 200 : 502);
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
      error: "Unknown action. Supported actions: search_internal, search_web, search_images, search_videos, read_webpage.",
    }, 400);
  } catch (error) {
    return json({ success: false, error: clean(error instanceof Error ? error.message : String(error), 500) }, 502);
  }
});
