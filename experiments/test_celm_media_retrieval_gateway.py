import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urlparse

ENDPOINT = os.environ["CELM_RETRIEVAL_URL"]
API_KEY = os.environ["SUPABASE_PUBLISHABLE_KEY"]
OIDC_AUDIENCE = os.environ.get("GITHUB_OIDC_AUDIENCE", "celm-retrieval-evaluation")
TIMEOUT = 35


def get_github_oidc_token():
    request_url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    request_token = os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
    separator = "&" if "?" in request_url else "?"
    url = request_url + separator + "audience=" + OIDC_AUDIENCE
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {request_token}"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        payload = json.loads(response.read().decode("utf-8"))
    token = payload.get("value")
    if not isinstance(token, str) or not token:
        raise RuntimeError("GitHub did not issue an OIDC identity token.")
    return token


OIDC_TOKEN = get_github_oidc_token()
HEADERS = {
    "Content-Type": "application/json",
    "apikey": API_KEY,
    "Authorization": f"Bearer {OIDC_TOKEN}",
}


def call_gateway(payload):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(ENDPOINT, data=body, headers=HEADERS, method="POST")
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            raw = response.read(2_000_000).decode("utf-8", errors="replace")
            status = response.status
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw_response": raw[:4000]}
        return {"http_status": status, "elapsed_seconds": round(time.time() - started, 2),
                "transport_ok": 200 <= status < 300, "data": data}
    except urllib.error.HTTPError as exc:
        raw = exc.read(12000).decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw_response": raw}
        return {"http_status": exc.code, "elapsed_seconds": round(time.time() - started, 2),
                "transport_ok": False, "data": data}
    except Exception as exc:
        return {"http_status": None, "elapsed_seconds": round(time.time() - started, 2),
                "transport_ok": False, "error": f"{type(exc).__name__}: {exc}"}


def items_from(data, keys):
    if not isinstance(data, dict):
        return []
    for key in keys:
        value = data.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            for nested in ("results", "items", "images", "videos"):
                if isinstance(value.get(nested), list):
                    return value[nested]
    return []


def safe_url(value):
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def summarize_items(items, kind):
    summary = []
    for item in items[:10]:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("link") or item.get("image_url")
        summary.append({
            "title": item.get("title") or item.get("name"),
            "url": url,
            "url_valid": safe_url(url),
            "description": (item.get("description") or item.get("snippet") or "")[:500],
            "platform": item.get("platform"),
            "thumbnail_url": item.get("thumbnail_url") or item.get("thumbnail"),
        })
    return summary


def run_case(name, action, query, expected_keys):
    result = call_gateway({"action": action, "query": query})
    data = result.get("data", {})
    items = items_from(data, expected_keys)
    summaries = summarize_items(items, action)
    valid_urls = sum(1 for item in summaries if item["url_valid"])
    result.update({
        "test": name,
        "action": action,
        "query": query,
        "item_count": len(items),
        "valid_url_count": valid_urls,
        "items": summaries,
        "gateway_success_field": data.get("success") if isinstance(data, dict) else None,
        "diagnostics": data.get("diagnostics") if isinstance(data, dict) else None,
    })
    result["pass"] = result["transport_ok"] and len(items) > 0 and valid_urls > 0
    return result


def main():
    report = {
        "suite": "CELM live media and web retrieval gateway evaluation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_only": True,
        "training_performed": False,
        "database_writes_performed": False,
        "checkpoint_modified": False,
        "authentication": "GitHub Actions OIDC to CELM evaluation gateway; no GitHub secret key required",
        "tests": [],
    }

    text_result = run_case(
        "text_web_search", "search_web",
        "latest developments in solar energy storage technology",
        ("results", "items"),
    )
    report["tests"].append(text_result)

    # Read the first usable URL returned by text search, exercising the separate reader.
    first_url = next((x["url"] for x in text_result.get("items", []) if x["url_valid"]), None)
    if first_url:
        page = call_gateway({"action": "read_webpage", "url": first_url})
        pdata = page.get("data", {})
        content = pdata.get("content") if isinstance(pdata, dict) else None
        if not isinstance(content, str):
            content = pdata.get("text") if isinstance(pdata, dict) else None
        page.update({
            "test": "webpage_read",
            "url": first_url,
            "title": pdata.get("title") if isinstance(pdata, dict) else None,
            "characters_read": len(content) if isinstance(content, str) else 0,
            "pass": page["transport_ok"] and isinstance(content, str) and len(content.strip()) >= 200,
        })
        report["tests"].append(page)
    else:
        report["tests"].append({"test": "webpage_read", "pass": False,
                                "error": "Skipped because text search returned no usable URL."})

    report["tests"].append(run_case(
        "image_search", "search_images", "Murchison Falls waterfall Uganda photographs",
        ("images", "results", "items"),
    ))
    report["tests"].append(run_case(
        "video_search", "search_videos", "educational videos explaining how solar panels work",
        ("videos", "results", "items"),
    ))

    # Combined subject probe checks that all three modes can retrieve about one subject.
    combined = {
        "test": "combined_subject_probe",
        "query": "Murchison Falls National Park Uganda",
        "text": call_gateway({"action": "search_web", "query": "Murchison Falls National Park Uganda"}),
        "images": call_gateway({"action": "search_images", "query": "Murchison Falls National Park Uganda"}),
        "videos": call_gateway({"action": "search_videos", "query": "Murchison Falls National Park Uganda"}),
    }
    for key, item_keys in (("text", ("results", "items")), ("images", ("images", "results", "items")),
                           ("videos", ("videos", "results", "items"))):
        data = combined[key].get("data", {})
        items = items_from(data, item_keys)
        combined[key]["item_count"] = len(items)
        combined[key]["items"] = summarize_items(items, key)
    combined["pass"] = all(combined[k]["transport_ok"] and combined[k]["item_count"] > 0
                           for k in ("text", "images", "videos"))
    report["tests"].append(combined)

    report["passed_tests"] = sum(1 for t in report["tests"] if t.get("pass"))
    report["total_tests"] = len(report["tests"])
    report["overall_pass"] = report["passed_tests"] == report["total_tests"]
    with open("celm-media-retrieval-gateway-report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({
        "passed_tests": report["passed_tests"],
        "total_tests": report["total_tests"],
        "overall_pass": report["overall_pass"],
        "test_results": [
            {"test": t.get("test"), "pass": t.get("pass"),
             "http_status": t.get("http_status"),
             "item_count": t.get("item_count"),
             "valid_url_count": t.get("valid_url_count"),
             "error": t.get("error")}
            for t in report["tests"]
        ],
    }, indent=2))
    if not report["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
