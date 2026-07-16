from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_API = "https://api.3dbag.nl/collections/pand/items"


def fetch_json(url: str, timeout: int) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "litai-mc-dataset-research/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    return json.loads(payload.decode("utf-8"))


def fetch_json_with_retry(url: str, timeout: int, retries: int, retry_sleep: float) -> dict[str, Any]:
    attempt = 0
    while True:
        attempt += 1
        try:
            return fetch_json(url, timeout)
        except Exception as exc:
            if attempt > retries + 1:
                raise
            sleep_for = float(retry_sleep) * float(attempt)
            print(
                json.dumps(
                    {
                        "event": "retry",
                        "attempt": attempt,
                        "retries": retries,
                        "sleep": sleep_for,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:300],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )
            time.sleep(sleep_for)


def next_link(payload: dict[str, Any]) -> str | None:
    for link in payload.get("links", []):
        if isinstance(link, dict) and link.get("rel") == "next" and link.get("href"):
            return str(link["href"])
    return None


def build_url(api_url: str, bbox: str, limit: int) -> str:
    query = urllib.parse.urlencode({"bbox": bbox, "limit": int(limit)})
    return f"{api_url}?{query}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch 3DBAG CityJSONFeature pages slowly from the public OGC API.")
    parser.add_argument("--bbox", required=True, help="minx,miny,maxx,maxy in EPSG:28992 / 3DBAG API coordinates.")
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--api-url", default=DEFAULT_API)
    parser.add_argument("--page-limit", type=int, default=100)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--max-features", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    args = parser.parse_args(argv)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    url = build_url(args.api_url, args.bbox, args.page_limit)
    pages = 0
    features = 0
    with open(args.output_jsonl, "w", encoding="utf-8") as out:
        while url:
            if args.max_pages and pages >= args.max_pages:
                break
            payload = fetch_json_with_retry(url, args.timeout, args.retries, args.retry_sleep)
            pages += 1
            page_features = [f for f in payload.get("features", []) if isinstance(f, dict)]
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            for feature in page_features:
                feature.setdefault("_collection_metadata", metadata)
                out.write(json.dumps(feature, ensure_ascii=False, sort_keys=True) + "\n")
                features += 1
                if args.max_features and features >= args.max_features:
                    url = None
                    break
            print(json.dumps({"pages": pages, "features": features, "last_page_features": len(page_features), "next": bool(next_link(payload))}), flush=True)
            if url is None:
                break
            url = next_link(payload)
            if url and args.sleep > 0:
                time.sleep(float(args.sleep))

    print(json.dumps({"output_jsonl": str(args.output_jsonl), "pages": pages, "features": features}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
