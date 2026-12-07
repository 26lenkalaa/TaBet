"""A small client for a private Supabase Storage bucket (standard library only).

The Odds API's terms do not allow publishing its data and the repository is
public, so the scheduled odds job keeps its files in a private bucket instead of
committing them. It uses SUPABASE_URL and SUPABASE_SECRET_KEY from the
environment (GitHub secrets on Actions, basketball/.env locally); only that key
can read or write the bucket. The soccer project stores its odds the same way.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

TIMEOUT_SECONDS = 60


def configured() -> bool:
    return bool(os.environ.get("SUPABASE_URL", "").strip() and os.environ.get("SUPABASE_SECRET_KEY", "").strip())


def request(method: str, path: str, data: bytes | None = None, content_type: str | None = None,
            extra_headers: dict[str, str] | None = None) -> bytes:
    url = os.environ["SUPABASE_URL"].strip().rstrip("/")
    key = os.environ["SUPABASE_SECRET_KEY"].strip()
    headers = {"apikey": key, "Authorization": f"Bearer {key}", **(extra_headers or {})}
    if content_type:
        headers["Content-Type"] = content_type
    sent = urllib.request.Request(url + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(sent, timeout=TIMEOUT_SECONDS) as response:
            body: bytes = response.read()
            return body
    except urllib.error.HTTPError as error:   # never show the key; the path and status are enough
        raise OSError(f"Supabase storage {method} {path.split('?')[0]}: HTTP {error.code} "
                      f"{error.read()[:200]!r}") from None
    except urllib.error.URLError as error:
        raise OSError(f"Could not reach Supabase: {error.reason}") from None


def ensure_bucket(bucket: str) -> None:
    """Create the bucket, private, if it does not exist yet."""
    try:
        request("POST", "/storage/v1/bucket",
                json.dumps({"id": bucket, "name": bucket, "public": False}).encode(), "application/json")
    except OSError as error:
        text = str(error).lower()
        if "409" not in text and "already exists" not in text and "duplicate" not in text:
            raise


def put(bucket: str, path: str, data: bytes, content_type: str = "text/csv") -> str:
    """Upload one file, replacing any file already at that path. Returns 'supabase:<bucket>/<path>'."""
    request("POST", f"/storage/v1/object/{bucket}/{urllib.parse.quote(path)}", data, content_type,
            {"x-upsert": "true"})
    return f"supabase:{bucket}/{path}"


def get(bucket: str, path: str) -> bytes:
    return request("GET", f"/storage/v1/object/{bucket}/{urllib.parse.quote(path)}")


def list_names(bucket: str, prefix: str = "") -> list[str]:
    """Names of the files in a bucket folder (prefix like "snapshots/"), sorted, without the folder."""
    folder = prefix.rstrip("/")
    names: list[str] = []
    while True:
        body = json.dumps({"prefix": folder, "limit": 1000, "offset": len(names),
                           "sortBy": {"column": "name", "order": "asc"}}).encode()
        page = json.loads(request("POST", f"/storage/v1/object/list/{bucket}", body, "application/json"))
        names += [item["name"] for item in page if item.get("id")]   # folders have no id
        if len(page) < 1000:
            return sorted(names)
