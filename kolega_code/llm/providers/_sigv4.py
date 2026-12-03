"""AWS Signature Version 4 request signing on the standard library.

Normative algorithm: https://docs.aws.amazon.com/AmazonS3/latest/developerguide/sig-v4-header-based-auth.html
"""

from __future__ import annotations

import hashlib
import hmac
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from urllib.parse import SplitResult, parse_qsl, quote, urlsplit

_ALGORITHM = "AWS4-HMAC-SHA256"


def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode(), hashlib.sha256).digest()


def signing_key(secret_key: str, date: str, region: str, service: str) -> bytes:
    key = _hmac_sha256(("AWS4" + secret_key).encode(), date)
    for part in (region, service, "aws4_request"):
        key = _hmac_sha256(key, part)
    return key


def canonical_request(method: str, url: str, headers: Mapping[str, str], body_hash: str) -> tuple[str, str]:
    parts = _split_url(url)
    canonical_headers, signed_headers = _canonical_headers(headers)
    request = "\n".join(
        (method.upper(), parts.path or "/", _canonical_query(parts.query), canonical_headers, signed_headers, body_hash)
    )
    return request, signed_headers


def sign_request(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes,
    *,
    service: str,
    region: str,
    access_key: str,
    secret_key: str,
    session_token: str | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    parts = _split_url(url)
    signed = {name: value for name, value in headers.items() if name.lower() != "authorization"}
    amz_date = _header(signed, "x-amz-date")
    if amz_date is None:
        amz_date = _amz_date(now or datetime.now(timezone.utc))
        signed["X-Amz-Date"] = amz_date
    if _header(signed, "host") is None:
        signed["Host"] = parts.netloc.rpartition("@")[2]
    if session_token and _header(signed, "x-amz-security-token") is None:
        signed["X-Amz-Security-Token"] = session_token
    body_hash = hashlib.sha256(body).hexdigest()
    request, signed_headers = canonical_request(method, url, signed, body_hash)
    scope = f"{amz_date[:8]}/{region}/{service}/aws4_request"
    string_to_sign = f"{_ALGORITHM}\n{amz_date}\n{scope}\n{hashlib.sha256(request.encode()).hexdigest()}"
    signature = _hmac_sha256(signing_key(secret_key, amz_date[:8], region, service), string_to_sign).hex()
    # Sent but not signed, like the SDK signers outside S3; a caller-supplied one is signed like any other header.
    if _header(signed, "x-amz-content-sha256") is None:
        signed["X-Amz-Content-Sha256"] = body_hash
    credential = f"{access_key}/{scope}"
    signed["Authorization"] = (
        f"{_ALGORITHM} Credential={credential}, SignedHeaders={signed_headers}, Signature={signature}"
    )
    return signed


def _split_url(url: str) -> SplitResult:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"expected an absolute http(s) URL, got {url!r}")
    return parts


def _header(headers: Mapping[str, str], name: str) -> str | None:
    return next((value for key, value in headers.items() if key.lower() == name), None)


def _amz_date(now: datetime) -> str:
    if now.tzinfo is None:
        # astimezone() reads a naive value as local time, which would silently sign the wrong instant.
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _canonical_headers(headers: Mapping[str, str]) -> tuple[str, str]:
    values: defaultdict[str, list[str]] = defaultdict(list)
    for name, value in headers.items():
        if name.lower() != "authorization":
            values[name.lower()].append(" ".join(value.split()))
    names = sorted(values)
    return "".join(f"{name}:{','.join(values[name])}\n" for name in names), ";".join(names)


def _canonical_query(query: str) -> str:
    # SigV4 sorts by encoded name, then encoded value, and never emits "+" for a space.
    pairs = sorted(
        (quote(name, safe=""), quote(value, safe="")) for name, value in parse_qsl(query, keep_blank_values=True)
    )
    return "&".join(f"{name}={value}" for name, value in pairs)
