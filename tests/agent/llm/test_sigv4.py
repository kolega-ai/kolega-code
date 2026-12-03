"""AWS Signature Version 4 signer, pinned to AWS's published vectors (no network).

Expected values are transcribed from external sources, never derived from the signer:

- https://docs.aws.amazon.com/AmazonS3/latest/developerguide/sig-v4-header-based-auth.html ("Examples: Signature
  Calculations"). That page writes the Authorization header without spaces after the commas; AWS accepts that
  interchangeably with the spaced form its SDKs emit, which is the form pinned here.
- The AWS SigV4 test suite (``awslabs/aws-sig-v4-test-suite``). The repository is no longer online; the vectors
  below were verified byte-identical in the ``mongodb/libmongocrypt`` and ``bazelbuild/bazel`` third-party mirrors.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple

import pytest

from kolega_code.llm.providers._sigv4 import canonical_request, sign_request, signing_key

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
SUITE_HOST = "example.amazonaws.com"
SUITE_BASE_URL = f"https://{SUITE_HOST}/"
SUITE_NOW = datetime(2015, 8, 30, 12, 36, tzinfo=timezone.utc)
SUITE_CREDENTIALS: dict[str, str] = {
    "service": "service",
    "region": "us-east-1",
    "access_key": "AKIDEXAMPLE",
    "secret_key": "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
}
SUITE_TOKEN = (
    "AQoDYXdzEPT//////////wEXAMPLEtc764bNrC9SAPBSM22wDOk4x4HIZ8j4FZTwdQWLWs"
    "KWHGBuFqwAeMicRXmxfpSPfIeoIYRqTflfKD8YUuwthAx7mSEI/qkPpKPi/kMcGdQrmGde"
    "ehM4IC1NtBmUpp2wUE8phUZampKsburEDy0KPkyQDYwT7WZ0wq5VSXDvp75YU9HFvlRd8T"
    "x6q6fE8YQcHNVXAkiY9q6d+xo0rKwT38xVqr7ZD0u0iPPkUL64lIZbqBAz+scqKmlzm8FD"
    "rypNC9Yjc8fPOLn9FX9KSYvKTr4rvx3iSIlTJabIQwj2ICCR/oLxBA=="
)
S3_HOST = "examplebucket.s3.amazonaws.com"
S3_NOW = datetime(2013, 5, 24, tzinfo=timezone.utc)
S3_CREDENTIALS: dict[str, str] = {
    "service": "s3",
    "region": "us-east-1",
    "access_key": "AKIAIOSFODNN7EXAMPLE",
    "secret_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
}
BEDROCK_BASE_URL = "https://bedrock-runtime.us-east-1.amazonaws.com"
BEDROCK_URL = f"{BEDROCK_BASE_URL}/model/us.anthropic.claude-sonnet-5/converse"
BEDROCK_BODY = b'{"messages":[{"role":"user","content":[{"text":"Hello"}]}],"inferenceConfig":{"maxTokens":512}}'
BEDROCK_HEADERS = {"Content-Type": "application/json", "Accept": "application/json"}
BEDROCK_CREDENTIALS: dict[str, str] = {
    "service": "bedrock",
    "region": "us-east-1",
    "access_key": "AKIAIOSFODNN7EXAMPLE",
    "secret_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
}


class Vector(NamedTuple):
    method: str
    url: str
    headers: dict[str, str]
    body: bytes
    canonical_request: str
    canonical_request_hash: str
    authorization: str
    session_token: str = ""


_SUITE_AUTHZ = "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, "
_SUITE_HEADERS = f"host:{SUITE_HOST}\nx-amz-date:20150830T123600Z\n"

SUITE_VECTORS: dict[str, Vector] = {
    "get-vanilla": Vector(
        "GET",
        SUITE_BASE_URL,
        {},
        b"",
        f"GET\n/\n\n{_SUITE_HEADERS}\nhost;x-amz-date\n{EMPTY_SHA256}",
        "bb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63",
        _SUITE_AUTHZ + "SignedHeaders=host;x-amz-date, "
        "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
    ),
    "get-vanilla-query-order-key-case": Vector(
        "GET",
        f"{SUITE_BASE_URL}?Param2=value2&Param1=value1",
        {},
        b"",
        f"GET\n/\nParam1=value1&Param2=value2\n{_SUITE_HEADERS}\nhost;x-amz-date\n{EMPTY_SHA256}",
        "816cd5b414d056048ba4f7c5386d6e0533120fb1fcfa93762cf0fc39e2cf19e0",
        _SUITE_AUTHZ + "SignedHeaders=host;x-amz-date, "
        "Signature=b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500",
    ),
    "get-vanilla-utf8-query": Vector(
        "GET",
        f"{SUITE_BASE_URL}?\u1234=bar",
        {},
        b"",
        f"GET\n/\n%E1%88%B4=bar\n{_SUITE_HEADERS}\nhost;x-amz-date\n{EMPTY_SHA256}",
        "eb30c5bed55734080471a834cc727ae56beb50e5f39d1bff6d0d38cb192a7073",
        _SUITE_AUTHZ + "SignedHeaders=host;x-amz-date, "
        "Signature=2cdec8eed098649ff3a119c94853b13c643bcf08f8b0a1d91e12c9027818dd04",
    ),
    "post-vanilla": Vector(
        "POST",
        SUITE_BASE_URL,
        {},
        b"",
        f"POST\n/\n\n{_SUITE_HEADERS}\nhost;x-amz-date\n{EMPTY_SHA256}",
        "553f88c9e4d10fc9e109e2aeb65f030801b70c2f6468faca261d401ae622fc87",
        _SUITE_AUTHZ + "SignedHeaders=host;x-amz-date, "
        "Signature=5da7c1a2acd57cee7505fc6676e4e544621c30862966e37dddb68e92efbe5d6b",
    ),
    "post-vanilla-query": Vector(
        "POST",
        f"{SUITE_BASE_URL}?Param1=value1",
        {},
        b"",
        f"POST\n/\nParam1=value1\n{_SUITE_HEADERS}\nhost;x-amz-date\n{EMPTY_SHA256}",
        "9d659678c1756bb3113e2ce898845a0a79dbbc57b740555917687f1b3340fbbd",
        _SUITE_AUTHZ + "SignedHeaders=host;x-amz-date, "
        "Signature=28038455d6de14eafc1f9222cf5aa6f1a96197d7deb8263271d420d138af7f11",
    ),
    "post-x-www-form-urlencoded": Vector(
        "POST",
        SUITE_BASE_URL,
        {"Content-Type": "application/x-www-form-urlencoded"},
        b"Param1=value1",
        f"POST\n/\n\ncontent-type:application/x-www-form-urlencoded\n{_SUITE_HEADERS}\n"
        f"content-type;host;x-amz-date\n9095672bbd1f56dfc5b65f3e153adc8731a4a654192329106275f4c7b24d0b6e",
        "42a5e5bb34198acb3e84da4f085bb7927f2bc277ca766e6d19c73c2154021281",
        _SUITE_AUTHZ + "SignedHeaders=content-type;host;x-amz-date, "
        "Signature=ff11897932ad3f4e8b18135d722051e5ac45fc38421b1da7b9d196a0fe09473a",
    ),
    "get-header-value-trim": Vector(
        "GET",
        SUITE_BASE_URL,
        {"My-Header1": "  value1  ", "My-Header2": '"a   b   c"'},
        b"",
        f'GET\n/\n\nhost:{SUITE_HOST}\nmy-header1:value1\nmy-header2:"a b c"\nx-amz-date:20150830T123600Z\n\n'
        f"host;my-header1;my-header2;x-amz-date\n{EMPTY_SHA256}",
        "a726db9b0df21c14f559d0a978e563112acb1b9e05476f0a6a1c7d68f28605c7",
        _SUITE_AUTHZ + "SignedHeaders=host;my-header1;my-header2;x-amz-date, "
        "Signature=acc3ed3afb60bb290fc8d2dd0098b9911fcaa05412b367055dee359757a9c736",
    ),
    "post-sts-header-before": Vector(
        "POST",
        SUITE_BASE_URL,
        {},
        b"",
        f"POST\n/\n\n{_SUITE_HEADERS}x-amz-security-token:{SUITE_TOKEN}\n\n"
        f"host;x-amz-date;x-amz-security-token\n{EMPTY_SHA256}",
        "c237e1b440d4c63c32ca95b5b99481081cb7b13c7e40434868e71567c1a882f6",
        _SUITE_AUTHZ + "SignedHeaders=host;x-amz-date;x-amz-security-token, "
        "Signature=85d96828115b5dc0cfc3bd16ad9e210dd772bbebba041836c64533a82be05ead",
        session_token=SUITE_TOKEN,
    ),
}

_S3_AUTHZ = "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
_WELCOME_HASH = "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072"

S3_VECTORS: dict[str, Vector] = {
    "get-object": Vector(
        "GET",
        f"https://{S3_HOST}/test.txt",
        {"Range": "bytes=0-9", "X-Amz-Content-Sha256": EMPTY_SHA256},
        b"",
        f"GET\n/test.txt\n\nhost:{S3_HOST}\nrange:bytes=0-9\nx-amz-content-sha256:{EMPTY_SHA256}\n"
        f"x-amz-date:20130524T000000Z\n\nhost;range;x-amz-content-sha256;x-amz-date\n{EMPTY_SHA256}",
        "7344ae5b7ee6c3e7e6b0fe0640412a37625d1fbfff95c48bbb2dc43964946972",
        _S3_AUTHZ + "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41",
    ),
    "put-object": Vector(
        "PUT",
        f"https://{S3_HOST}/test%24file.text",
        {
            "Date": "Fri, 24 May 2013 00:00:00 GMT",
            "X-Amz-Date": "20130524T000000Z",
            "X-Amz-Storage-Class": "REDUCED_REDUNDANCY",
            "X-Amz-Content-Sha256": _WELCOME_HASH,
        },
        b"Welcome to Amazon S3.",
        f"PUT\n/test%24file.text\n\ndate:Fri, 24 May 2013 00:00:00 GMT\nhost:{S3_HOST}\n"
        f"x-amz-content-sha256:{_WELCOME_HASH}\n"
        f"x-amz-date:20130524T000000Z\nx-amz-storage-class:REDUCED_REDUNDANCY\n\n"
        f"date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class\n{_WELCOME_HASH}",
        "9e0e90d9c76de8fa5b200d8c849cd5b8dc7a3be3951ddb7f6a76b4158342019d",
        _S3_AUTHZ + "SignedHeaders=date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class, "
        "Signature=98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd",
    ),
    "get-bucket-lifecycle": Vector(
        "GET",
        f"https://{S3_HOST}/?lifecycle",
        {"X-Amz-Content-Sha256": EMPTY_SHA256},
        b"",
        f"GET\n/\nlifecycle=\nhost:{S3_HOST}\nx-amz-content-sha256:{EMPTY_SHA256}\nx-amz-date:20130524T000000Z\n\n"
        f"host;x-amz-content-sha256;x-amz-date\n{EMPTY_SHA256}",
        "9766c798316ff2757b517bc739a67f6213b4ab36dd5da2f94eaebf79c77395ca",
        _S3_AUTHZ + "SignedHeaders=host;x-amz-content-sha256;x-amz-date, "
        "Signature=fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543",
    ),
    "get-bucket-list-objects": Vector(
        "GET",
        f"https://{S3_HOST}/?max-keys=2&prefix=J",
        {"X-Amz-Content-Sha256": EMPTY_SHA256},
        b"",
        f"GET\n/\nmax-keys=2&prefix=J\nhost:{S3_HOST}\n"
        f"x-amz-content-sha256:{EMPTY_SHA256}\nx-amz-date:20130524T000000Z\n\n"
        f"host;x-amz-content-sha256;x-amz-date\n{EMPTY_SHA256}",
        "df57d21db20da04d7fa30298dd4488ba3a2b47ca3a489c74750e0f1e7df1b9b7",
        _S3_AUTHZ + "SignedHeaders=host;x-amz-content-sha256;x-amz-date, "
        "Signature=34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7",
    ),
}


def _signed_names(authorization: str) -> list[str]:
    return authorization.split("SignedHeaders=", 1)[1].split(",", 1)[0].split(";")


def _suite_sign(
    method: str, url: str, headers: Mapping[str, str] | None = None, body: bytes = b"", **overrides: Any
) -> dict[str, str]:
    return sign_request(method, url, headers or {}, body, **{**SUITE_CREDENTIALS, "now": SUITE_NOW, **overrides})


def _bedrock_sign(body: bytes = BEDROCK_BODY, **overrides: Any) -> dict[str, str]:
    return sign_request(
        "POST", BEDROCK_URL, BEDROCK_HEADERS, body, **{**BEDROCK_CREDENTIALS, "now": SUITE_NOW, **overrides}
    )


def _assert_vector(vector: Vector, now: datetime, credentials: Mapping[str, str]) -> None:
    result = sign_request(
        vector.method,
        vector.url,
        vector.headers,
        vector.body,
        now=now,
        session_token=vector.session_token or None,
        **credentials,
    )
    assert result["Authorization"] == vector.authorization
    body_hash = vector.canonical_request.rpartition("\n")[2]
    assert result["X-Amz-Content-Sha256"] == body_hash
    signed = set(_signed_names(vector.authorization))
    signed_headers = {name: value for name, value in result.items() if name.lower() in signed}
    canonical, signed_names = canonical_request(vector.method, vector.url, signed_headers, body_hash)
    assert canonical == vector.canonical_request
    assert signed_names == ";".join(sorted(signed))
    assert hashlib.sha256(canonical.encode()).hexdigest() == vector.canonical_request_hash


@pytest.mark.parametrize("vector", S3_VECTORS.values(), ids=list(S3_VECTORS))
def test_aws_documentation_examples(vector: Vector) -> None:
    _assert_vector(vector, S3_NOW, S3_CREDENTIALS)


def test_documentation_get_object_example_pins_every_added_header() -> None:
    vector = S3_VECTORS["get-object"]
    result = sign_request(vector.method, vector.url, vector.headers, vector.body, now=S3_NOW, **S3_CREDENTIALS)
    assert result == {
        "Range": "bytes=0-9",
        "X-Amz-Content-Sha256": EMPTY_SHA256,
        "Host": S3_HOST,
        "X-Amz-Date": "20130524T000000Z",
        "Authorization": vector.authorization,
    }


SUITE_CASES = [(name, vector.url) for name, vector in SUITE_VECTORS.items()]
SUITE_CASES.append(("get-vanilla-utf8-query-preencoded", f"{SUITE_BASE_URL}?%E1%88%B4=bar"))


@pytest.mark.parametrize(("case", "url"), SUITE_CASES, ids=[case for case, _ in SUITE_CASES])
def test_aws_sigv4_test_suite(case: str, url: str) -> None:
    vector = SUITE_VECTORS[case.removesuffix("-preencoded")]
    _assert_vector(vector._replace(url=url), SUITE_NOW, SUITE_CREDENTIALS)


def test_session_token_is_sent_and_signed() -> None:
    without = _suite_sign("POST", SUITE_BASE_URL)
    assert "X-Amz-Security-Token" not in without
    with_token = _suite_sign("POST", SUITE_BASE_URL, session_token=SUITE_TOKEN)
    assert with_token["X-Amz-Security-Token"] == SUITE_TOKEN
    assert _signed_names(with_token["Authorization"]) == ["host", "x-amz-date", "x-amz-security-token"]
    assert with_token["Authorization"] != without["Authorization"]
    other_token = _suite_sign("POST", SUITE_BASE_URL, session_token=SUITE_TOKEN[:-4] + "AAAA")
    assert other_token["Authorization"] != with_token["Authorization"]
    supplied = _suite_sign("POST", SUITE_BASE_URL, {"x-amz-security-token": SUITE_TOKEN}, session_token="ignored")
    assert [name for name in supplied if name.lower() == "x-amz-security-token"] == ["x-amz-security-token"]
    assert supplied["Authorization"] == with_token["Authorization"]


def test_bedrock_converse_request_is_scoped_deterministic_and_body_bound() -> None:
    result = _bedrock_sign()
    authorization = result["Authorization"]
    scope = authorization.split("Credential=", 1)[1].split(",", 1)[0].partition("/")[2]
    assert scope == "20150830/us-east-1/bedrock/aws4_request"
    assert _signed_names(authorization) == ["accept", "content-type", "host", "x-amz-date"]
    assert re.fullmatch(r"[0-9a-f]{64}", authorization.rpartition("Signature=")[2])
    assert result["Host"] == "bedrock-runtime.us-east-1.amazonaws.com"
    assert result["X-Amz-Date"] == "20150830T123600Z"
    assert result["X-Amz-Content-Sha256"] == hashlib.sha256(BEDROCK_BODY).hexdigest()
    canonical, _ = canonical_request("POST", BEDROCK_URL, {}, EMPTY_SHA256)
    assert canonical.startswith("POST\n/model/us.anthropic.claude-sonnet-5/converse\n\n")
    assert _bedrock_sign() == result
    assert _bedrock_sign(body=BEDROCK_BODY + b" ")["Authorization"] != authorization


@pytest.mark.parametrize(
    ("suffix", "path"),
    [
        ("", "/"),
        ("/", "/"),
        ("/model/us.anthropic.claude-sonnet-5/converse", "/model/us.anthropic.claude-sonnet-5/converse"),
        ("/model/us.anthropic.claude-sonnet-4-5:v1:0/converse", "/model/us.anthropic.claude-sonnet-4-5:v1:0/converse"),
        ("/model/amazon.nova_2-lite.v1%3A0/converse", "/model/amazon.nova_2-lite.v1%3A0/converse"),
    ],
)
def test_canonical_uri_is_the_path_exactly_as_sent(suffix: str, path: str) -> None:
    canonical, _ = canonical_request("POST", BEDROCK_BASE_URL + suffix, {}, EMPTY_SHA256)
    assert canonical.split("\n")[:2] == ["POST", path]


def test_caller_supplied_host_and_date_are_signed_not_duplicated() -> None:
    vanilla = SUITE_VECTORS["get-vanilla"]
    headers = {"host": SUITE_HOST, "x-AmZ-dAtE": "20150830T123600Z"}
    result = _suite_sign("GET", SUITE_BASE_URL, headers, now=datetime(2030, 1, 1, tzinfo=timezone.utc))
    assert result == {
        "host": SUITE_HOST,
        "x-AmZ-dAtE": "20150830T123600Z",
        "X-Amz-Content-Sha256": EMPTY_SHA256,
        "Authorization": vanilla.authorization,
    }
    other = _suite_sign("GET", SUITE_BASE_URL, {"Host": "other.amazonaws.com"})
    assert other["Authorization"] != vanilla.authorization
    signed = {name: value for name, value in other.items() if name.lower() in _signed_names(other["Authorization"])}
    assert "host:other.amazonaws.com\n" in canonical_request("GET", SUITE_BASE_URL, signed, EMPTY_SHA256)[0]


def test_header_names_are_case_insensitive_and_original_casing_is_preserved() -> None:
    result = _suite_sign("POST", SUITE_BASE_URL, {"CONTENT-TYPE": "application/json", "accept": "application/json"})
    assert result["CONTENT-TYPE"] == "application/json"
    assert result["accept"] == "application/json"
    assert "Content-Type" not in result
    assert "Accept" not in result
    assert _signed_names(result["Authorization"]) == ["accept", "content-type", "host", "x-amz-date"]
    canonical, signed = canonical_request("GET", SUITE_BASE_URL, {"X-Custom": "b", "x-custom": "a"}, EMPTY_SHA256)
    assert "x-custom:b,a\n" in canonical
    assert signed == "x-custom"


def test_caller_authorization_is_replaced_and_never_signed() -> None:
    vanilla = SUITE_VECTORS["get-vanilla"]
    result = _suite_sign("GET", SUITE_BASE_URL, {"Authorization": "Bearer stale", "authorization": "Basic stale"})
    assert [name for name in result if name.lower() == "authorization"] == ["Authorization"]
    assert result["Authorization"] == vanilla.authorization
    assert (
        canonical_request("GET", SUITE_BASE_URL, {"Host": SUITE_HOST, "Authorization": "x"}, EMPTY_SHA256)[1] == "host"
    )


def test_query_string_is_sorted_after_encoding() -> None:
    url = f"{SUITE_BASE_URL}?b=2&a=1&a=0&empty=&q=a b/c~d%2Be&k=%C3%A4"
    canonical, _ = canonical_request("GET", url, {}, EMPTY_SHA256)
    assert canonical.split("\n")[2] == "a=0&a=1&b=2&empty=&k=%C3%A4&q=a%20b%2Fc~d%2Be"
    plus_as_space = canonical_request("GET", f"{SUITE_BASE_URL}?q=a+b", {}, EMPTY_SHA256)[0]
    assert plus_as_space.split("\n")[2] == "q=a%20b"
    assert canonical_request("GET", SUITE_BASE_URL, {}, EMPTY_SHA256)[0].split("\n")[2] == ""


@pytest.mark.parametrize(
    "url", ["example.amazonaws.com/", "ftp://example.amazonaws.com/", "https:///path", "//example.amazonaws.com/"]
)
def test_rejects_urls_without_an_http_scheme_or_host(url: str) -> None:
    with pytest.raises(ValueError):
        _suite_sign("GET", url)
    with pytest.raises(ValueError):
        canonical_request("GET", url, {}, EMPTY_SHA256)


@pytest.mark.parametrize(
    "now", [datetime(2015, 8, 30, 12, 36), datetime(2015, 8, 30, 8, 36, tzinfo=timezone(timedelta(hours=-4)))]
)
def test_naive_and_offset_timestamps_are_read_as_the_same_utc_instant(now: datetime) -> None:
    result = _suite_sign("GET", SUITE_BASE_URL, now=now)
    assert result["X-Amz-Date"] == "20150830T123600Z"
    assert result["Authorization"] == SUITE_VECTORS["get-vanilla"].authorization


def test_defaults_to_the_current_utc_time() -> None:
    before = datetime.now(timezone.utc).replace(microsecond=0)
    result = _suite_sign("GET", SUITE_BASE_URL, now=None)
    stamp = datetime.strptime(result["X-Amz-Date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    assert before <= stamp <= datetime.now(timezone.utc)
    assert f"/{result['X-Amz-Date'][:8]}/us-east-1/service/aws4_request," in result["Authorization"]


@pytest.mark.parametrize(
    "override",
    [
        {"region": "us-west-2"},
        {"service": "bedrock"},
        {"secret_key": "another-secret"},
        {"now": SUITE_NOW + timedelta(seconds=1)},
    ],
)
def test_signature_is_bound_to_scope_secret_and_timestamp(override: dict[str, Any]) -> None:
    vanilla = SUITE_VECTORS["get-vanilla"]
    assert _suite_sign(vanilla.method, vanilla.url)["Authorization"] == vanilla.authorization
    assert _suite_sign(vanilla.method, vanilla.url, **override)["Authorization"] != vanilla.authorization


def test_signing_key_is_derived_from_every_scope_component() -> None:
    secret = SUITE_CREDENTIALS["secret_key"]
    key = signing_key(secret, "20150830", "us-east-1", "service")
    assert len(key) == 32
    assert key == signing_key(secret, "20150830", "us-east-1", "service")
    for date, region, service in [
        ("20150831", "us-east-1", "service"),
        ("20150830", "us-west-2", "service"),
        ("20150830", "us-east-1", "bedrock"),
    ]:
        assert key != signing_key(secret, date, region, service)
    assert key != signing_key("another-secret", "20150830", "us-east-1", "service")
