"""Tests for the built-in generate_image tool (OpenAI GPT Image), with the HTTP API faked."""

import base64
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from kolega_code.agent.tool_backend import image_generation_tool
from kolega_code.agent.tool_backend.image_generation_tool import (
    ImageGenerationError,
    ImageGenerationTool,
    estimate_cost_usd,
)
from kolega_code.llm.models import ImageBlock, TextBlock
from kolega_code.services.file_system import LocalFileSystem

USAGE = {"input_tokens": 40, "input_tokens_details": {"text_tokens": 40, "image_tokens": 0}, "output_tokens": 1000}


def _png(mode="RGB", size=(64, 48)):
    out = io.BytesIO()
    Image.new(mode, size, (200, 40, 40, 128) if mode == "RGBA" else (200, 40, 40)).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


@pytest.fixture
def calls(monkeypatch):
    """Route the tool's HTTP calls to a fake OpenAI and record them."""
    recorded = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        if b"refuse me" in request.content:
            return httpx.Response(400, json={"error": {"code": "moderation_blocked", "message": "no"}})
        mode = "RGBA" if b"transparent" in request.content else "RGB"
        return httpx.Response(200, json={"data": [{"b64_json": _png(mode)}], "usage": USAGE})

    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", fake_client)
    return recorded


def _tool(tmp_path, *, vision=True, recorder=None, api_key: str | None = "test-key"):
    caller = SimpleNamespace(supports_vision=vision, usage_recorder=recorder, user_id="user-1", agent_type="coder")
    return ImageGenerationTool(
        tmp_path,
        "workspace-1",
        "thread-1",
        Mock(),
        SimpleNamespace(openai_api_key=api_key),
        caller,
        LocalFileSystem(tmp_path),
    )


@pytest.mark.asyncio
async def test_writes_the_picture_returns_a_preview_and_records_usage(tmp_path, calls):
    records = []
    tool = _tool(tmp_path, recorder=SimpleNamespace(record_usage=records.append))

    blocks = await tool.generate_image(
        "A road bike on a work stand.", "frontend/public/images/hero.webp", aspect_ratio="16:9"
    )

    assert (tmp_path / "frontend/public/images/hero.webp").exists()
    request = json.loads(calls[0].content)
    assert calls[0].url.path == "/v1/images/generations"
    assert calls[0].headers["Authorization"] == "Bearer test-key"
    assert request["size"] == "1536x864"
    assert request["output_format"] == "webp"
    assert request["model"] == "gpt-image-2.6-flare"
    assert request["output_compression"] == image_generation_tool.COMPRESSION
    assert isinstance(blocks[0], TextBlock) and "frontend/public/images/hero.webp" in blocks[0].text
    assert isinstance(blocks[1], ImageBlock) and blocks[1].media_type == "image/jpeg"

    record = records[0]
    assert record["kind"] == "image"
    assert (record["user_id"], record["workspace_id"], record["thread_id"]) == ("user-1", "workspace-1", "thread-1")
    assert record["model"] == "gpt-image-2.6-flare"
    assert (record["input_tokens"], record["output_tokens"]) == (40, 1000)
    assert record["cost_usd"] == estimate_cost_usd("gpt-image-2.6-flare", USAGE)
    assert record["metadata"]["path"] == "frontend/public/images/hero.webp"
    assert record["metadata"]["size"] == "1536x864"


@pytest.mark.asyncio
async def test_an_async_recorder_is_awaited(tmp_path, calls):
    records = []

    async def record(usage):
        records.append(usage)

    await _tool(tmp_path, recorder=record).generate_image("A cup.", "cup.png")
    assert records and records[0]["kind"] == "image"


@pytest.mark.asyncio
async def test_models_without_vision_get_text_only(tmp_path, calls):
    blocks = await _tool(tmp_path, vision=False).generate_image("A cup.", "cup.png")
    assert [type(block) for block in blocks] == [TextBlock]


@pytest.mark.asyncio
async def test_transparent_pictures_use_png_and_high_quality_uses_sunburst(tmp_path, calls):
    await _tool(tmp_path).generate_image(
        "An espresso cup, transparent background.", "cup.png", background="transparent", quality="high"
    )
    request = json.loads(calls[0].content)
    assert "output_compression" not in request  # PNG is lossless
    assert request["background"] == "transparent"
    assert request["model"] == "gpt-image-2.6-sunburst"


@pytest.mark.asyncio
async def test_references_go_to_the_edits_endpoint(tmp_path, calls):
    (tmp_path / "first.png").write_bytes(base64.b64decode(_png()))
    await _tool(tmp_path).generate_image("The same workshop at dusk.", "second.webp", reference_images=["first.png"])
    assert calls[0].url.path == "/v1/images/edits"
    assert b'name="image[]"; filename="first.png"' in calls[0].content


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"path": "../outside.png"}, "project-relative"),
        ({"path": "/abs/hero.png"}, "project-relative"),
        ({"path": "hero.gif"}, ".png, .webp or .jpg"),
        ({"path": "hero.jpg", "background": "transparent"}, ".png or .webp"),
        ({"path": "hero.png", "aspect_ratio": "5:4"}, "aspect_ratio"),
        ({"path": "hero.png", "reference_images": ["missing.png"]}, "not found"),
    ],
)
@pytest.mark.asyncio
async def test_bad_arguments_are_explained(tmp_path, calls, kwargs, message):
    with pytest.raises(ImageGenerationError, match=message):
        await _tool(tmp_path).generate_image("A thing.", **kwargs)
    assert calls == []


@pytest.mark.asyncio
async def test_without_a_key_nothing_is_requested(tmp_path, calls):
    with pytest.raises(ImageGenerationError, match="not set up"):
        await _tool(tmp_path, api_key=None).generate_image("A cup.", "cup.png")
    assert calls == []


@pytest.mark.asyncio
async def test_refusals_say_how_to_recover(tmp_path, calls):
    with pytest.raises(ImageGenerationError, match="safety system"):
        await _tool(tmp_path).generate_image("refuse me", "x.png")


@pytest.mark.asyncio
async def test_the_picture_budget_is_per_agent(tmp_path, calls, monkeypatch):
    monkeypatch.setattr(image_generation_tool, "MAX_IMAGES_PER_AGENT", 1)
    tool = _tool(tmp_path)
    await tool.generate_image("One.", "one.png")
    with pytest.raises(ImageGenerationError, match="limit"):
        await tool.generate_image("Two.", "two.png")
    await _tool(tmp_path).generate_image("Another agent's first.", "three.png")


@pytest.mark.asyncio
async def test_a_failing_recorder_keeps_the_picture(tmp_path, calls):
    def broken(_record):
        raise RuntimeError("billing down")

    await _tool(tmp_path, recorder=broken).generate_image("A cup.", "cup.png")
    assert (tmp_path / "cup.png").exists()


def test_cost_uses_published_token_prices():
    # 40 text tokens at $5/M plus 1,000 image tokens at $30/M.
    assert estimate_cost_usd("gpt-image-2.6-flare", USAGE) == pytest.approx(0.0302)
