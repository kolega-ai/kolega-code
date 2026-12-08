"""The ``generate_image`` tool: pictures from OpenAI's GPT Image models, saved into the project.

A built-in tool for hosted modes, like ``build_frontend``: the CLI and ``ask`` modes exclude it, and it is
hidden whenever no OpenAI key is configured (``AgentConfig.openai_api_key``). Each picture is reported to the
host's usage recorder (the same one that receives LLM token usage) as a record with ``kind: "image"`` and its
estimated cost, so hosts that bill can charge for it.

The picture is written through the agent's own filesystem (so it lands in a sandbox when the agent runs in
one) and, for models that can see, a small preview is returned so the agent can judge the result.

Checked live on 2026-12-07 against gpt-image-2.6-flare: ``background: transparent`` returns an RGBA PNG with
a real alpha channel, and 1536x864 (16:9) is accepted. Prices are OpenAI's published per-token rates for the
2.6 models as read on 2026-11-16: $5 per million text input tokens, $8 per million image input tokens and
$30 per million image output tokens (a medium 1024x1536 picture is about three cents).
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import logging
import os
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, List, Optional

from kolega_code.llm.models import ContentBlock, ImageBlock, TextBlock
from kolega_code.tools import ToolError

from .base_tool import BaseTool

logger = logging.getLogger(__name__)

OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODELS = {"low": "gpt-image-2.6-flare", "medium": "gpt-image-2.6-flare", "high": "gpt-image-2.6-sunburst"}
# USD per million tokens: text input, image input, image output.
PRICES = {
    "gpt-image-2.6-flare": (5.00, 8.00, 30.00),
    "gpt-image-2.6-sunburst": (5.00, 8.00, 30.00),
}
SIZES = {
    "1:1": "1024x1024",
    "3:2": "1536x1024",
    "2:3": "1024x1536",
    "16:9": "1536x864",
    "9:16": "864x1536",
}
FORMATS = {".png": "png", ".webp": "webp", ".jpg": "jpeg", ".jpeg": "jpeg"}
MEDIA_TYPES = {"png": "image/png", "webp": "image/webp", "jpeg": "image/jpeg"}
MAX_REFERENCES = 8
MAX_IMAGES_PER_AGENT = 16
TIMEOUT_SECONDS = 300.0
COMPRESSION = 82
PREVIEW_EDGE = 768
_REFUSED_CODES = {"moderation_blocked", "content_policy_violation", "image_content_policy_violation"}
_NO_QUOTA_CODES = {"insufficient_quota", "billing_hard_limit_reached"}

IMAGE_GENERATION_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "description": "What to make, following the recipe in the tool description."},
        "path": {
            "type": "string",
            "description": "Project-relative file to write, ending in .webp (preferred, also for transparent "
            "pictures), .jpg or .png, for example frontend/public/images/hero.webp.",
        },
        "aspect_ratio": {"type": "string", "enum": list(SIZES), "default": "3:2"},
        "quality": {
            "type": "string",
            "enum": ["low", "medium", "high"],
            "default": "medium",
            "description": "low for drafts, medium for most pictures, high for the hero or a close-up.",
        },
        "background": {"type": "string", "enum": ["opaque", "transparent"], "default": "opaque"},
        "reference_images": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": MAX_REFERENCES,
            "description": "Project-relative pictures to match in look (an earlier picture of the set, the "
            "user's photo or logo). Optional.",
        },
    },
    "required": ["prompt", "path"],
    "additionalProperties": False,
}


class ImageGenerationError(ToolError):
    """A picture could not be made; the message says why and what to try."""


def estimate_cost_usd(model: str, usage: dict[str, Any]) -> float:
    text_in, image_in, image_out = PRICES.get(model, PRICES["gpt-image-2.6-flare"])
    details = usage.get("input_tokens_details") or {}
    text_tokens = int(details.get("text_tokens") or 0)
    image_tokens = int(details.get("image_tokens") or 0)
    if not details:
        text_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    return round((text_tokens * text_in + image_tokens * image_in + output_tokens * image_out) / 1_000_000, 6)


def _preview(data: bytes, transparent: bool) -> tuple[str, str]:
    """A small JPEG of the picture for the agent to look at; transparent pictures sit on a checkerboard."""
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    image.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE))
    if transparent:
        image = image.convert("RGBA")
        board = Image.new("RGBA", image.size, (204, 204, 204, 255))
        cell = 16
        light = Image.new("RGBA", (cell, cell), (245, 245, 245, 255))
        for y in range(0, image.size[1], cell):
            for x in range((y // cell) % 2 * cell, image.size[0], cell * 2):
                board.paste(light, (x, y))
        board.alpha_composite(image)
        image = board
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=85)
    return base64.b64encode(out.getvalue()).decode("ascii"), "image/jpeg"


def _error_text(response: Any) -> tuple[str, str]:
    try:
        error = response.json().get("error") or {}
    except ValueError:
        error = {}
    return str(error.get("code") or ""), str(error.get("message") or response.text)[:300]


def _media_type(path: str) -> str:
    return MEDIA_TYPES.get(FORMATS.get(Path(path).suffix.lower(), "png"), "image/png")


class ImageGenerationTool(BaseTool):
    """Makes pictures for one agent, with a budget of ``MAX_IMAGES_PER_AGENT`` per agent."""

    models: dict[str, str] = DEFAULT_MODELS
    base_url: str = OPENAI_BASE_URL

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.made = 0

    @property
    def api_key(self) -> str:
        return str(getattr(self.config, "openai_api_key", None) or "").strip()

    async def generate_image(
        self,
        prompt: str,
        path: str,
        aspect_ratio: str = "3:2",
        quality: str = "medium",
        background: str = "opaque",
        reference_images: Optional[List[str]] = None,
    ) -> List[ContentBlock]:
        if not self.api_key:
            raise ImageGenerationError("Image generation is not set up (no OpenAI API key).")
        filesystem = self.filesystem
        if self.made >= MAX_IMAGES_PER_AGENT:
            raise ImageGenerationError(
                f"This session has already made {self.made} pictures, the limit. Reuse the pictures you have."
            )
        if aspect_ratio not in SIZES:
            raise ImageGenerationError(f"aspect_ratio must be one of {', '.join(SIZES)}.")
        if quality not in self.models:
            raise ImageGenerationError(f"quality must be one of {', '.join(self.models)}.")
        if background not in ("opaque", "transparent"):
            raise ImageGenerationError("background must be opaque or transparent.")
        relative = PurePosixPath(path.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ImageGenerationError("path must be a project-relative file path.")
        output_format = FORMATS.get(relative.suffix.lower())
        if output_format is None:
            raise ImageGenerationError("path must end in .png, .webp or .jpg.")
        if background == "transparent" and output_format == "jpeg":
            raise ImageGenerationError("A transparent picture must be saved as .png or .webp.")
        references = list(reference_images or [])[:MAX_REFERENCES]
        for reference in references:
            if not filesystem.is_file(reference):
                raise ImageGenerationError(f"Reference picture not found: {reference}")

        model = self.models[quality]
        size = SIZES[aspect_ratio]
        fields: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "quality": quality,
            "background": background,
            "output_format": output_format,
            "n": 1,
        }
        if output_format in ("webp", "jpeg"):
            # The API's default is lossless-sized; 82 keeps a hero sharp at a fraction of the weight.
            fields["output_compression"] = COMPRESSION
        body = await self._request(fields, references)
        try:
            data = base64.b64decode(body["data"][0]["b64_json"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ImageGenerationError("The image model sent back no picture. Try again.") from exc

        parent = str(relative.parent)
        if parent not in ("", ".") and not filesystem.exists(parent):
            filesystem.mkdir(parent, parents=True, exist_ok=True)
        filesystem.write_bytes(str(relative), data)
        self.made += 1

        usage = body.get("usage") or {}
        cost = estimate_cost_usd(model, usage)
        await self._record_usage(
            model=model,
            usage=usage,
            cost=cost,
            metadata={
                "quality": quality,
                "size": size,
                "background": background,
                "path": str(relative),
                "reference_images": len(references),
            },
        )

        width, height = size.split("x")
        summary = (
            f"Saved {relative} ({width}x{height}, {output_format}, {background} background, {quality} quality, "
            f"about ${cost:.3f}). Look at it before using it; picture {self.made} of at most "
            f"{MAX_IMAGES_PER_AGENT} this session."
        )
        blocks: List[ContentBlock] = [TextBlock(text=summary)]
        if getattr(self.caller, "supports_vision", False):
            preview, media_type = await asyncio.to_thread(_preview, data, background == "transparent")
            blocks.append(ImageBlock(image_type="base64", media_type=media_type, data=preview))
        return blocks

    async def _record_usage(self, *, model: str, usage: dict[str, Any], cost: float, metadata: dict[str, Any]) -> None:
        """Report the picture to the host's usage recorder, in the shape of an LLM usage record."""
        recorder = getattr(self.caller, "usage_recorder", None)
        if recorder is None or os.environ.get("DISABLE_USAGE_RECORDING"):
            return
        details = usage.get("input_tokens_details") or {}
        input_tokens = int(details.get("text_tokens") or 0) + int(details.get("image_tokens") or 0)
        if not details:
            input_tokens = int(usage.get("input_tokens") or 0)
        record = {
            "kind": "image",
            "user_id": getattr(self.caller, "user_id", None),
            "workspace_id": self.workspace_id,
            "thread_id": self.thread_id,
            "agent_type": getattr(self.caller, "agent_type", None) or "coder",
            "provider": "openai",
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": int(usage.get("output_tokens") or 0),
            "cache_read_input_tokens": 0,
            "cache_write_input_tokens": 0,
            "success": True,
            "error_message": None,
            "cost_usd": cost,
            "timestamp": datetime.now(timezone.utc),
            "metadata": {**metadata, "raw_usage": usage},
        }
        try:
            result = recorder.record_usage(record) if hasattr(recorder, "record_usage") else recorder(record)
            if inspect.isawaitable(result):
                await result
        except Exception:  # noqa: BLE001 - recording usage must never lose a picture already made
            logger.exception("Could not record image usage for %s", metadata.get("path"))

    async def _request(self, fields: dict[str, Any], references: List[str]) -> dict[str, Any]:
        import httpx  # imported here so the tool keeps httpx off the CLI start path

        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=TIMEOUT_SECONDS) as client:
                if references:
                    files = [
                        ("image[]", (Path(ref).name, self.filesystem.read_bytes(ref), _media_type(ref)))
                        for ref in references
                    ]
                    form = {key: str(value) for key, value in fields.items()}
                    response = await client.post("/images/edits", headers=headers, data=form, files=files)
                else:
                    response = await client.post("/images/generations", headers=headers, json=fields)
        except httpx.TimeoutException as exc:
            raise ImageGenerationError("The image model timed out. Try again, or use low quality.") from exc
        except httpx.HTTPError as exc:
            raise ImageGenerationError(f"The image model could not be reached: {exc}") from exc
        if response.status_code == 200:
            return response.json()
        code, message = _error_text(response)
        if code in _REFUSED_CODES:
            raise ImageGenerationError(
                "The image model's safety system refused this prompt. Describe the scene differently "
                "(no real people, brands or anything that could read as unsafe) and try again."
            )
        if code in _NO_QUOTA_CODES:
            raise ImageGenerationError("Image generation is out of quota. Continue without new pictures.")
        if response.status_code in (401, 403):
            raise ImageGenerationError("Image generation is not set up correctly (the API key was rejected).")
        raise ImageGenerationError(f"The image model returned {response.status_code}: {message}")
