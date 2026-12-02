"""Restoring a transcript must not decode pictures on the event loop."""

from __future__ import annotations

import base64
import io

from PIL import Image

from kolega_code.cli.tui.transcript import precompute_history_thumbnails
from kolega_code.llm.models import ImageBlock, Message, TextBlock, ToolResult
from kolega_code.utils import images as image_utils


def _png_block() -> ImageBlock:
    encoded = io.BytesIO()
    Image.new("RGB", (8, 8), (3, 4, 5)).save(encoded, format="PNG")
    return ImageBlock(
        image_type="base64", media_type="image/png", data=base64.b64encode(encoded.getvalue()).decode("ascii")
    )


def _history_with_nested_image() -> list[dict]:
    result = ToolResult(tool_use_id="c1", name="read_image", content=[_png_block()], is_error=False)
    return [Message(role="user", content=[TextBlock(text="look"), result]).to_dict()]


def test_precompute_decodes_each_picture_once_so_the_loop_side_restore_does_not(monkeypatch) -> None:
    image_utils._clear_thumbnail_cache()
    renders: list[str] = []
    original = image_utils._render_ascii_thumbnail

    def recording_render(data, media_type, width, height):
        renders.append(data)
        return original(data, media_type, width, height)

    monkeypatch.setattr(image_utils, "_render_ascii_thumbnail", recording_render)
    history = _history_with_nested_image()

    precompute_history_thumbnails(history)
    assert len(renders) == 1

    # The restore re-parses the same dicts into fresh blocks: the shared payload
    # strings already carry their hash, so this is a memo hit.
    restored = Message.from_dict(history[0])
    block = restored.content[1]
    assert isinstance(block, ToolResult)
    assert isinstance(block.content, list)
    assert isinstance(block.content[0], ImageBlock)
    assert len(block.content[0].to_markdown().splitlines()) == 20
    assert len(renders) == 1


def test_precompute_skips_history_items_that_do_not_parse() -> None:
    image_utils._clear_thumbnail_cache()
    history = [*_history_with_nested_image(), {"role": "user", "content": [{"type": "not-a-block"}]}, "junk"]

    precompute_history_thumbnails(history)

    assert len(image_utils._thumbnail_cache) == 1
