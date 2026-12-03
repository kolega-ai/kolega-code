"""Tests for the ASCII-art thumbnail renderer and ``ImageBlock.to_markdown``."""

import base64
import io

from PIL import Image, JpegImagePlugin

from kolega_code.llm.models import ImageBlock
from kolega_code.utils.images import _ASCII_RAMP, ascii_thumbnail_from_base64


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_ascii_thumbnail_dimensions() -> None:
    img = Image.new("RGB", (200, 100), (123, 45, 6))
    md = ascii_thumbnail_from_base64(_png_b64(img), "image/png", width=10, height=4)

    lines = md.split("\n")
    assert len(lines) == 4
    for line in lines:
        assert len(line) == 10


def test_ascii_thumbnail_brightness_mapping() -> None:
    # 2x2 image: black pixel (0,0), white pixel (1,0), and two mid-gray pixels.
    img = Image.new("L", (2, 2))
    img.putpixel((0, 0), 0)  # black  -> darkest char (space)
    img.putpixel((1, 0), 255)  # white  -> brightest char (@)
    img.putpixel((0, 1), 128)
    img.putpixel((1, 1), 64)

    md = ascii_thumbnail_from_base64(_png_b64(img), "image/png", width=2, height=2)
    lines = md.split("\n")

    assert lines[0][0] == _ASCII_RAMP[0]  # black -> space
    assert lines[0][1] == _ASCII_RAMP[-1]  # white -> @
    # Brightness monotonically increases along the ramp.
    assert _ASCII_RAMP.index(lines[1][0]) > _ASCII_RAMP.index(lines[1][1])


def test_ascii_thumbnail_invalid_data_returns_placeholder() -> None:
    result = ascii_thumbnail_from_base64("!!!not-base64!!!", "image/png")
    assert "image/png" in result
    assert "could not render" in result


def test_ascii_thumbnail_corrupt_png_returns_placeholder() -> None:
    # Valid base64 but not a real image — Pillow should fail to identify it.
    bad = base64.b64encode(b"\x00\x01\x02not-an-image").decode("ascii")
    result = ascii_thumbnail_from_base64(bad, "image/png")
    assert "image/png" in result
    assert "could not render" in result


def test_ascii_thumbnail_default_size() -> None:
    img = Image.new("RGB", (800, 600), (200, 200, 200))
    md = ascii_thumbnail_from_base64(_png_b64(img), "image/png")

    lines = md.split("\n")
    assert len(lines) == 20
    for line in lines:
        assert len(line) == 40


def test_imageblock_to_markdown_returns_ascii_for_base64() -> None:
    img = Image.new("L", (40, 20), 255)  # pure white
    block = ImageBlock(image_type="base64", media_type="image/png", data=_png_b64(img))

    md = block.to_markdown()

    assert "data:" not in md
    assert ";base64," not in md
    assert md.count("\n") == 19  # 20 rows
    # A pure-white solid image should render as the brightest ramp char.
    assert set(md.replace("\n", "")) == {_ASCII_RAMP[-1]}


def test_imageblock_to_markdown_url_image() -> None:
    block = ImageBlock(image_type="url", media_type="image/jpeg", data="https://example.com/shot.jpg")

    assert block.to_markdown() == "[Image URL — image/jpeg]"


def test_imageblock_to_markdown_preserves_provider_data() -> None:
    """``to_markdown`` is display-only; the raw base64 is still on ``.data``."""
    img = Image.new("L", (4, 4), 50)
    data = _png_b64(img)
    block = ImageBlock(image_type="base64", media_type="image/png", data=data)

    assert block.data == data  # untouched
    assert base64.b64decode(block.data) == base64.b64decode(data)


def test_ascii_thumbnail_is_memoized_per_payload_and_size(monkeypatch) -> None:
    """A restore re-parses history into fresh blocks; the picture must not be decoded again for each."""
    import kolega_code.utils.images as images_mod

    images_mod._clear_thumbnail_cache()
    renders: list[int] = []
    original = images_mod._render_ascii_thumbnail
    monkeypatch.setattr(images_mod, "_render_ascii_thumbnail", lambda *args: (renders.append(1), original(*args))[1])
    data = _png_b64(Image.new("RGB", (64, 48), (10, 200, 10)))

    first = ascii_thumbnail_from_base64(data, "image/png")
    again = ascii_thumbnail_from_base64(str(data), "image/png")
    other_size = ascii_thumbnail_from_base64(data, "image/png", width=10, height=5)

    assert again == first
    assert len(other_size.splitlines()) == 5
    assert len(renders) == 2
    assert images_mod._thumbnail_cache and all(isinstance(key[3], int) for key in images_mod._thumbnail_cache)
    assert not any(value is data for value in images_mod._thumbnail_cache.values())


def test_ascii_thumbnail_memo_is_bounded(monkeypatch) -> None:
    import kolega_code.utils.images as images_mod

    images_mod._clear_thumbnail_cache()
    monkeypatch.setattr(images_mod, "_THUMBNAIL_CACHE_MAX_ENTRIES", 1)
    first = _png_b64(Image.new("L", (4, 4), 1))
    second = _png_b64(Image.new("L", (4, 4), 2))

    ascii_thumbnail_from_base64(first, "image/png")
    ascii_thumbnail_from_base64(second, "image/png")

    assert len(images_mod._thumbnail_cache) == 1


def test_ascii_thumbnail_skips_decoding_beyond_the_pixel_cap(monkeypatch) -> None:
    """Pillow only warns between ~90 MP and ~179 MP, then decodes gigabytes; a preview never needs that."""
    import kolega_code.utils.images as images_mod

    images_mod._clear_thumbnail_cache()
    monkeypatch.setattr(images_mod, "_IMAGE_RESIZE_MAX_PIXELS", 16)

    def must_not_decode(*args: object, **kwargs: object) -> None:
        raise AssertionError("an over-cap image must be rejected from its header alone")

    monkeypatch.setattr(Image.Image, "convert", must_not_decode)

    result = ascii_thumbnail_from_base64(_png_b64(Image.new("RGB", (8, 8))), "image/png")

    assert "8x8" in result
    assert "too large to preview" in result


def test_ascii_thumbnail_decodes_jpeg_at_reduced_scale(monkeypatch) -> None:
    import kolega_code.utils.images as images_mod

    images_mod._clear_thumbnail_cache()
    half_black_half_white = Image.new("L", (1_600, 1_200), 0)
    half_black_half_white.paste(255, (800, 0, 1_600, 1_200))
    encoded = io.BytesIO()
    half_black_half_white.save(encoded, format="JPEG")
    decoded_sizes: list[tuple[int, int]] = []
    original_draft = JpegImagePlugin.JpegImageFile.draft

    def recording_draft(self, mode, size):
        decoded_sizes.append(self.size)
        return original_draft(self, mode, size)

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", recording_draft)

    lines = ascii_thumbnail_from_base64(base64.b64encode(encoded.getvalue()).decode("ascii"), "image/jpeg").split("\n")

    assert decoded_sizes and decoded_sizes[0] == (1_600, 1_200)
    assert len(lines) == 20
    assert lines[0][0] == _ASCII_RAMP[0]
    assert lines[0][-1] in _ASCII_RAMP[-2:]
