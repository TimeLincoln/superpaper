"""Opening the user's images: upright, in RGB, refused when too large, and cached for the preview."""

import os
from collections import OrderedDict

import pyvips

MAX_PIXELS = 250_000_000
"""The largest image Superpaper opens, in pixels: about 750 MB once decoded."""

PREVIEW_MAX_PIXELS = 4_000_000
PREVIEW_CACHE_SIZE = 8
_preview_cache: OrderedDict[tuple[str, int, int], pyvips.Image] = OrderedDict()


class SourceImageError(Exception):
    """One of the user's images can't be used; the message says which and why."""


def open_source_image(path) -> pyvips.Image:
    """Open one of the user's images, upright as its EXIF orientation says, in 8-bit sRGB.

    An image over MAX_PIXELS is refused from its header, before it is decoded. The pixels
    are decoded here, so a truncated or corrupt image is refused here too.
    """
    try:
        source = _open_header(path)
    except FileNotFoundError:
        message = f"The image {path} doesn't exist."
        raise SourceImageError(message) from None
    except pyvips.Error as error:
        message = f"{path} isn't an image Superpaper can read."
        raise SourceImageError(message) from error
    except OSError as error:
        message = f"The image {path} can't be opened: {error}"
        raise SourceImageError(message) from error
    if _is_too_large(source):
        message = (
            f"The image {path} is too large: {source.width} x {source.height} pixels, more than the "
            f"{MAX_PIXELS // 1_000_000} megapixels Superpaper opens."
        )
        raise SourceImageError(message)
    try:
        return upright_rgb(source).copy_memory()
    except pyvips.Error as error:  # truncated or corrupt image data
        message = f"The image {path} can't be read: {error}"
        raise SourceImageError(message) from error


def open_preview_image(path) -> pyvips.Image:
    """Like open_source_image, but at most PREVIEW_MAX_PIXELS and remembered until the file changes.

    The caller must not modify the result. Only the UI thread calls this, so no lock.
    """
    try:
        stat = os.stat(path)
    except OSError:
        return open_source_image(path)  # raises the SourceImageError that says why
    key = (os.fspath(path), stat.st_mtime_ns, stat.st_size)
    cached = _preview_cache.get(key)
    if cached is not None:
        _preview_cache.move_to_end(key)
        return cached
    image = _downscaled(open_source_image(path))
    _preview_cache[key] = image
    while len(_preview_cache) > PREVIEW_CACHE_SIZE:
        _preview_cache.popitem(last=False)
    return image


def source_icon_image(path, size: tuple[int, int]) -> pyvips.Image | None:
    """The image at ``path`` shrunk to fit ``size`` keeping its aspect, or None if it can't be read.

    Opened on its own, not through the preview cache, so a long source list doesn't evict
    the preview's images; a JPEG is decoded at a reduced scale.
    """
    try:
        if _is_too_large(_open_header(path)):
            return None
        thumbnail = pyvips.Image.thumbnail(
            os.fspath(path), size[0], height=size[1], fail_on="truncated"
        )
        return to_rgb(thumbnail).copy_memory()
    except (OSError, pyvips.Error):
        return None


def upright_rgb(image: pyvips.Image) -> pyvips.Image:
    """``image`` turned upright as its EXIF orientation says, as 8-bit sRGB without alpha."""
    # autorot does nothing when there is no orientation tag, or it is 1.
    return to_rgb(image.autorot())


def to_rgb(image: pyvips.Image) -> pyvips.Image:
    """``image`` as 3 band, 8-bit sRGB; an alpha channel is dropped, not composited."""
    if image.interpretation == "cmyk":
        image = image.colourspace("srgb")
    elif image.hasalpha():
        image = image.extract_band(0, n=image.bands - 1)
    if image.bands == 1 or image.interpretation not in ("srgb", "rgb"):
        image = image.colourspace("srgb")
    if image.bands > 3:
        image = image.extract_band(0, n=3)
    if image.format != "uchar":
        image = image.cast("uchar")
    return image


def _open_header(path) -> pyvips.Image:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    # revalidate: libvips remembers loads by file name, and the file may have been replaced.
    return pyvips.Image.new_from_file(os.fspath(path), revalidate=True, fail_on="truncated")


def _is_too_large(source: pyvips.Image) -> bool:
    return source.width * source.height > MAX_PIXELS


def _downscaled(image: pyvips.Image) -> pyvips.Image:
    if image.width * image.height <= PREVIEW_MAX_PIXELS:
        return image
    scale = (PREVIEW_MAX_PIXELS / (image.width * image.height)) ** 0.5
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size[0] / image.width, vscale=size[1] / image.height, kernel="linear").copy_memory()
