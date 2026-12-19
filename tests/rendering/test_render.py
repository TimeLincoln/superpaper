"""Composing the desktop image: opening the user's images, the geometry, and the three
ways of spreading images over the displays."""

from pathlib import Path

import numpy
import pyvips
import pytest
from PIL import Image

from superpaper.geometry.canvas import canvas_size, canvas_size_with_bezels
from superpaper.geometry.perspective import (
    Named,
    Perspective,
    Swivel,
    SwivelAxis,
    Tilt,
    get_backprojected_display_system,
)
from superpaper.rendering import render, source_image
from tests.conftest import TINY_DISPLAYS, from_pil, monitor, pixels, to_pil


def write_image(path, size, pixel, image_format=None, **options):
    """Save an image whose pixel at (x, y) is ``pixel(x, y)``; return its path as a string."""
    with Image.new("RGB", size) as image:
        image.putdata([pixel(x, y) for y in range(size[1]) for x in range(size[0])])
        image.save(path, image_format, **options)
    return str(path)


def test_an_image_opens_upright_and_in_rgb(tmp_path):
    # Stored landscape, top half red and bottom half blue; EXIF orientation 6 means
    # "rotate 90 degrees clockwise to view".
    exif = Image.Exif()
    exif[0x0112] = 6
    path = write_image(
        tmp_path / "rotated.jpg", (40, 20), lambda x, y: (220, 0, 0) if y < 10 else (0, 0, 220), exif=exif.tobytes()
    )
    grey = tmp_path / "grey.png"
    Image.new("L", (3, 3), 128).save(grey)

    upright = to_pil(source_image.open_source_image(path))

    assert upright.size == (20, 40)
    assert upright.getpixel((3, 20))[2] > 150  # blue on the left
    assert upright.getpixel((16, 20))[0] > 150  # red on the right
    assert (rgb := source_image.open_source_image(grey)).bands == 3
    assert rgb.format == "uchar"


def test_an_image_over_the_size_limit_is_refused_before_it_is_decoded(tmp_path, monkeypatch):
    path = write_image(tmp_path / "large.png", (4, 4), lambda x, y: (0, 0, 0))
    monkeypatch.setattr(source_image, "MAX_PIXELS", 15)
    monkeypatch.setattr(source_image, "upright_rgb", lambda image: pytest.fail("the image was decoded"))

    with pytest.raises(source_image.SourceImageError, match="too large: 4 x 4 pixels"):
        source_image.open_source_image(path)


def test_an_unusable_image_is_reported_by_its_path(tmp_path):
    not_an_image = tmp_path / "notes.png"
    not_an_image.write_bytes(b"not an image")
    truncated = tmp_path / "truncated.png"
    write_image(truncated, (64, 64), lambda x, y: (x * 37 % 256, y * 91 % 256, x * y % 256))
    truncated.write_bytes(truncated.read_bytes()[: truncated.stat().st_size // 2])

    for path, reason in [
        (tmp_path / "gone.png", "doesn't exist"),
        (not_an_image, "isn't an image Superpaper can read"),
        (truncated, "can't be read"),
    ]:
        with pytest.raises(source_image.SourceImageError, match=reason) as raised:
            source_image.open_source_image(path)
        assert str(path) in str(raised.value)


def test_working_canvas_includes_outer_bezels():
    assert canvas_size_with_bezels([(0, 0, 100, 80), (100, 10, 200, 90)], [(5, 4), (12, 8)]) == (212, 98)


def test_the_canvas_of_displays_with_a_vertical_offset_holds_them_all(display_layout):
    layout = display_layout([monitor(0, 0, 1920, 1080), monitor(1920, 200, 1280, 1024)])

    assert layout.desktop_size() == (3200, 1224)


def test_resize_to_fill_alignment():
    image = Image.new("RGB", (4, 2))
    for x in range(4):
        for y in range(2):
            image.putpixel((x, y), (x * 50, 0, 0))

    left = to_pil(render.resize_to_fill(from_pil(image), (2, 2), offset=(-1, 0)))
    right = to_pil(render.resize_to_fill(from_pil(image), (2, 2), offset=(1, 0)))

    assert left.getpixel((0, 0))[0] < right.getpixel((0, 0))[0]


def test_simple_spanning_fills_the_desktop(tmp_path, display_layout):
    source = write_image(tmp_path / "source.png", (10, 3), lambda x, y: (20 * x, 60 * y, 10 * x + y))

    image = render.simple(source, display_layout(TINY_DISPLAYS))

    assert (image.width, image.height) == (5, 3)
    assert pixels(image) == [
        (40, 0, 20),
        (60, 0, 30),
        (80, 0, 40),
        (100, 0, 50),
        (120, 0, 60),
        (40, 60, 21),
        (60, 60, 31),
        (80, 60, 41),
        (100, 60, 51),
        (120, 60, 61),
        (40, 120, 22),
        (60, 120, 32),
        (80, 120, 42),
        (100, 120, 52),
        (120, 120, 62),
    ]


def test_one_image_per_display_keeps_the_gaps_black(tmp_path, display_layout):
    red = write_image(tmp_path / "red.png", (2, 2), lambda x, y: (255, 0, 0))
    blue = write_image(tmp_path / "blue.png", (2, 2), lambda x, y: (0, 0, 255))

    image = render.multi([red, blue], display_layout(TINY_DISPLAYS))

    assert (image.width, image.height) == (5, 3)
    assert pixels(image) == [
        (255, 0, 0),
        (255, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (255, 0, 0),
        (255, 0, 0),
        (0, 0, 0),
        (0, 0, 255),
        (0, 0, 255),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 255),
        (0, 0, 255),
    ]


# Advanced spanning: two screens of different pixel density with a 6 mm bezel between
# them. The goldens in golden/ were rendered by the Pillow version of the renderer; libvips
# resamples the same way but rounds differently, so the pixels only have to be close, and
# the perspective one, which also solves a linear system with numpy's OpenBLAS, a little less so.
GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_TOLERANCE = {"offsets": (3, 0.2), "span groups": (3, 0.2), "perspective": (20, 0.6)}  # max, mean
SMALL_MONITORS = [
    monitor(0, 0, 64, 36, 120, 68, "A"),
    monitor(64, 6, 48, 27, 105, 59, "B"),
]


@pytest.mark.parametrize(
    ("case", "spangroups", "perspective", "manual_offsets"),
    [
        ("offsets", None, None, [(0, 0), (2, -3)]),
        ("span groups", [[0], [1]], None, [(0, 0), (0, 0)]),
        ("perspective", None, "desk", [(0, 0), (0, 0)]),
    ],
)
def test_advanced_spanning_golden(tmp_path, display_layout, case, spangroups, perspective, manual_offsets):
    layout = display_layout(SMALL_MONITORS, config_dir=tmp_path).with_bezels([(6.0, 0.0), (0.0, 0.0)])
    # The second screen swivels 25 degrees towards the viewer, who sits 200 px from the first.
    desk = Perspective(
        "desk",
        0,
        (0.0, 0.0, 200.0),
        (Swivel(SwivelAxis.NONE, 0.0, 0.0, 0.0), Swivel(SwivelAxis.LEFT, -25.0, 0.0, 0.0)),
        (Tilt(0.0, 0.0, 0.0),) * 2,
    )
    layout = layout.with_perspective(desk, use_perspective=True, is_default=False)
    landscape = write_image(
        tmp_path / "landscape.png", (160, 90), lambda x, y: (x * 255 // 159, y * 255 // 89, (x + y) % 256)
    )
    portrait = write_image(tmp_path / "portrait.png", (90, 160), lambda x, y: ((x * 7) % 256, (y * 3) % 256, 128))

    image = render.advanced(
        [landscape, portrait] if spangroups else [landscape],
        layout,
        manual_offsets=manual_offsets,
        spangroups=spangroups,
        perspective=layout.perspective_for(Named(perspective)) if perspective else None,
    )

    assert (image.width, image.height) == (112, 36)
    golden = numpy.asarray(Image.open(GOLDEN_DIR / f"{case.replace(' ', '-')}.png").convert("RGB"), int)
    difference = numpy.abs(numpy.asarray(to_pil(image), int) - golden)
    max_difference, mean_difference = GOLDEN_TOLERANCE[case]
    assert difference.max() <= max_difference, f"{case}: the largest pixel difference is {difference.max()}"
    assert difference.mean() <= mean_difference, f"{case}: the mean pixel difference is {difference.mean():.3f}"


def test_transforming_only_a_display_area_matches_transforming_the_whole_canvas():
    crops = [(0, 0, 160, 90), (170, 10, 330, 100), (340, 0, 500, 90)]
    desk = Perspective(
        "desk",
        1,
        (0.0, 0.0, 300.0),
        (
            Swivel(SwivelAxis.RIGHT, 25.0, 0.0, 0.0),
            Swivel(SwivelAxis.NONE, 0.0, 0.0, 0.0),
            Swivel(SwivelAxis.LEFT, -25.0, 0.0, 0.0),
        ),
        (Tilt(0.0, 0.0, 0.0),) * 3,
    )
    plane_crops, coefficients = get_backprojected_display_system(crops, desk)
    source = Image.effect_noise(canvas_size(plane_crops), 60).convert("RGB")
    canvas = canvas_size(crops)

    for coeffs, (left, top, right, bottom) in zip(coefficients, crops, strict=True):
        whole = source.transform(canvas, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)
        part = source.transform(
            (right - left, bottom - top),
            Image.Transform.PERSPECTIVE,
            render.shift_perspective(coeffs, left, top),
            Image.Resampling.BICUBIC,
        )
        difference = numpy.abs(numpy.asarray(whole.crop((left, top, right, bottom)), int) - numpy.asarray(part, int))
        assert difference.max() <= 1


def test_a_small_image_is_centered_on_its_most_common_edge_color():
    image = Image.new("RGB", (100, 60), (10, 20, 30))
    image.paste((200, 0, 0), (30, 20, 70, 40))

    result = to_pil(render.resize_to_fill(from_pil(image), (300, 200), center_small=True))

    assert result.size == (300, 200)
    assert result.getpixel((0, 0)) == (10, 20, 30)
    assert result.getpixel((150, 100)) == (200, 0, 0)
    assert result.crop((100, 70, 200, 130)).tobytes() == image.tobytes()


def test_small_images_are_scaled_up_unless_centering_is_on():
    image = from_pil(Image.new("RGB", (100, 60), (10, 20, 30)))

    scaled = to_pil(render.resize_to_fill(image, (300, 180)))
    assert scaled.size == (300, 180)
    assert scaled.getpixel((0, 0)) == (10, 20, 30)
    larger = render.resize_to_fill(image, (50, 30), center_small=True)  # larger than the display: still fills
    assert (larger.width, larger.height) == (50, 30)


def test_zoom_overrides_centering():
    pil = Image.new("RGB", (100, 60), (10, 20, 30))
    pil.paste((200, 0, 0), (30, 20, 70, 40))
    image = from_pil(pil)

    zoomed = render.resize_to_fill(image, (300, 180), zoom=2.0, center_small=True)

    assert zoomed.write_to_memory() == render.resize_to_fill(image, (300, 180), zoom=2.0).write_to_memory()


def test_a_perspective_transform_matches_pillows():
    # Smooth content: the two bicubic kernels differ slightly, which only shows on fine detail.
    source = Image.effect_noise((40, 30), 80).convert("RGB").resize((400, 300), Image.Resampling.BICUBIC)
    coeffs = (1.02, 0.03, -20.0, 0.01, 0.98, 15.0, 1e-5, 2e-5)

    expected = numpy.asarray(source.transform((380, 280), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC), int)
    actual = numpy.asarray(to_pil(render.perspective_transform(from_pil(source), (380, 280), coeffs)), int)

    difference = numpy.abs(actual - expected)
    # Pixels along the borders of the source sample partly outside it; the rest agree.
    assert difference[10:-10, 10:-10].mean() < 1.5
    assert (difference[10:-10, 10:-10] > 16).mean() < 0.01
