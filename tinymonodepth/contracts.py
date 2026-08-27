from __future__ import annotations

from dataclasses import dataclass

DEFAULT_HEIGHT = 352
DEFAULT_WIDTH = 640
DEFAULT_OPSET = 11
DEFAULT_DOCKER_IMAGE = "registry.d-robotics.cc/deliver/hub.hobot.cc/aitools/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8"
DEFAULT_SCALE_VALUE = 1.0 / 255.0
DEFAULT_INPUT_SPACE_AND_RANGE = "bt601_video"
LOG_DEPTH_MIN = -4.0
LOG_DEPTH_MAX = 5.0


@dataclass(frozen=True)
class ImageShape:
    height: int = DEFAULT_HEIGHT
    width: int = DEFAULT_WIDTH

    def as_nchw(self) -> list[int]:
        return [1, 3, self.height, self.width]

    def as_hw(self) -> list[int]:
        return [self.height, self.width]


DEFAULT_IMAGE_SHAPE = ImageShape()


def parse_imgsz(values: list[int] | tuple[int, ...]) -> ImageShape:
    if len(values) == 1:
        height = width = int(values[0])
    elif len(values) == 2:
        height, width = (int(x) for x in values)
    else:
        raise ValueError("--imgsz expects one value or two values: height width")
    if height < 32 or width < 32:
        raise ValueError(f"image size must be at least 32x32, got {height}x{width}")
    if height % 32 or width % 32:
        raise ValueError(f"image size must be divisible by 32, got {height}x{width}")
    return ImageShape(height, width)
