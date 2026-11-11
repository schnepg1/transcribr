"""Validated subtitle style definitions and reusable visual presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import re
from typing import Any, Mapping


POSITION_NAMES = (
    "auto",
    "top-left",
    "top-center",
    "top-right",
    "middle-left",
    "middle-center",
    "middle-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
)
EFFECT_NAMES = ("None", "Fade", "Pop", "Slide Up")
FONT_FAMILIES = ("Arial", "Impact", "Segoe UI", "Trebuchet MS", "Georgia")
_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")


@dataclass(frozen=True)
class SubtitleStyle:
    """Resolution-independent styling consumed by both preview and renderer."""

    preset_name: str = "Clean"
    font_family: str = "Arial"
    font_size_percent: float = 4.5
    position: str = "bottom-center"
    vertical_offset_percent: float = 0.0
    text_color: str = "#FFFFFF"
    active_word_color: str = "#FFD700"
    outline_color: str = "#101010"
    background_color: str = "#000000"
    background_opacity: int = 0
    outline_width: float = 3.0
    shadow_depth: float = 1.0
    effect: str = "Fade"
    bold: bool = True
    uppercase: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> "SubtitleStyle":
        if not value:
            return get_style_preset("Clean")
        allowed = cls.__dataclass_fields__.keys()
        return validate_style(cls(**{key: value[key] for key in allowed if key in value}))


STYLE_PRESETS: dict[str, SubtitleStyle] = {
    "Clean": SubtitleStyle(),
    "Bold Pop": SubtitleStyle(
        preset_name="Bold Pop",
        font_family="Impact",
        font_size_percent=6.5,
        position="middle-center",
        text_color="#FFFFFF",
        active_word_color="#FFD700",
        outline_color="#000000",
        outline_width=5.0,
        shadow_depth=2.0,
        effect="Pop",
        bold=True,
        uppercase=True,
    ),
    "Minimal": SubtitleStyle(
        preset_name="Minimal",
        font_family="Segoe UI",
        font_size_percent=3.4,
        position="bottom-center",
        active_word_color="#65D9FF",
        outline_width=2.0,
        shadow_depth=0.0,
        effect="Fade",
        bold=False,
    ),
    "Boxed": SubtitleStyle(
        preset_name="Boxed",
        font_family="Trebuchet MS",
        font_size_percent=4.7,
        position="bottom-center",
        text_color="#FFFFFF",
        active_word_color="#FFD700",
        outline_color="#000000",
        background_color="#000000",
        background_opacity=68,
        outline_width=1.5,
        shadow_depth=0.0,
        effect="Fade",
        bold=True,
    ),
}


def get_style_preset(name: str) -> SubtitleStyle:
    """Return an independent validated preset value."""
    return replace(STYLE_PRESETS.get(name, STYLE_PRESETS["Clean"]))


def default_style_for_layout(layout_mode: str) -> SubtitleStyle:
    return get_style_preset(
        "Bold Pop" if str(layout_mode).lower().startswith("short") else "Clean"
    )


def coerce_style(
    value: SubtitleStyle | Mapping[str, Any] | None,
    layout_mode: str = "Long-form",
) -> SubtitleStyle:
    if value is None:
        return default_style_for_layout(layout_mode)
    if isinstance(value, SubtitleStyle):
        return validate_style(value)
    if isinstance(value, Mapping):
        return SubtitleStyle.from_dict(value)
    raise TypeError("Subtitle style must be a SubtitleStyle, mapping, or None.")


def validate_style(style: SubtitleStyle) -> SubtitleStyle:
    """Normalize user-controlled values into renderer-safe bounds."""
    position = style.position if style.position in POSITION_NAMES else "bottom-center"
    effect = style.effect if style.effect in EFFECT_NAMES else "None"
    font_family = _safe_font_name(style.font_family)
    return replace(
        style,
        preset_name=str(style.preset_name or "Custom")[:40],
        font_family=font_family,
        font_size_percent=_clamp_float(style.font_size_percent, 2.0, 12.0, 4.5),
        position=position,
        vertical_offset_percent=_clamp_float(
            style.vertical_offset_percent, -30.0, 30.0, 0.0
        ),
        text_color=_safe_color(style.text_color, "#FFFFFF"),
        active_word_color=_safe_color(style.active_word_color, "#FFD700"),
        outline_color=_safe_color(style.outline_color, "#101010"),
        background_color=_safe_color(style.background_color, "#000000"),
        background_opacity=_clamp_int(style.background_opacity, 0, 100, 0),
        outline_width=_clamp_float(style.outline_width, 0.0, 10.0, 3.0),
        shadow_depth=_clamp_float(style.shadow_depth, 0.0, 10.0, 1.0),
        effect=effect,
        bold=bool(style.bold),
        uppercase=bool(style.uppercase),
    )


def with_custom_value(style: SubtitleStyle, **changes: Any) -> SubtitleStyle:
    return validate_style(replace(style, preset_name="Custom", **changes))


def _safe_font_name(value: Any) -> str:
    cleaned = re.sub(r"[\r\n,]", "", str(value or "Arial")).strip()
    return (cleaned or "Arial")[:80]


def _safe_color(value: Any, fallback: str) -> str:
    rendered = str(value or "").upper()
    return rendered if _HEX_COLOR.fullmatch(rendered) else fallback


def _clamp_float(value: Any, low: float, high: float, fallback: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return fallback


def _clamp_int(value: Any, low: int, high: int, fallback: int) -> int:
    try:
        return max(low, min(high, int(float(value))))
    except (TypeError, ValueError):
        return fallback
