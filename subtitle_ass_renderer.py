"""Advanced SubStation Alpha rendering for configurable subtitle styles."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Sequence

from subtitle_styles import SubtitleStyle, coerce_style


_POSITION_MAP = {
    "top-left": (7, 0.06, 0.10),
    "top-center": (8, 0.50, 0.10),
    "top-right": (9, 0.94, 0.10),
    "middle-left": (4, 0.06, 0.50),
    "middle-center": (5, 0.50, 0.50),
    "middle-right": (6, 0.94, 0.50),
    "bottom-left": (1, 0.06, 0.90),
    "bottom-center": (2, 0.50, 0.90),
    "bottom-right": (3, 0.94, 0.90),
}


def write_ass(
    cues: Sequence[Any],
    path: str | Path,
    info: Any,
    layout_mode: str,
    style: SubtitleStyle | dict | None = None,
) -> None:
    style = coerce_style(style, layout_mode)
    font_size = max(12, round(info.height * style.font_size_percent / 100.0))
    resolution_scale = max(0.5, info.height / 1080.0)
    outline = round(style.outline_width * resolution_scale, 2)
    shadow = round(style.shadow_depth * resolution_scale, 2)
    border_style = 3 if style.background_opacity > 0 else 1
    background = _ass_color(style.background_color, style.background_opacity)
    primary = _ass_color(style.text_color)
    active = _ass_color(style.active_word_color)
    outline_color = _ass_color(style.outline_color)
    bold = -1 if style.bold else 0
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {info.width}
PlayResY: {info.height}
ScaledBorderAndShadow: yes
WrapStyle: 0

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Caption,{style.font_family},{font_size},{primary},{active},{outline_color},{background},{bold},0,0,0,100,100,0,0,{border_style},{outline},{shadow},5,35,35,35,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    events: list[str] = []
    for cue in cues:
        if not cue.words:
            prefix = _event_prefix(cue, info, style)
            text = cue.text.upper() if style.uppercase else cue.text
            events.append(
                f"Dialogue: 0,{_timestamp(cue.start)},{_timestamp(cue.end)},Caption,,0,0,0,,"
                f"{prefix}{_escape(text)}"
            )
            continue

        for index, word in enumerate(cue.words):
            start = max(cue.start, word.start)
            next_start = cue.words[index + 1].start if index + 1 < len(cue.words) else cue.end
            end = max(start + 0.04, min(cue.end, next_start))
            # Every word highlight is a separate ASS event.  Reapplying a fade,
            # pop, or slide to each event makes the entire caption visibly blink
            # or jump as the active word changes.  Animate only the first event
            # in a cue; its successors retain the settled position and scale.
            prefix = _event_prefix(cue, info, style, animate=index == 0)
            text = _highlighted_text(cue, index, style)
            events.append(
                f"Dialogue: 0,{_timestamp(start)},{_timestamp(end)},Caption,,0,0,0,,{prefix}{text}"
            )
    Path(path).write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")


def _event_prefix(
    cue: Any, info: Any, style: SubtitleStyle, *, animate: bool = True
) -> str:
    alignment, x, y = _resolve_position(cue, info, style)
    animation = _animation_tags(style.effect, x, y, info) if animate else ""
    if style.effect == "Slide Up" and animate:
        positioning = animation
    else:
        positioning = rf"\pos({x},{y})" + animation
    return rf"{{\an{alignment}{positioning}}}"


def _resolve_position(cue: Any, info: Any, style: SubtitleStyle) -> tuple[int, int, int]:
    if style.position == "auto" and getattr(cue, "x", None) is not None:
        alignment = 5
        x = int(cue.x)
        y = int(cue.y)
    else:
        position = "bottom-center" if style.position == "auto" else style.position
        alignment, x_ratio, y_ratio = _POSITION_MAP.get(
            position, _POSITION_MAP["bottom-center"]
        )
        x = int(info.width * x_ratio)
        y = int(info.height * y_ratio)
    y += int(info.height * style.vertical_offset_percent / 100.0)
    margin_x = max(8, int(info.width * 0.02))
    margin_y = max(8, int(info.height * 0.02))
    return (
        alignment,
        max(margin_x, min(info.width - margin_x, x)),
        max(margin_y, min(info.height - margin_y, y)),
    )


def _animation_tags(effect: str, x: int, y: int, info: Any) -> str:
    if effect == "Fade":
        # The event is replaced when the active word changes, so a fade-out
        # would expose the video between word events.  Fade in only once.
        return r"\fad(120,0)"
    if effect == "Pop":
        return r"\fscx82\fscy82\t(0,140,\fscx100\fscy100)"
    if effect == "Slide Up":
        shift = max(14, int(info.height * 0.025))
        return rf"\move({x},{y + shift},{x},{y},0,170)\fad(50,0)"
    return ""


def _highlighted_text(cue: Any, active_index: int, style: SubtitleStyle) -> str:
    active = _ass_color(style.active_word_color)
    inactive = _ass_color(style.text_color)
    rendered = ""
    for index, word in enumerate(cue.words):
        color = active if index == active_index else inactive
        token = word.text.strip()
        if style.uppercase:
            token = token.upper()
        no_space_before = bool(re.match(r"^[,.;:!?%\)\]]", token)) or bool(
            re.match(r"^['’](?:s|t|re|ve|ll|d|m)\b", token, flags=re.I)
        )
        separator = "" if not rendered or no_space_before else " "
        rendered += separator + r"{\c" + color + "}" + _escape(token)
    return rendered


def _ass_color(hex_color: str, opacity: int = 100) -> str:
    red = hex_color[1:3]
    green = hex_color[3:5]
    blue = hex_color[5:7]
    alpha = round((100 - max(0, min(100, opacity))) * 255 / 100)
    return f"&H{alpha:02X}{blue}{green}{red}&"


def _timestamp(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    secs, centis = divmod(remainder, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _escape(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )
