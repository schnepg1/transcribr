"""Reusable CustomTkinter dialog for configuring video subtitle styles."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
from tkinter import Canvas, colorchooser, filedialog, font as tkfont, messagebox
from typing import Any, Callable, Mapping

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from subtitle_styles import (
    EFFECT_NAMES,
    FONT_FAMILIES,
    STYLE_PRESETS,
    SubtitleStyle,
    default_style_for_layout,
    get_style_preset,
    with_custom_value,
)
from pause_removal import PauseAnalysis, PauseCutSettings, analyze_pause_energy, waveform_energy
from subtitle_pipeline import extract_audio, probe_video, words_from_pipeline_output


SubmitCallback = Callable[[dict], None]
PausePreviewCallback = Callable[[str], dict]

_GRID_POSITIONS = (
    ("top-left", "↖"),
    ("top-center", "↑"),
    ("top-right", "↗"),
    ("middle-left", "←"),
    ("middle-center", "•"),
    ("middle-right", "→"),
    ("bottom-left", "↙"),
    ("bottom-center", "↓"),
    ("bottom-right", "↘"),
)


class SubtitleStyleEditor(ctk.CTkToplevel):
    """Aspect-aware subtitle setup and live style preview."""

    def __init__(
        self,
        master,
        on_submit: SubmitCallback | None,
        saved_defaults: Mapping[str, Any] | None = None,
        pause_preview_callback: PausePreviewCallback | None = None,
    ):
        super().__init__(master)
        self.on_submit = on_submit
        self.pause_preview_callback = pause_preview_callback
        saved_defaults = saved_defaults if isinstance(saved_defaults, Mapping) else {}
        layout = saved_defaults.get("preset", "Long-form")
        layout = layout if layout in ("Long-form", "Short-form") else "Long-form"
        saved_style = saved_defaults.get("style")
        self.style = (
            SubtitleStyle.from_dict(saved_style)
            if isinstance(saved_style, Mapping)
            else default_style_for_layout(layout)
        )
        saved_pause_settings = saved_defaults.get("pause_removal")
        pause_settings = PauseCutSettings.from_dict(
            saved_pause_settings if isinstance(saved_pause_settings, Mapping) else None
        )
        self._preview_source: Image.Image | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._position_buttons: dict[str, ctk.CTkButton] = {}
        self._preset_buttons: dict[str, ctk.CTkButton] = {}
        self._color_buttons: dict[str, ctk.CTkButton] = {}
        self._waveform_db: np.ndarray | None = None
        self._waveform_frame_seconds = 0.02
        self._waveform_duration = 0.0
        self._waveform_analysis: PauseAnalysis | None = None
        self._preview_words: list[Any] = []
        self._preview_timestamp_quality = "waveform"
        self._pause_preview_transcript: dict[str, Any] | None = None
        self._waveform_job: str | None = None
        self._waveform_scan_id = 0

        self.video_var = ctk.StringVar(value="")
        self.output_var = ctk.StringVar(value="")
        self.layout_var = ctk.StringVar(value=layout)
        self.font_var = ctk.StringVar(value=self.style.font_family)
        self.effect_var = ctk.StringVar(value=self.style.effect)
        self.burn_var = ctk.BooleanVar(value=saved_defaults.get("burn_in", True))
        self.srt_var = ctk.BooleanVar(value=saved_defaults.get("export_srt", True))
        self.vtt_var = ctk.BooleanVar(value=saved_defaults.get("export_vtt", True))
        self.remove_pauses_var = ctk.BooleanVar(value=pause_settings.enabled)
        self.minimum_pause_seconds = pause_settings.minimum_pause_seconds
        self.pause_padding_seconds = pause_settings.keep_padding_seconds
        self.silence_threshold_db = pause_settings.silence_threshold_db

        self.title("Subtitle Style Studio")
        self.transient(master)
        self.grab_set()
        self.minsize(900, 650)
        self.resizable(True, True)
        self._set_initial_geometry(master)
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._build_header()
        self._build_body()
        self._build_footer()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", lambda _event: self._close())
        self.after(80, self._redraw_preview)

    def _set_initial_geometry(self, master) -> None:
        master.update_idletasks()
        width = min(1120, max(900, self.winfo_screenwidth() - 100))
        height = min(800, max(650, self.winfo_screenheight() - 100))
        x = master.winfo_rootx() + max(0, (master.winfo_width() - width) // 2)
        y = master.winfo_rooty() + max(0, (master.winfo_height() - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, corner_radius=0)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text="Subtitle Style Studio",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).grid(row=0, column=0, padx=20, pady=16, sticky="w")
        ctk.CTkLabel(
            header,
            text="Preview and customize before rendering",
            text_color=("gray40", "gray65"),
        ).grid(row=0, column=1, padx=20, pady=16, sticky="e")

    def _build_body(self) -> None:
        body = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=3, uniform="studio")
        body.grid_columnconfigure(1, weight=2, uniform="studio")

        self._build_preview_column(body)
        self._build_controls_column(body)

    def _build_preview_column(self, parent) -> None:
        preview_column = ctk.CTkFrame(parent, corner_radius=0)
        preview_column.grid(row=0, column=0, sticky="nsew")
        preview_column.grid_rowconfigure(1, weight=1)
        preview_column.grid_columnconfigure(0, weight=1)

        preview_heading = ctk.CTkFrame(preview_column, fg_color="transparent")
        preview_heading.grid(row=0, column=0, padx=18, pady=(16, 8), sticky="ew")
        preview_heading.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            preview_heading,
            text="VISUAL PREVIEW",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=("gray35", "gray70"),
        ).grid(row=0, column=0, sticky="w")
        self.aspect_label = ctk.CTkLabel(
            preview_heading,
            text="Preview adapts to the source video",
            font=ctk.CTkFont(size=11),
            text_color=("gray40", "gray65"),
        )
        self.aspect_label.grid(row=0, column=1, sticky="e")

        canvas_frame = ctk.CTkFrame(preview_column, fg_color="#111111", corner_radius=8)
        canvas_frame.grid(row=1, column=0, padx=18, pady=(0, 12), sticky="nsew")
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)
        self.preview_canvas = Canvas(
            canvas_frame,
            background="#111111",
            highlightthickness=0,
            borderwidth=0,
        )
        self.preview_canvas.grid(row=0, column=0, padx=2, pady=2, sticky="nsew")
        self.preview_canvas.bind("<Configure>", lambda _event: self._redraw_preview())

        waveform_panel = ctk.CTkFrame(preview_column, corner_radius=8)
        waveform_panel.grid(row=2, column=0, padx=18, pady=(0, 12), sticky="ew")
        waveform_panel.grid_columnconfigure(0, weight=1)
        waveform_header = ctk.CTkFrame(waveform_panel, fg_color="transparent")
        waveform_header.grid(row=0, column=0, padx=12, pady=(10, 2), sticky="ew")
        waveform_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            waveform_header,
            text="PAUSE-CUT PREVIEW",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=("gray35", "gray70"),
        ).grid(row=0, column=0, sticky="w")
        self.waveform_status_label = ctk.CTkLabel(
            waveform_header,
            text="Select a video to analyze its cut decisions",
            font=ctk.CTkFont(size=10),
            text_color=("gray40", "gray65"),
        )
        self.waveform_status_label.grid(row=0, column=1, sticky="e")
        self.waveform_canvas = Canvas(
            waveform_panel,
            height=105,
            background="#181A1C",
            highlightthickness=0,
            borderwidth=0,
        )
        self.waveform_canvas.grid(row=1, column=0, padx=12, pady=(4, 3), sticky="ew")
        self.waveform_canvas.bind("<Configure>", lambda _event: self._draw_waveform())
        self.waveform_legend = ctk.CTkLabel(
            waveform_panel,
            text="Red spans are the final planned cuts after speech protection.",
            font=ctk.CTkFont(size=10),
            text_color=("gray40", "gray65"),
        )
        self.waveform_legend.grid(row=2, column=0, padx=12, pady=(0, 10), sticky="w")

        source_panel = ctk.CTkFrame(preview_column, corner_radius=8)
        source_panel.grid(row=3, column=0, padx=18, pady=(0, 16), sticky="ew")
        source_panel.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            source_panel,
            text="Source video",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 5), sticky="w")
        ctk.CTkEntry(
            source_panel,
            textvariable=self.video_var,
            placeholder_text="Select a video to preview its frame and aspect ratio",
        ).grid(row=1, column=0, padx=(12, 8), pady=(0, 10), sticky="ew")
        ctk.CTkButton(
            source_panel,
            text="Browse",
            width=85,
            command=self._choose_video,
        ).grid(row=1, column=1, padx=(0, 12), pady=(0, 10))

    def _build_controls_column(self, parent) -> None:
        controls = ctk.CTkScrollableFrame(parent, corner_radius=0)
        controls.grid(row=0, column=1, sticky="nsew")
        controls.grid_columnconfigure(0, weight=1)

        self._section_label(controls, "Layout mode", 0)
        ctk.CTkSegmentedButton(
            controls,
            values=["Long-form", "Short-form"],
            variable=self.layout_var,
            command=self._on_layout_change,
        ).grid(row=1, column=0, padx=16, sticky="ew")

        self._section_label(controls, "Style preset", 2)
        preset_frame = ctk.CTkFrame(controls, fg_color="transparent")
        preset_frame.grid(row=3, column=0, padx=16, sticky="ew")
        preset_frame.grid_columnconfigure((0, 1), weight=1)
        for index, preset_name in enumerate(STYLE_PRESETS):
            button = ctk.CTkButton(
                preset_frame,
                text=preset_name,
                height=38,
                command=lambda name=preset_name: self._apply_preset(name),
            )
            button.grid(
                row=index // 2,
                column=index % 2,
                padx=(0, 5) if index % 2 == 0 else (5, 0),
                pady=5,
                sticky="ew",
            )
            self._preset_buttons[preset_name] = button

        self._section_label(controls, "Typography", 4)
        typography = ctk.CTkFrame(controls, corner_radius=8)
        typography.grid(row=5, column=0, padx=16, sticky="ew")
        typography.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(typography, text="Font family").grid(
            row=0, column=0, padx=12, pady=(10, 4), sticky="w"
        )
        ctk.CTkOptionMenu(
            typography,
            values=list(FONT_FAMILIES),
            variable=self.font_var,
            command=lambda value: self._change_style(font_family=value),
        ).grid(row=1, column=0, padx=12, sticky="ew")
        self.size_label = ctk.CTkLabel(typography, text="")
        self.size_label.grid(row=2, column=0, padx=12, pady=(10, 0), sticky="w")
        self.size_slider = ctk.CTkSlider(
            typography,
            from_=2.0,
            to=12.0,
            number_of_steps=100,
            command=self._on_size_change,
        )
        self.size_slider.grid(row=3, column=0, padx=12, pady=(4, 12), sticky="ew")

        self._section_label(controls, "Position", 6)
        position_panel = ctk.CTkFrame(controls, corner_radius=8)
        position_panel.grid(row=7, column=0, padx=16, sticky="ew")
        position_panel.grid_columnconfigure(1, weight=1)
        self.auto_position_button = ctk.CTkButton(
            position_panel,
            text="Auto: place around speaker",
            height=30,
            command=lambda: self._set_position("auto"),
        )
        self.auto_position_button.grid(
            row=0, column=0, columnspan=2, padx=12, pady=(10, 8), sticky="ew"
        )
        grid = ctk.CTkFrame(position_panel, fg_color="transparent")
        grid.grid(row=1, column=0, padx=12, pady=(0, 10), sticky="w")
        for index, (name, glyph) in enumerate(_GRID_POSITIONS):
            button = ctk.CTkButton(
                grid,
                text=glyph,
                width=32,
                height=28,
                command=lambda position=name: self._set_position(position),
            )
            button.grid(row=index // 3, column=index % 3, padx=2, pady=2)
            self._position_buttons[name] = button
        offset_frame = ctk.CTkFrame(position_panel, fg_color="transparent")
        offset_frame.grid(row=1, column=1, padx=(6, 12), pady=(0, 10), sticky="ew")
        offset_frame.grid_columnconfigure(0, weight=1)
        self.offset_label = ctk.CTkLabel(offset_frame, text="")
        self.offset_label.grid(row=0, column=0, sticky="w")
        self.offset_slider = ctk.CTkSlider(
            offset_frame,
            from_=-30,
            to=30,
            number_of_steps=60,
            command=self._on_offset_change,
        )
        self.offset_slider.grid(row=1, column=0, pady=(5, 0), sticky="ew")

        self._section_label(controls, "Colors", 8)
        color_panel = ctk.CTkFrame(controls, corner_radius=8)
        color_panel.grid(row=9, column=0, padx=16, sticky="ew")
        color_panel.grid_columnconfigure((0, 1), weight=1)
        color_fields = (
            ("text_color", "Text"),
            ("active_word_color", "Active word"),
            ("outline_color", "Outline"),
            ("background_color", "Background"),
        )
        for index, (field, label) in enumerate(color_fields):
            button = ctk.CTkButton(
                color_panel,
                text=label,
                height=34,
                command=lambda name=field: self._choose_color(name),
            )
            button.grid(
                row=index // 2,
                column=index % 2,
                padx=(10, 5) if index % 2 == 0 else (5, 10),
                pady=(10, 5) if index < 2 else (5, 10),
                sticky="ew",
            )
            self._color_buttons[field] = button

        self.opacity_label = ctk.CTkLabel(color_panel, text="")
        self.opacity_label.grid(row=2, column=0, columnspan=2, padx=10, sticky="w")
        self.opacity_slider = ctk.CTkSlider(
            color_panel,
            from_=0,
            to=100,
            number_of_steps=100,
            command=self._on_opacity_change,
        )
        self.opacity_slider.grid(
            row=3, column=0, columnspan=2, padx=10, pady=(4, 10), sticky="ew"
        )

        self._section_label(controls, "Outline and effect", 10)
        effects = ctk.CTkFrame(controls, corner_radius=8)
        effects.grid(row=11, column=0, padx=16, sticky="ew")
        effects.grid_columnconfigure(0, weight=1)
        self.outline_label = ctk.CTkLabel(effects, text="")
        self.outline_label.grid(row=0, column=0, padx=12, pady=(10, 0), sticky="w")
        self.outline_slider = ctk.CTkSlider(
            effects,
            from_=0,
            to=10,
            number_of_steps=40,
            command=self._on_outline_change,
        )
        self.outline_slider.grid(row=1, column=0, padx=12, pady=(4, 10), sticky="ew")
        ctk.CTkLabel(effects, text="Entry effect").grid(
            row=2, column=0, padx=12, sticky="w"
        )
        ctk.CTkOptionMenu(
            effects,
            values=list(EFFECT_NAMES),
            variable=self.effect_var,
            command=lambda value: self._change_style(effect=value),
        ).grid(row=3, column=0, padx=12, pady=(4, 12), sticky="ew")

        self._section_label(controls, "Pause removal", 12)
        pacing = ctk.CTkFrame(controls, corner_radius=8)
        pacing.grid(row=13, column=0, padx=16, sticky="ew")
        pacing.grid_columnconfigure(0, weight=1)
        ctk.CTkSwitch(
            pacing,
            text="Cut waveform-confirmed quiet pauses",
            variable=self.remove_pauses_var,
            command=self._on_pause_toggle,
        ).grid(row=0, column=0, padx=12, pady=(10, 2), sticky="w")
        ctk.CTkLabel(
            pacing,
            text="Automatically measures room tone; final cuts also protect timestamped speech.",
            text_color=("gray40", "gray65"),
            font=ctk.CTkFont(size=11),
        ).grid(row=1, column=0, padx=12, pady=(0, 8), sticky="w")
        self.silence_threshold_label = ctk.CTkLabel(pacing, text="")
        self.silence_threshold_label.grid(row=2, column=0, padx=12, sticky="w")
        self.silence_threshold_slider = ctk.CTkSlider(
            pacing,
            from_=-70,
            to=-10,
            number_of_steps=120,
            command=self._on_silence_threshold_change,
        )
        self.silence_threshold_slider.set(self.silence_threshold_db)
        self.silence_threshold_slider.grid(
            row=3, column=0, padx=12, pady=(4, 2), sticky="ew"
        )
        ctk.CTkLabel(
            pacing,
            text="Automatic noise detection is used first. Raise this floor for more aggressive cuts.",
            text_color=("gray40", "gray65"),
            font=ctk.CTkFont(size=10),
        ).grid(row=4, column=0, padx=12, pady=(0, 8), sticky="w")
        self.pause_minimum_label = ctk.CTkLabel(pacing, text="")
        self.pause_minimum_label.grid(row=5, column=0, padx=12, sticky="w")
        self.pause_minimum_slider = ctk.CTkSlider(
            pacing,
            from_=0.35,
            to=3.0,
            number_of_steps=53,
            command=self._on_pause_minimum_change,
        )
        self.pause_minimum_slider.set(self.minimum_pause_seconds)
        self.pause_minimum_slider.grid(
            row=6, column=0, padx=12, pady=(4, 8), sticky="ew"
        )
        self.pause_padding_label = ctk.CTkLabel(pacing, text="")
        self.pause_padding_label.grid(row=7, column=0, padx=12, sticky="w")
        self.pause_padding_slider = ctk.CTkSlider(
            pacing,
            from_=0.04,
            to=0.40,
            number_of_steps=36,
            command=self._on_pause_padding_change,
        )
        self.pause_padding_slider.set(self.pause_padding_seconds)
        self.pause_padding_slider.grid(
            row=8, column=0, padx=12, pady=(4, 12), sticky="ew"
        )
        ctk.CTkLabel(
            pacing,
            text="When cuts are found, a shortened MP4 is created even without subtitle burn-in.",
            wraplength=350,
            justify="left",
            text_color=("gray40", "gray65"),
            font=ctk.CTkFont(size=10),
        ).grid(row=9, column=0, padx=12, pady=(0, 10), sticky="w")
        self._sync_pause_labels()
        self._on_pause_toggle()

        self._section_label(controls, "Export", 14)
        export_panel = ctk.CTkFrame(controls, corner_radius=8)
        export_panel.grid(row=15, column=0, padx=16, pady=(0, 16), sticky="ew")
        checks = ctk.CTkFrame(export_panel, fg_color="transparent")
        checks.grid(row=0, column=0, padx=10, pady=10, sticky="w")
        ctk.CTkCheckBox(checks, text="Burned MP4", variable=self.burn_var).pack(
            side="left", padx=(0, 12)
        )
        ctk.CTkCheckBox(checks, text="SRT", variable=self.srt_var).pack(
            side="left", padx=(0, 12)
        )
        ctk.CTkCheckBox(checks, text="VTT", variable=self.vtt_var).pack(side="left")
        export_panel.grid_columnconfigure(0, weight=1)
        output_row = ctk.CTkFrame(export_panel, fg_color="transparent")
        output_row.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="ew")
        output_row.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(
            output_row,
            textvariable=self.output_var,
            placeholder_text="Output folder (source folder by default)",
        ).grid(row=0, column=0, padx=(0, 8), sticky="ew")
        ctk.CTkButton(
            output_row,
            text="Browse",
            width=75,
            command=self._choose_output,
        ).grid(row=0, column=1)

        self._sync_controls()

    @staticmethod
    def _section_label(parent, text: str, row: int) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=row, column=0, padx=16, pady=(17, 6), sticky="w")

    def _build_footer(self) -> None:
        footer = ctk.CTkFrame(self, corner_radius=0)
        footer.grid(row=2, column=0, sticky="ew")
        footer.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            footer,
            text="Rich styles apply to the burned video; SRT and VTT remain plain text.",
            text_color=("gray40", "gray65"),
            font=ctk.CTkFont(size=11),
        ).grid(row=0, column=0, padx=20, pady=15, sticky="w")
        ctk.CTkButton(
            footer,
            text="Cancel",
            width=95,
            fg_color="transparent",
            border_width=1,
            command=self._close,
        ).grid(row=0, column=1, padx=(8, 8), pady=13)
        self.submit_button = ctk.CTkButton(
            footer,
            text="Generate Subtitled Video",
            width=210,
            command=self._submit,
        )
        self.submit_button.grid(row=0, column=2, padx=(0, 20), pady=13)

    def _apply_preset(self, name: str) -> None:
        self.style = get_style_preset(name)
        self._sync_controls()
        self._redraw_preview()

    def _on_layout_change(self, value: str) -> None:
        self.layout_var.set(value)
        self.style = default_style_for_layout(value)
        self._sync_controls()
        self._redraw_preview()

    def _change_style(self, **changes) -> None:
        self.style = with_custom_value(self.style, **changes)
        self._sync_style_indicators()
        self._redraw_preview()

    def _on_size_change(self, value: float) -> None:
        self.style = with_custom_value(self.style, font_size_percent=float(value))
        self.size_label.configure(text=f"Size: {self.style.font_size_percent:.1f}% of frame")
        self._sync_style_indicators()
        self._redraw_preview()

    def _on_offset_change(self, value: float) -> None:
        self.style = with_custom_value(
            self.style, vertical_offset_percent=round(float(value), 1)
        )
        self.offset_label.configure(
            text=f"Vertical offset: {self.style.vertical_offset_percent:+.0f}%"
        )
        self._sync_style_indicators()
        self._redraw_preview()

    def _on_opacity_change(self, value: float) -> None:
        self.style = with_custom_value(self.style, background_opacity=round(value))
        self.opacity_label.configure(
            text=f"Background opacity: {self.style.background_opacity}%"
        )
        self._sync_style_indicators()
        self._redraw_preview()

    def _on_outline_change(self, value: float) -> None:
        self.style = with_custom_value(self.style, outline_width=round(value, 1))
        self.outline_label.configure(
            text=f"Outline: {self.style.outline_width:.1f}px at 1080p"
        )
        self._sync_style_indicators()
        self._redraw_preview()

    def _on_pause_toggle(self) -> None:
        enabled = self.remove_pauses_var.get()
        state = "normal" if enabled else "disabled"
        self.silence_threshold_slider.configure(state=state)
        self.pause_minimum_slider.configure(state=state)
        self.pause_padding_slider.configure(state=state)
        if enabled:
            video_path = self.video_var.get().strip()
            if video_path and self._waveform_db is None:
                self._scan_video_waveform(video_path)
            else:
                self._schedule_waveform_analysis()
        else:
            self._clear_waveform_preview()

    def _on_silence_threshold_change(self, value: float) -> None:
        self.silence_threshold_db = round(float(value), 1)
        self._sync_pause_labels()
        self._schedule_waveform_analysis()

    def _on_pause_minimum_change(self, value: float) -> None:
        self.minimum_pause_seconds = round(float(value), 2)
        self._sync_pause_labels()
        self._schedule_waveform_analysis()

    def _on_pause_padding_change(self, value: float) -> None:
        self.pause_padding_seconds = round(float(value), 2)
        self._sync_pause_labels()
        self._schedule_waveform_analysis()

    def _sync_pause_labels(self) -> None:
        self.silence_threshold_label.configure(
            text=f"Manual threshold floor: {self.silence_threshold_db:.1f} dB"
        )
        self.pause_minimum_label.configure(
            text=f"Minimum quiet pause: {self.minimum_pause_seconds:.2f}s"
        )
        self.pause_padding_label.configure(
            text=f"Speech padding at each cut: {self.pause_padding_seconds:.2f}s"
        )

    def _set_position(self, position: str) -> None:
        self._change_style(position=position)
        self._sync_position_buttons()

    def _choose_color(self, field: str) -> None:
        initial = getattr(self.style, field)
        chosen = colorchooser.askcolor(
            color=initial,
            parent=self,
            title=f"Choose {field.replace('_', ' ')}",
        )[1]
        if chosen:
            self._change_style(**{field: chosen.upper()})
            self._sync_color_buttons()

    def _sync_controls(self) -> None:
        self.font_var.set(self.style.font_family)
        self.effect_var.set(self.style.effect)
        self.size_slider.set(self.style.font_size_percent)
        self.offset_slider.set(self.style.vertical_offset_percent)
        self.opacity_slider.set(self.style.background_opacity)
        self.outline_slider.set(self.style.outline_width)
        self.size_label.configure(text=f"Size: {self.style.font_size_percent:.1f}% of frame")
        self.offset_label.configure(
            text=f"Vertical offset: {self.style.vertical_offset_percent:+.0f}%"
        )
        self.opacity_label.configure(
            text=f"Background opacity: {self.style.background_opacity}%"
        )
        self.outline_label.configure(
            text=f"Outline: {self.style.outline_width:.1f}px at 1080p"
        )
        self._sync_style_indicators()
        self._sync_position_buttons()
        self._sync_color_buttons()

    def _sync_style_indicators(self) -> None:
        for name, button in self._preset_buttons.items():
            active = self.style.preset_name == name
            button.configure(
                fg_color=("#3B8ED0", "#1F6AA5") if active else ("gray75", "gray28"),
                border_width=2 if active else 0,
            )

    def _sync_position_buttons(self) -> None:
        auto_active = self.style.position == "auto"
        self.auto_position_button.configure(
            fg_color=("#3B8ED0", "#1F6AA5") if auto_active else ("gray75", "gray28")
        )
        for name, button in self._position_buttons.items():
            active = self.style.position == name
            button.configure(
                fg_color=("#3B8ED0", "#1F6AA5") if active else ("gray75", "gray28")
            )

    def _sync_color_buttons(self) -> None:
        for field, button in self._color_buttons.items():
            value = getattr(self.style, field)
            button.configure(text=f"{button.cget('text').split('  ')[0]}  {value}")

    def _choose_video(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Video",
            filetypes=[
                ("Video Files", "*.mp4 *.mov *.mkv *.webm *.avi *.m4v"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        self.video_var.set(path)
        if not self.output_var.get():
            self.output_var.set(str(Path(path).parent))
        self._load_preview_frame(path)
        self._clear_waveform_preview()
        if self.remove_pauses_var.get():
            self._scan_video_waveform(path)

    def _clear_waveform_preview(self) -> None:
        """Discard waveform data, including any result from a prior video scan."""
        self._waveform_scan_id += 1
        if self._waveform_job is not None:
            self.after_cancel(self._waveform_job)
            self._waveform_job = None
        self._waveform_db = None
        self._waveform_analysis = None
        self._waveform_duration = 0.0
        self._preview_words = []
        self._preview_timestamp_quality = "waveform"
        self._pause_preview_transcript = None
        self.waveform_status_label.configure(
            text="Enable pause cutting to scan the video's waveform"
        )
        self.waveform_legend.configure(text="")
        self._draw_waveform()

    def _scan_video_waveform(self, video_path: str) -> None:
        """Extract and decode audio off the UI thread for the pause-cut preview."""
        self._waveform_scan_id += 1
        scan_id = self._waveform_scan_id
        self._waveform_db = None
        self._waveform_analysis = None
        self._waveform_duration = 0.0
        self._preview_words = []
        self._preview_timestamp_quality = "waveform"
        self._pause_preview_transcript = None
        self.waveform_status_label.configure(text="Extracting audio for cut analysis…")
        self.submit_button.configure(state="disabled")
        self._draw_waveform()

        def scan() -> None:
            try:
                with tempfile.TemporaryDirectory(prefix="ifw_waveform_preview_") as directory:
                    audio_path = Path(directory) / "preview_audio.wav"
                    extract_audio(video_path, audio_path)
                    info = probe_video(video_path)
                    frame_db, frame_seconds = waveform_energy(audio_path)
                    preview_result = None
                    if self.pause_preview_callback is not None:
                        self._queue_waveform_status(
                            scan_id, "Finding speech to protect from cuts…"
                        )
                        preview_result = self.pause_preview_callback(str(audio_path))
                    words = (
                        words_from_pipeline_output(preview_result)
                        if isinstance(preview_result, dict)
                        else []
                    )
                    timestamp_quality = (
                        str(preview_result.get("_timestamp_quality", "word"))
                        if isinstance(preview_result, dict)
                        else "waveform"
                    )
                self._queue_waveform_result(
                    scan_id,
                    frame_db,
                    frame_seconds,
                    info.duration,
                    words,
                    timestamp_quality,
                    preview_result,
                    None,
                )
            except Exception as error:
                self._queue_waveform_result(
                    scan_id, None, 0.02, 0.0, [], "waveform", None, error
                )

        threading.Thread(target=scan, daemon=True).start()

    def _queue_waveform_result(
        self,
        scan_id: int,
        frame_db: np.ndarray | None,
        frame_seconds: float,
        duration: float,
        words: list[Any],
        timestamp_quality: str,
        transcript: dict[str, Any] | None,
        error: Exception | None,
    ) -> None:
        try:
            self.after(
                0,
                lambda: self._finish_waveform_scan(
                    scan_id,
                    frame_db,
                    frame_seconds,
                    duration,
                    words,
                    timestamp_quality,
                    transcript,
                    error,
                ),
            )
        except Exception:
            # The editor can be closed while FFmpeg is still extracting audio.
            pass

    def _queue_waveform_status(self, scan_id: int, message: str) -> None:
        try:
            self.after(
                0,
                lambda: self.waveform_status_label.configure(text=message)
                if scan_id == self._waveform_scan_id and self.winfo_exists()
                else None,
            )
        except Exception:
            pass

    def _finish_waveform_scan(
        self,
        scan_id: int,
        frame_db: np.ndarray | None,
        frame_seconds: float,
        duration: float,
        words: list[Any],
        timestamp_quality: str,
        transcript: dict[str, Any] | None,
        error: Exception | None,
    ) -> None:
        if scan_id != self._waveform_scan_id or not self.winfo_exists():
            return
        if error is not None or frame_db is None:
            self.waveform_status_label.configure(text="Cut preview unavailable")
            self.waveform_legend.configure(
                text="Speech analysis did not finish; select the video again when the model is ready."
            )
            self.submit_button.configure(state="normal")
            self._draw_waveform()
            return
        self._waveform_db = frame_db
        self._waveform_frame_seconds = frame_seconds
        self._waveform_duration = duration
        self._preview_words = words
        self._preview_timestamp_quality = timestamp_quality
        self._pause_preview_transcript = transcript
        self._refresh_waveform_analysis()
        self.submit_button.configure(state="normal")

    def _schedule_waveform_analysis(self) -> None:
        if self._waveform_job is not None:
            self.after_cancel(self._waveform_job)
        self._waveform_job = self.after(180, self._refresh_waveform_analysis)

    def _refresh_waveform_analysis(self) -> None:
        self._waveform_job = None
        if self._waveform_db is None or self._waveform_duration <= 0:
            return
        settings = PauseCutSettings(
            enabled=self.remove_pauses_var.get(),
            minimum_pause_seconds=self.minimum_pause_seconds,
            keep_padding_seconds=self.pause_padding_seconds,
            silence_threshold_db=self.silence_threshold_db,
        )
        self._waveform_analysis = analyze_pause_energy(
            self._waveform_db,
            self._waveform_frame_seconds,
            self._waveform_duration,
            settings,
            words=self._preview_words,
            timestamp_quality=self._preview_timestamp_quality,
        )
        if not settings.enabled:
            status = "Pause cutting is off"
        else:
            status = (
                f"{self._waveform_analysis.removed_seconds:.1f}s will be removed "
                f"· output ~{self._waveform_analysis.output_duration:.1f}s"
            )
        self.waveform_status_label.configure(text=status)
        self.silence_threshold_label.configure(
            text=(
                f"Effective threshold: {self._waveform_analysis.energy_threshold_db:.1f} dB "
                f"(manual floor {self.silence_threshold_db:.1f} dB)"
            )
        )
        preview_kind = (
            "Red = exact planned cut after speech protection"
            if self.pause_preview_callback is not None
            else "Red = waveform-only candidate cut"
        )
        self.waveform_legend.configure(
            text=(
                f"{preview_kind}  •  Blue waveform = audio level  •  "
                f"{len(self._waveform_analysis.removal_intervals)} candidate spans"
            )
        )
        self._draw_waveform()

    def _draw_waveform(self) -> None:
        canvas = self.waveform_canvas
        canvas.delete("all")
        width = max(10, canvas.winfo_width())
        height = max(10, canvas.winfo_height())
        canvas.create_rectangle(0, 0, width, height, fill="#181A1C", outline="")
        if self._waveform_db is None or self._waveform_duration <= 0:
            canvas.create_text(
                width // 2,
                height // 2,
                text="Waveform appears here after audio analysis",
                fill="#727980",
                font=("Arial", 10),
            )
            return

        analysis = self._waveform_analysis
        low_db, high_db = -70.0, 0.0
        usable_height = max(10, height - 22)
        effective_threshold = (
            analysis.energy_threshold_db if analysis else self.silence_threshold_db
        )
        threshold_y = usable_height - (
            (effective_threshold - low_db) / (high_db - low_db) * usable_height
        )
        canvas.create_line(0, threshold_y, width, threshold_y, fill="#D5A441", dash=(3, 3))
        canvas.create_text(
            width - 4,
            max(8, threshold_y - 7),
            text=f"auto {effective_threshold:.0f} dB",
            anchor="e",
            fill="#D5A441",
            font=("Arial", 8),
        )
        values = self._waveform_db
        samples_per_pixel = max(1, int(np.ceil(len(values) / width)))
        for x in range(width):
            start = x * samples_per_pixel
            if start >= len(values):
                break
            peak = float(np.percentile(values[start : start + samples_per_pixel], 85))
            normalized = max(0.0, min(1.0, (peak - low_db) / (high_db - low_db)))
            y = usable_height - normalized * usable_height
            canvas.create_line(x, usable_height, x, y, fill="#91A4B4")
        if analysis and self.remove_pauses_var.get():
            for start, end in analysis.removal_intervals:
                x1 = max(0, min(width, start / self._waveform_duration * width))
                x2 = max(0, min(width, end / self._waveform_duration * width))
                canvas.create_rectangle(
                    x1,
                    0,
                    x2,
                    usable_height,
                    fill="#B44752",
                    outline="#D96872",
                    stipple="gray50",
                )
                if x2 - x1 >= 28:
                    canvas.create_text(
                        (x1 + x2) / 2,
                        8,
                        text="CUT",
                        fill="#F1A4AB",
                        font=("Arial", 7, "bold"),
                    )
        canvas.create_text(4, height - 5, text="0:00", anchor="sw", fill="#8B949E", font=("Arial", 8))
        canvas.create_text(
            width - 4,
            height - 5,
            text=_format_duration(self._waveform_duration),
            anchor="se",
            fill="#8B949E",
            font=("Arial", 8),
        )

    def _close(self) -> None:
        self._waveform_scan_id += 1
        if self._waveform_job is not None:
            self.after_cancel(self._waveform_job)
        self.destroy()

    def _choose_output(self) -> None:
        path = filedialog.askdirectory(parent=self, title="Select Output Folder")
        if path:
            self.output_var.set(path)

    def _load_preview_frame(self, path: str) -> None:
        self._preview_source = None
        width = height = 0
        try:
            import cv2

            capture = cv2.VideoCapture(path)
            if capture.isOpened():
                width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if frame_count > 1:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 3)
                ok, frame = capture.read()
                if ok:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self._preview_source = Image.fromarray(rgb)
            capture.release()
        except Exception:
            self._preview_source = None
        if self._preview_source is not None:
            width, height = self._preview_source.size
        if width and height:
            orientation = "Portrait" if height > width else "Landscape"
            self.aspect_label.configure(text=f"{width} × {height} · {orientation}")
        else:
            self.aspect_label.configure(text="Frame unavailable · using neutral preview")
        self._redraw_preview()

    def _redraw_preview(self) -> None:
        canvas = self.preview_canvas
        canvas.delete("all")
        width = max(10, canvas.winfo_width())
        height = max(10, canvas.winfo_height())
        canvas.create_rectangle(0, 0, width, height, fill="#111111", outline="")

        source = self._preview_source
        source_ratio = (
            source.width / source.height
            if source is not None
            else (9 / 16 if self.layout_var.get() == "Short-form" else 16 / 9)
        )
        available_width = max(10, width - 30)
        available_height = max(10, height - 30)
        if available_width / available_height > source_ratio:
            frame_height = available_height
            frame_width = int(frame_height * source_ratio)
        else:
            frame_width = available_width
            frame_height = int(frame_width / source_ratio)
        left = (width - frame_width) // 2
        top = (height - frame_height) // 2
        right = left + frame_width
        bottom = top + frame_height

        if source is not None:
            image = source.copy()
            image.thumbnail((frame_width, frame_height), Image.Resampling.LANCZOS)
            self._preview_photo = ImageTk.PhotoImage(image)
            canvas.create_image(
                left + frame_width // 2,
                top + frame_height // 2,
                image=self._preview_photo,
            )
        else:
            canvas.create_rectangle(
                left, top, right, bottom, fill="#252A31", outline="#3F3F3F"
            )
            canvas.create_text(
                left + frame_width // 2,
                top + frame_height // 3,
                text="VIDEO PREVIEW",
                fill="#69717C",
                font=("Arial", max(9, min(16, frame_width // 30)), "bold"),
            )

        canvas.create_rectangle(left, top, right, bottom, outline="#565B5E", width=1)
        self._draw_preview_caption(canvas, left, top, frame_width, frame_height)

    def _draw_preview_caption(
        self, canvas: Canvas, left: int, top: int, width: int, height: int
    ) -> None:
        style = self.style
        tokens = ["MAKE", "IT", "MEMORABLE"] if style.uppercase else ["Make", "it", "memorable"]
        active_index = 2
        font_size = max(9, round(height * style.font_size_percent / 100))
        try:
            font = tkfont.Font(
                family=style.font_family,
                size=font_size,
                weight="bold" if style.bold else "normal",
            )
        except Exception:
            font = tkfont.Font(family="Arial", size=font_size, weight="bold")
        spacing = max(3, font_size // 5)
        widths = [font.measure(token) for token in tokens]
        total_width = sum(widths) + spacing * (len(tokens) - 1)
        text_height = max(font.metrics("linespace"), font_size)
        position = "bottom-center" if style.position == "auto" else style.position
        vertical, horizontal = position.split("-", 1)
        x_ratio = {"left": 0.08, "center": 0.50, "right": 0.92}[horizontal]
        y_ratio = {"top": 0.12, "middle": 0.50, "bottom": 0.88}[vertical]
        center_x = left + width * x_ratio
        center_y = top + height * (
            y_ratio + style.vertical_offset_percent / 100.0
        )
        center_y = max(top + text_height, min(top + height - text_height, center_y))
        if horizontal == "left":
            start_x = center_x
        elif horizontal == "right":
            start_x = center_x - total_width
        else:
            start_x = center_x - total_width / 2

        padding = max(4, font_size // 3)
        if style.background_opacity > 0:
            background = _blend_hex(
                style.background_color,
                "#252A31",
                style.background_opacity / 100.0,
            )
            canvas.create_rectangle(
                start_x - padding,
                center_y - text_height / 2 - padding,
                start_x + total_width + padding,
                center_y + text_height / 2 + padding,
                fill=background,
                outline="",
            )

        outline = max(0, min(4, round(style.outline_width * height / 1080)))
        cursor = start_x
        for index, (token, token_width) in enumerate(zip(tokens, widths)):
            token_x = cursor + token_width / 2
            if outline:
                for dx, dy in (
                    (-outline, 0),
                    (outline, 0),
                    (0, -outline),
                    (0, outline),
                    (-outline, -outline),
                    (outline, outline),
                ):
                    canvas.create_text(
                        token_x + dx,
                        center_y + dy,
                        text=token,
                        font=font,
                        fill=style.outline_color,
                    )
            canvas.create_text(
                token_x,
                center_y,
                text=token,
                font=font,
                fill=(
                    style.active_word_color if index == active_index else style.text_color
                ),
            )
            cursor += token_width + spacing

        canvas.create_text(
            left + 8,
            top + 8,
            text=f"{style.effect} · {style.position}",
            anchor="nw",
            fill="#D0D4D8",
            font=("Arial", 9),
        )

    def _submit(self) -> None:
        video_path = self.video_var.get().strip()
        if not video_path:
            messagebox.showerror("Video required", "Select a source video first.", parent=self)
            return
        if not Path(video_path).is_file():
            messagebox.showerror("Video not found", video_path, parent=self)
            return
        if not any((self.burn_var.get(), self.srt_var.get(), self.vtt_var.get())):
            messagebox.showerror(
                "Export required", "Choose at least one export option.", parent=self
            )
            return
        if not self.on_submit:
            messagebox.showerror(
                "Unavailable", "The subtitle workflow is not connected.", parent=self
            )
            return
        if (
            self.remove_pauses_var.get()
            and self.pause_preview_callback
            and self._waveform_analysis is None
        ):
            messagebox.showerror(
                "Cut preview still running",
                "Wait for the exact pause-cut preview before generating the video.",
                parent=self,
            )
            return
        request = {
            "video_path": video_path,
            "output_dir": self.output_var.get().strip(),
            "preset": self.layout_var.get(),
            "style": self.style.to_dict(),
            "pause_removal": {
                "enabled": self.remove_pauses_var.get(),
                "minimum_pause_seconds": self.minimum_pause_seconds,
                "keep_padding_seconds": self.pause_padding_seconds,
                "silence_threshold_db": self.silence_threshold_db,
            },
            "burn_in": self.burn_var.get(),
            "export_srt": self.srt_var.get(),
            "export_vtt": self.vtt_var.get(),
        }
        if self._pause_preview_transcript is not None:
            request["_pause_preview_transcript"] = self._pause_preview_transcript
        self._close()
        self.on_submit(request)


def _blend_hex(foreground: str, background: str, alpha: float) -> str:
    alpha = max(0.0, min(1.0, alpha))
    foreground_rgb = tuple(int(foreground[index : index + 2], 16) for index in (1, 3, 5))
    background_rgb = tuple(int(background[index : index + 2], 16) for index in (1, 3, 5))
    blended = tuple(
        round(front * alpha + back * (1 - alpha))
        for front, back in zip(foreground_rgb, background_rgb)
    )
    return "#" + "".join(f"{channel:02X}" for channel in blended)


def _format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"
