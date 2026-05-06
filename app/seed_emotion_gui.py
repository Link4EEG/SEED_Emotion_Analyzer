"""SEED Emotion Analyzer — Flet 기반 데스크탑 GUI (2차 개선판).

Material Design 3 스타일, 다크/라이트 토글, 단계별 진행률, 결과 차트
미리보기, 마커 자동 탐지, 결과 폴더 열기, 키보드 단축키 지원.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import flet as ft
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from offline_csv_analyzer import (  # noqa: E402
    CNNLSTM, EMOTIONS, read_bp_csv, read_markers, run_inference,
    render_plot, write_summary,
)

APP_DIR = Path(__file__).parent
DEFAULT_CKPT_ORIG = APP_DIR / "checkpoints" / "cnn_lstm_original.pt"
DEFAULT_CKPT_LOSO = APP_DIR / "checkpoints" / "cnn_lstm_loso_subj15.pt"
DEFAULT_OUT_DIR = APP_DIR.parent / "results"

LABEL_COLOR = {
    "negative": "#E53935",
    "neutral":  "#757575",
    "positive": "#43A047",
}


# =============================================================================
# 유틸
# =============================================================================
def fmt_time(sec: float) -> str:
    s = int(sec)
    return f"{s // 60:d}:{s % 60:02d}"


def open_in_finder(path: str) -> None:
    """결과 폴더를 OS 파일 매니저로 열기."""
    p = Path(path)
    if not p.exists():
        return
    sysname = platform.system()
    if sysname == "Darwin":
        subprocess.Popen(["open", str(p)])
    elif sysname == "Windows":
        subprocess.Popen(["explorer", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


def auto_detect_marker(csv_path: str) -> str:
    """bp.csv와 같은 폴더에서 _intervalMarker.csv 자동 탐지."""
    p = Path(csv_path)
    base = p.name
    if base.endswith(".bp.csv"):
        candidate = p.parent / (base[:-7] + "_intervalMarker.csv")
        if candidate.exists():
            return str(candidate)
    # 일반 패턴
    stem = p.stem
    if stem.endswith(".bp"):
        stem = stem[:-3]
    candidate = p.parent / f"{stem}_intervalMarker.csv"
    if candidate.exists():
        return str(candidate)
    return ""


# =============================================================================
# Flet App
# =============================================================================
def main(page: ft.Page) -> None:
    page.title = "SEED Emotion Analyzer"
    page.window.width = 1200
    page.window.height = 820
    page.window.min_width = 980
    page.window.min_height = 660
    page.padding = 0
    page.theme_mode = ft.ThemeMode.LIGHT
    page.theme = ft.Theme(
        color_scheme_seed=ft.Colors.INDIGO,
        use_material3=True,
        font_family="Inter",
    )
    page.dark_theme = ft.Theme(
        color_scheme_seed=ft.Colors.INDIGO,
        use_material3=True,
    )

    # ----------------------------------------------------------------- state
    state = {
        "csv_path": "",
        "marker_path": "",
        "checkpoint": str(DEFAULT_CKPT_LOSO if DEFAULT_CKPT_LOSO.exists() else DEFAULT_CKPT_ORIG),
        "out_dir": str(DEFAULT_OUT_DIR),
        "running": False,
        "last_csv_out": "",
        "last_png_out": "",
        "last_txt_out": "",
        "last_result": None,  # type: Optional[pd.DataFrame]
    }

    # ----------------------------------------------------------------- widgets
    csv_field = ft.TextField(
        label="EEG CSV 파일 (.bp.csv)", value="", read_only=True,
        prefix_icon=ft.Icons.INSERT_DRIVE_FILE_OUTLINED,
        hint_text="우측 ‘선택’ 버튼 또는 Cmd+O", expand=True, dense=True,
    )
    marker_field = ft.TextField(
        label="Marker CSV (선택)", value="", read_only=True,
        prefix_icon=ft.Icons.LABEL_OUTLINE,
        hint_text="bp.csv 옆의 _intervalMarker.csv 자동 탐지",
        expand=True, dense=True,
    )
    ckpt_field = ft.TextField(
        label="모델 체크포인트 (.pt)", value=state["checkpoint"], read_only=True,
        prefix_icon=ft.Icons.PSYCHOLOGY_OUTLINED, expand=True, dense=True,
    )
    out_field = ft.TextField(
        label="결과 저장 폴더", value=state["out_dir"], read_only=True,
        prefix_icon=ft.Icons.FOLDER_OPEN_OUTLINED, expand=True, dense=True,
    )

    self_norm_switch = ft.Switch(
        label="자가 정규화 (cross-device 도메인 적응)", value=True,
        active_color=ft.Colors.INDIGO,
    )
    seq_len_field = ft.TextField(
        label="Sequence length (sec)", value="10", width=180,
        keyboard_type=ft.KeyboardType.NUMBER, dense=True,
    )
    fs_field = ft.TextField(
        label="Sampling rate (Hz)", value="128", width=180,
        keyboard_type=ft.KeyboardType.NUMBER, dense=True,
    )

    # 모델 프리셋 라디오
    preset_radio = ft.RadioGroup(
        value="loso" if DEFAULT_CKPT_LOSO.exists() else "orig",
        content=ft.Row([
            ft.Radio(value="loso", label="LOSO 모델 (정직한 일반화 ~65%)"),
            ft.Radio(value="orig", label="원본 모델 (random split, 누수)"),
            ft.Radio(value="custom", label="사용자 지정"),
        ], spacing=10),
    )

    def on_preset_change(_e=None) -> None:
        v = preset_radio.value
        if v == "loso" and DEFAULT_CKPT_LOSO.exists():
            state["checkpoint"] = str(DEFAULT_CKPT_LOSO)
            ckpt_field.value = state["checkpoint"]
            ckpt_btn.disabled = True
        elif v == "orig" and DEFAULT_CKPT_ORIG.exists():
            state["checkpoint"] = str(DEFAULT_CKPT_ORIG)
            ckpt_field.value = state["checkpoint"]
            ckpt_btn.disabled = True
        else:
            ckpt_btn.disabled = False
        page.update()

    preset_radio.on_change = on_preset_change

    # 진행률
    progress_bar = ft.ProgressBar(value=0, bar_height=6, color=ft.Colors.INDIGO,
                                   bgcolor=ft.Colors.INDIGO_50)
    progress_text = ft.Text("대기 중", size=12, color=ft.Colors.GREY_700)
    step_chip = ft.Container(
        content=ft.Text("Step 0 / 5", size=11, color=ft.Colors.WHITE),
        bgcolor=ft.Colors.INDIGO,
        padding=ft.padding.symmetric(horizontal=10, vertical=4),
        border_radius=12,
        visible=False,
    )

    log_view = ft.ListView(expand=True, spacing=2, padding=10, auto_scroll=True)

    # 라벨 분포 chip
    label_chips_row = ft.Row(spacing=10, wrap=True)

    # 결과 테이블
    result_table = ft.DataTable(
        columns=[
            ft.DataColumn(ft.Text("Time", weight=ft.FontWeight.W_500)),
            ft.DataColumn(ft.Text("Label", weight=ft.FontWeight.W_500)),
            ft.DataColumn(ft.Text("Neg", weight=ft.FontWeight.W_500), numeric=True),
            ft.DataColumn(ft.Text("Neu", weight=ft.FontWeight.W_500), numeric=True),
            ft.DataColumn(ft.Text("Pos", weight=ft.FontWeight.W_500), numeric=True),
        ],
        rows=[], heading_row_height=36, data_row_min_height=32,
    )

    # 결과 PNG 미리보기
    result_image = ft.Image(
        src="", fit=ft.ImageFit.CONTAIN, height=280,
        border_radius=12,
    )
    result_image_holder = ft.Container(
        content=ft.Column([
            ft.Icon(ft.Icons.IMAGE_OUTLINED, size=48, color=ft.Colors.GREY_400),
            ft.Text("분석 후 시계열 그래프가 여기 표시됩니다",
                    size=12, color=ft.Colors.GREY_600),
        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER, spacing=4),
        height=280,
        bgcolor=ft.Colors.GREY_100,
        border_radius=12,
        alignment=ft.alignment.center,
    )

    # 분포 막대 (간이 차트, BarChart 위젯)
    dist_chart = ft.BarChart(
        bar_groups=[],
        border=ft.border.all(1, ft.Colors.GREY_300),
        left_axis=ft.ChartAxis(labels_size=30, title=ft.Text("%"),
                               title_size=14),
        bottom_axis=ft.ChartAxis(
            labels=[
                ft.ChartAxisLabel(value=0, label=ft.Text("Negative")),
                ft.ChartAxisLabel(value=1, label=ft.Text("Neutral")),
                ft.ChartAxisLabel(value=2, label=ft.Text("Positive")),
            ],
            labels_size=30,
        ),
        horizontal_grid_lines=ft.ChartGridLines(
            color=ft.Colors.GREY_300, width=1, dash_pattern=[3, 3]),
        tooltip_bgcolor=ft.Colors.with_opacity(0.6, ft.Colors.BLUE_GREY),
        max_y=100, min_y=0, expand=True,
    )

    # ---------------------------------------------- file pickers
    def on_csv_picked(e: ft.FilePickerResultEvent) -> None:
        if e.files:
            path = e.files[0].path
            state["csv_path"] = path
            csv_field.value = path
            log_msg(f"CSV 선택: {os.path.basename(path)}", "info")
            # 자동 마커 탐지
            auto_marker = auto_detect_marker(path)
            if auto_marker:
                state["marker_path"] = auto_marker
                marker_field.value = auto_marker
                log_msg(f"마커 자동 탐지 ✓: {os.path.basename(auto_marker)}", "ok")
            page.update()

    def on_marker_picked(e: ft.FilePickerResultEvent) -> None:
        if e.files:
            state["marker_path"] = e.files[0].path
            marker_field.value = e.files[0].path
            log_msg(f"마커 선택: {os.path.basename(e.files[0].path)}")
            page.update()

    def on_ckpt_picked(e: ft.FilePickerResultEvent) -> None:
        if e.files:
            state["checkpoint"] = e.files[0].path
            ckpt_field.value = e.files[0].path
            preset_radio.value = "custom"
            log_msg(f"모델 선택: {os.path.basename(e.files[0].path)}")
            page.update()

    def on_outdir_picked(e: ft.FilePickerResultEvent) -> None:
        if e.path:
            state["out_dir"] = e.path
            out_field.value = e.path
            page.update()

    csv_picker = ft.FilePicker(on_result=on_csv_picked)
    marker_picker = ft.FilePicker(on_result=on_marker_picked)
    ckpt_picker = ft.FilePicker(on_result=on_ckpt_picked)
    outdir_picker = ft.FilePicker(on_result=on_outdir_picked)
    page.overlay.extend([csv_picker, marker_picker, ckpt_picker, outdir_picker])

    # ---------------------------------------------- log
    def log_msg(text: str, level: str = "info") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        color = {
            "info": ft.Colors.ON_SURFACE,
            "warn": ft.Colors.AMBER_900,
            "err": ft.Colors.RED_700,
            "ok": ft.Colors.GREEN_700,
            "step": ft.Colors.INDIGO_700,
        }.get(level, ft.Colors.ON_SURFACE)
        icon = {"info": "  ", "warn": "⚠️ ", "err": "❌", "ok": "✓ ", "step": "▶ "}.get(level, "  ")
        log_view.controls.append(
            ft.Text(f"[{ts}] {icon}{text}", size=12, color=color,
                    selectable=True, font_family="ui-monospace, Menlo, Consolas")
        )
        if len(log_view.controls) > 300:
            log_view.controls.pop(0)

    def set_progress(value: float, msg: str, step: int, total_steps: int = 5) -> None:
        progress_bar.value = value
        progress_text.value = msg
        step_chip.content = ft.Text(f"Step {step} / {total_steps}",
                                    size=11, color=ft.Colors.WHITE)
        step_chip.visible = True
        page.update()

    # ---------------------------------------------- run
    def run_analysis(_e=None) -> None:
        if state["running"]:
            return
        if not state["csv_path"]:
            show_snack("CSV 파일을 먼저 선택하세요", error=True)
            return
        if not state["checkpoint"] or not os.path.exists(state["checkpoint"]):
            show_snack("모델 체크포인트가 없습니다", error=True)
            return
        try:
            seq_len = int(seq_len_field.value)
            fs = int(fs_field.value)
        except ValueError:
            show_snack("Sequence length / Sampling rate 가 숫자가 아닙니다", error=True)
            return

        state["running"] = True
        run_btn.disabled = True
        cancel_btn.visible = True
        open_btn.disabled = True
        log_view.controls.clear()
        log_msg("분석 시작", "step")
        set_progress(0.05, "초기화 중…", 1)

        def worker() -> None:
            try:
                set_progress(0.10, "체크포인트 로드 중…", 2)
                log_msg(f"체크포인트: {os.path.basename(state['checkpoint'])}")
                ckpt = torch.load(state["checkpoint"], map_location="cpu",
                                  weights_only=False)
                model = CNNLSTM()
                model.load_state_dict(ckpt["model_state"])
                norm_mean = np.asarray(ckpt["norm_mean"], dtype=np.float32)
                norm_std = np.asarray(ckpt["norm_std"], dtype=np.float32)
                log_msg(f"학습 시 val_acc = {ckpt.get('val_acc', 0.0):.4f}", "ok")

                set_progress(0.30, "EEG CSV 읽는 중…", 3)
                eeg_df, _t0 = read_bp_csv(state["csv_path"])
                log_msg(f"{len(eeg_df)} 샘플 × 32 채널 로드", "ok")
                markers = read_markers(state["marker_path"]) if state["marker_path"] else []
                log_msg(f"마커 {len(markers)}개 로드")

                set_progress(0.50, "DE 특징 + 슬라이딩 추론 중…", 4)
                result = run_inference(
                    eeg_df, fs, model, norm_mean, norm_std,
                    seq_len=seq_len, self_normalize=self_norm_switch.value,
                )
                log_msg(f"{len(result)}행 추론 완료", "ok")

                set_progress(0.80, "결과 저장 중…", 5)
                Path(state["out_dir"]).mkdir(parents=True, exist_ok=True)
                ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                csv_out = os.path.join(state["out_dir"], f"emotion_result_{ts_str}.csv")
                png_out = os.path.join(state["out_dir"], f"emotion_result_{ts_str}.png")
                txt_out = os.path.join(state["out_dir"], f"summary_{ts_str}.txt")
                result.to_csv(csv_out, index=False)
                render_plot(result, markers, png_out)
                write_summary(result, markers, txt_out)
                state.update({
                    "last_csv_out": csv_out,
                    "last_png_out": png_out,
                    "last_txt_out": txt_out,
                    "last_result": result,
                })
                log_msg(f"저장 완료: {os.path.basename(csv_out)}", "ok")

                set_progress(1.0, f"완료 — {len(result)} 행", 5)
                update_preview(result, png_out)
                open_btn.disabled = False
                show_snack(f"분석 완료 ✓  ({len(result)} 행)", error=False)

            except Exception as exc:                                # noqa: BLE001
                log_msg(f"에러: {exc}", "err")
                log_msg(traceback.format_exc().splitlines()[-1], "err")
                progress_text.value = "오류 발생"
                progress_bar.value = 0
                show_snack(f"분석 실패: {exc}", error=True)
            finally:
                state["running"] = False
                run_btn.disabled = False
                cancel_btn.visible = False
                page.update()

        threading.Thread(target=worker, daemon=True).start()

    def cancel_analysis(_e=None) -> None:
        # 노트: torch 연산은 인터럽트가 어려움. 안내만 표시.
        if not state["running"]:
            return
        log_msg("취소 요청 — 진행 중인 모델 추론은 중단할 수 없습니다. "
                "다음 단계 시작 전 종료됩니다.", "warn")

    def show_snack(msg: str, error: bool = False) -> None:
        page.snack_bar = ft.SnackBar(
            content=ft.Row([
                ft.Icon(ft.Icons.ERROR_OUTLINE if error else ft.Icons.CHECK_CIRCLE_OUTLINE,
                        color=ft.Colors.WHITE),
                ft.Text(msg, color=ft.Colors.WHITE),
            ], spacing=10),
            bgcolor=ft.Colors.RED_700 if error else ft.Colors.GREEN_700,
            duration=2500,
        )
        page.snack_bar.open = True
        page.update()

    # ---------------------------------------------- preview
    def update_preview(result: pd.DataFrame, png_path: str) -> None:
        # 라벨 chip
        counts = result["label"].value_counts()
        n = len(result)
        label_chips_row.controls.clear()
        for k in EMOTIONS:
            c = int(counts.get(k, 0))
            pct = 100.0 * c / max(n, 1)
            label_chips_row.controls.append(
                ft.Container(
                    content=ft.Row([
                        ft.Icon(ft.Icons.CIRCLE, size=10, color=LABEL_COLOR[k]),
                        ft.Text(f"{k}", size=12, weight=ft.FontWeight.W_500),
                        ft.Text(f"{c} sec", size=12),
                        ft.Text(f"({pct:.1f}%)", size=12, color=ft.Colors.GREY_700),
                    ], spacing=6),
                    padding=ft.padding.symmetric(horizontal=12, vertical=6),
                    bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
                    border_radius=20,
                )
            )

        # 분포 막대 차트
        dist_chart.bar_groups = []
        for i, k in enumerate(EMOTIONS):
            pct = 100.0 * int(counts.get(k, 0)) / max(n, 1)
            dist_chart.bar_groups.append(
                ft.BarChartGroup(
                    x=i, bar_rods=[
                        ft.BarChartRod(
                            from_y=0, to_y=pct, width=44,
                            color=LABEL_COLOR[k],
                            tooltip=f"{k}: {pct:.1f}%",
                            border_radius=6,
                        )
                    ],
                )
            )

        # 테이블 (상위 12행)
        result_table.rows.clear()
        for _, r in result.head(12).iterrows():
            color = LABEL_COLOR.get(r["label"], "#999999")
            result_table.rows.append(
                ft.DataRow(cells=[
                    ft.DataCell(ft.Text(fmt_time(r["time_s"]))),
                    ft.DataCell(ft.Container(
                        content=ft.Text(r["label"], size=11,
                                        color=ft.Colors.WHITE,
                                        weight=ft.FontWeight.W_500),
                        bgcolor=color,
                        padding=ft.padding.symmetric(horizontal=8, vertical=2),
                        border_radius=10)),
                    ft.DataCell(ft.Text(f"{r['prob_negative']:.2f}")),
                    ft.DataCell(ft.Text(f"{r['prob_neutral']:.2f}")),
                    ft.DataCell(ft.Text(f"{r['prob_positive']:.2f}")),
                ])
            )

        # PNG 미리보기
        if png_path and os.path.exists(png_path):
            result_image.src = png_path
            result_image_holder.content = result_image
            result_image_holder.bgcolor = None
        page.update()

    # ---------------------------------------------- top bar
    def toggle_theme(_e=None) -> None:
        page.theme_mode = (ft.ThemeMode.DARK
                           if page.theme_mode == ft.ThemeMode.LIGHT
                           else ft.ThemeMode.LIGHT)
        theme_btn.icon = (ft.Icons.LIGHT_MODE_OUTLINED
                          if page.theme_mode == ft.ThemeMode.DARK
                          else ft.Icons.DARK_MODE_OUTLINED)
        page.update()

    theme_btn = ft.IconButton(
        icon=ft.Icons.DARK_MODE_OUTLINED,
        tooltip="라이트/다크 모드 전환",
        on_click=toggle_theme,
    )

    open_results_in_finder = lambda _: open_in_finder(state["out_dir"])  # noqa: E731

    open_btn = ft.OutlinedButton(
        text="결과 폴더 열기", icon=ft.Icons.FOLDER_OPEN,
        on_click=open_results_in_finder, disabled=True,
    )

    header = ft.Container(
        content=ft.Row([
            ft.Container(
                content=ft.Icon(ft.Icons.PSYCHOLOGY, size=28, color=ft.Colors.WHITE),
                bgcolor=ft.Colors.INDIGO,
                width=48, height=48, border_radius=14,
                alignment=ft.alignment.center,
            ),
            ft.Column([
                ft.Text("SEED Emotion Analyzer", size=22, weight=ft.FontWeight.BOLD),
                ft.Row([
                    ft.Text("EEG CSV → 초단위 감정 분류",
                            size=12, color=ft.Colors.GREY_700),
                    ft.Container(
                        content=ft.Text("v2.0", size=10, color=ft.Colors.WHITE,
                                        weight=ft.FontWeight.W_600),
                        bgcolor=ft.Colors.INDIGO_400,
                        padding=ft.padding.symmetric(horizontal=6, vertical=1),
                        border_radius=6,
                    ),
                ], spacing=8),
            ], spacing=2),
            ft.Container(expand=True),
            theme_btn,
        ], spacing=14, vertical_alignment=ft.CrossAxisAlignment.CENTER),
        padding=ft.padding.symmetric(horizontal=24, vertical=16),
        gradient=ft.LinearGradient(
            begin=ft.alignment.center_left,
            end=ft.alignment.center_right,
            colors=[ft.Colors.INDIGO_50, ft.Colors.PURPLE_50],
        ),
    )

    # ---------------------------------------------- buttons
    csv_btn = ft.FilledTonalButton(
        "선택", icon=ft.Icons.UPLOAD_FILE,
        on_click=lambda _: csv_picker.pick_files(allowed_extensions=["csv"]),
    )
    marker_btn = ft.FilledTonalButton(
        "선택", icon=ft.Icons.UPLOAD_FILE,
        on_click=lambda _: marker_picker.pick_files(allowed_extensions=["csv"]),
    )
    ckpt_btn = ft.FilledTonalButton(
        "선택", icon=ft.Icons.UPLOAD_FILE,
        on_click=lambda _: ckpt_picker.pick_files(allowed_extensions=["pt", "pth"]),
        disabled=True,
    )
    out_btn = ft.FilledTonalButton(
        "폴더", icon=ft.Icons.CREATE_NEW_FOLDER,
        on_click=lambda _: outdir_picker.get_directory_path(),
    )

    files_card = ft.Card(
        elevation=3,
        content=ft.Container(
            content=ft.Column([
                ft.Row([
                    ft.Icon(ft.Icons.FOLDER_COPY_OUTLINED, color=ft.Colors.INDIGO, size=20),
                    ft.Text("입력 파일", size=15, weight=ft.FontWeight.W_600),
                ], spacing=8),
                ft.Row([csv_field, csv_btn], spacing=10),
                ft.Row([marker_field, marker_btn], spacing=10),
                ft.Divider(height=1, opacity=0.3),
                ft.Text("모델", size=13, weight=ft.FontWeight.W_500,
                        color=ft.Colors.GREY_700),
                preset_radio,
                ft.Row([ckpt_field, ckpt_btn], spacing=10),
                ft.Divider(height=1, opacity=0.3),
                ft.Row([out_field, out_btn], spacing=10),
            ], spacing=12),
            padding=22,
        ),
    )

    settings_card = ft.Card(
        elevation=2,
        content=ft.Container(
            content=ft.Column([
                ft.Row([
                    ft.Icon(ft.Icons.TUNE, color=ft.Colors.INDIGO, size=20),
                    ft.Text("분석 설정", size=15, weight=ft.FontWeight.W_600),
                ], spacing=8),
                ft.Row([seq_len_field, fs_field, self_norm_switch],
                       spacing=20, wrap=True),
            ], spacing=12),
            padding=22,
        ),
    )

    run_btn = ft.FilledButton(
        text="분석 시작",
        icon=ft.Icons.PLAY_ARROW,
        on_click=run_analysis,
        style=ft.ButtonStyle(
            padding=ft.padding.symmetric(horizontal=28, vertical=20),
            shape=ft.RoundedRectangleBorder(radius=14),
        ),
    )
    cancel_btn = ft.OutlinedButton(
        text="취소", icon=ft.Icons.STOP_CIRCLE_OUTLINED,
        on_click=cancel_analysis, visible=False,
    )

    progress_row = ft.Row([
        run_btn, cancel_btn, open_btn,
        ft.Container(width=10),
        ft.Column([
            ft.Row([step_chip, progress_text], spacing=12),
            ft.Container(content=progress_bar, width=380),
        ], spacing=4, expand=True),
    ], alignment=ft.MainAxisAlignment.START,
        vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=14)

    log_card = ft.Card(
        elevation=2,
        content=ft.Container(
            content=ft.Column([
                ft.Row([
                    ft.Icon(ft.Icons.TERMINAL, color=ft.Colors.INDIGO, size=20),
                    ft.Text("로그", size=15, weight=ft.FontWeight.W_600),
                ], spacing=8),
                ft.Container(
                    content=log_view,
                    bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
                    border_radius=12, height=180,
                ),
            ], spacing=10),
            padding=22,
        ),
    )

    preview_card = ft.Card(
        elevation=4,
        content=ft.Container(
            content=ft.Column([
                ft.Row([
                    ft.Icon(ft.Icons.INSIGHTS, color=ft.Colors.INDIGO, size=20),
                    ft.Text("결과 미리보기", size=15, weight=ft.FontWeight.W_600),
                ], spacing=8),
                label_chips_row,
                ft.Row([
                    ft.Container(content=dist_chart, expand=1, height=240,
                                 padding=ft.padding.only(top=10)),
                    ft.Container(content=result_image_holder, expand=2),
                ], spacing=14),
                ft.Container(content=result_table, height=240),
            ], spacing=14),
            padding=22,
        ),
    )

    # ---------------------------------------------- keyboard shortcut
    def on_key(e: ft.KeyboardEvent) -> None:
        if e.meta or e.ctrl:
            if e.key == "O":
                csv_picker.pick_files(allowed_extensions=["csv"])
            elif e.key == "R":
                run_analysis()
            elif e.key == "D":
                toggle_theme()

    page.on_keyboard_event = on_key

    # ---------------------------------------------- assemble
    page.add(
        ft.Column([
            header,
            ft.Container(
                content=ft.Column([
                    files_card,
                    settings_card,
                    ft.Container(content=progress_row,
                                 padding=ft.padding.symmetric(horizontal=8, vertical=8)),
                    log_card,
                    preview_card,
                    ft.Container(
                        content=ft.Text(
                            "Cmd/Ctrl+O 파일 선택  ·  Cmd/Ctrl+R 분석 실행  "
                            "·  Cmd/Ctrl+D 다크 모드",
                            size=11, color=ft.Colors.GREY_600,
                        ),
                        padding=ft.padding.only(left=8, top=4, bottom=12),
                    ),
                ], spacing=14, scroll=ft.ScrollMode.AUTO, expand=True),
                padding=ft.padding.symmetric(horizontal=22, vertical=12),
                expand=True,
            ),
        ], expand=True, spacing=0)
    )

    log_msg("준비 완료 — CSV 파일을 선택하세요 (Cmd/Ctrl+O)", "ok")
    page.update()


if __name__ == "__main__":
    ft.app(target=main)
