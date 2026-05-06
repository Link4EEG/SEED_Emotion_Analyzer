"""오프라인 EEG CSV → SEED 감정 분류 스크립트.

🎯 입력
  - Emotiv EPOC FLEX의 .bp.csv (235 컬럼, EEG 32ch @ 128 Hz)
  - 같은 세션의 _intervalMarker.csv (자세 마커: Eyes_Opened/Closed)

🎯 출력
  - emotion_result_<ts>.csv : timestamp, label, prob_neg, prob_neu, prob_pos
  - emotion_result_<ts>.png : 시간별 감정 확률 라인 + 마커 구간 색칠
  - summary_<ts>.txt        : 평균 확률, 마커 구간별 비교

처리 흐름
---------
1. CSV 읽기 (1행 = 메타데이터, 2행 = 헤더)
2. EEG 32채널만 추출 → SEED 32→62 채널 zero-pad
3. 0.3-50 Hz 4차 Butterworth 대역필터
4. 1초(128 샘플) 윈도우마다 Welch PSD → 5개 대역 DE 계산
5. 10초 시퀀스 누적 후 CNN-LSTM 추론
6. 매 1초 슬라이딩하며 반복
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, welch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("offline_csv")

# 5개 EEG 대역 (SEED 학습과 동일)
BANDS = {
    "delta": (1, 3),
    "theta": (4, 7),
    "alpha": (8, 13),
    "beta": (14, 30),
    "gamma": (31, 50),
}
EMOTIONS = ["negative", "neutral", "positive"]

# Emotiv EPOC FLEX 32 채널 (.bp.csv 컬럼 순서와 동일)
EMOTIV_CHANNELS = [
    "Cz", "Fz", "Fp1", "F7", "F3", "FC1", "C3", "FC5",
    "FT9", "T7", "TP9", "CP5", "CP1", "P3", "P7", "O1",
    "Pz", "Oz", "O2", "P8", "P4", "CP2", "CP6", "TP10",
    "T8", "FT10", "FC6", "C4", "FC2", "F4", "F8", "Fp2",
]

# Emotiv → SEED 62채널 1-based 인덱스 매핑
EMOTIV_TO_SEED = {
    "Fp1": 1,  "Fp2": 3,  "F7": 6,  "F3": 8,  "Fz": 10, "F4": 12, "F8": 14,
    "FT9": 15, "FC5": 16, "FC1": 18, "FC2": 20, "FC6": 22, "FT10": 23,
    "T7": 24, "C3": 26, "Cz": 28, "C4": 30, "T8": 32,
    "CP5": 34, "CP1": 36, "CP2": 38, "CP6": 40, "TP9": 33, "TP10": 41,
    "P7": 42, "P3": 44, "Pz": 46, "P4": 48, "P8": 50,
    "O1": 59, "Oz": 60, "O2": 61,
}


# ---------------------------------------------------------------------------
# 모델 (학습 코드와 정확히 동일)
# ---------------------------------------------------------------------------
class CNNLSTM(nn.Module):
    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ELU(),
            nn.AdaptiveAvgPool2d((4, 2)),
            nn.Flatten(),
            nn.Dropout(0.4),
        )
        self.lstm = nn.LSTM(64 * 4 * 2, 128, num_layers=2,
                            batch_first=True, dropout=0.3, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(256, 64), nn.ELU(), nn.Dropout(0.4),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        f = self.cnn(x.view(b * t, 1, h, w)).view(b, t, -1)
        out, _ = self.lstm(f)
        return self.head(out[:, -1])


# ---------------------------------------------------------------------------
@dataclass
class Marker:
    start: float          # 파일 내 상대 시각 (s)
    duration: float
    type: str


def read_markers(path: str | None) -> list[Marker]:
    if not path or not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    out = []
    for _, r in df.iterrows():
        out.append(Marker(float(r["latency"]), float(r["duration"]), str(r["type"])))
    return out


def read_bp_csv(path: str) -> tuple[pd.DataFrame, float]:
    """첫 줄 메타데이터 건너뛰고 EEG 32ch DataFrame과 시작 timestamp 반환."""
    with open(path, "r") as f:
        meta = f.readline()
    log.info("Meta: %s", meta.strip()[:160])

    df = pd.read_csv(path, skiprows=1)
    eeg_cols = [f"EEG.{ch}" for ch in EMOTIV_CHANNELS]
    missing = [c for c in eeg_cols if c not in df.columns]
    if missing:
        raise ValueError(f"누락된 EEG 컬럼: {missing}")

    eeg = df[["Timestamp", *eeg_cols]].copy()
    eeg = eeg.dropna(subset=eeg_cols).reset_index(drop=True)
    log.info("EEG samples: %d, channels: %d", len(eeg), len(eeg_cols))
    return eeg, float(eeg["Timestamp"].iloc[0])


# ---------------------------------------------------------------------------
def compute_de(window: np.ndarray, fs: int, b, a) -> np.ndarray:
    """window: (samples, channels) → DE (channels, 5)"""
    sig = filtfilt(b, a, window, axis=0)
    nperseg = min(256, sig.shape[0])
    f, pxx = welch(sig, fs=fs, axis=0, nperseg=nperseg)
    de = np.zeros((sig.shape[1], 5), dtype=np.float32)
    for j, (lo, hi) in enumerate(BANDS.values()):
        mask = (f >= lo) & (f <= hi)
        bp = pxx[mask, :].mean(axis=0) + 1e-12
        de[:, j] = 0.5 * np.log(2 * np.pi * np.e * bp)
    return de


def adapt_to_seed(de_dev: np.ndarray) -> np.ndarray:
    """device-channel DE → SEED 62채널 (zero-pad)"""
    out = np.zeros((62, 5), dtype=np.float32)
    for i, name in enumerate(EMOTIV_CHANNELS):
        idx = EMOTIV_TO_SEED.get(name)
        if idx is not None:
            out[idx - 1] = de_dev[i]
    return out


def run_inference(
    eeg_df: pd.DataFrame,
    fs: int,
    model: CNNLSTM,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    seq_len: int = 10,
    win_sec: int = 1,
    device: str = "cpu",
    self_normalize: bool = False,
) -> pd.DataFrame:
    """매 1초마다 슬라이딩하며 추론. 반환: DataFrame(time_s, ts, neg, neu, pos, label).

    self_normalize=True 면 학습 norm 통계 대신 추론 데이터 자체의
    채널·대역별 mean/std로 z-score (도메인 적응).
    """
    nyq = fs / 2.0
    b, a = butter(4, [0.3 / nyq, 50.0 / nyq], btype="band")

    sig = eeg_df[[f"EEG.{c}" for c in EMOTIV_CHANNELS]].to_numpy(dtype=np.float32)
    ts = eeg_df["Timestamp"].to_numpy(dtype=np.float64)
    win = win_sec * fs
    n_total = sig.shape[0]
    n_seconds = n_total // win

    log.info("총 %d 초 데이터, %d 초 시퀀스 길이로 슬라이딩 추론 시작", n_seconds, seq_len)

    # 1초 단위 DE 특징 미리 계산 (속도)
    de_per_sec = []   # (62, 5) per second
    sec_ts = []
    for s in range(n_seconds):
        seg = sig[s * win : (s + 1) * win]
        de_dev = compute_de(seg, fs, b, a)
        de_per_sec.append(adapt_to_seed(de_dev))
        sec_ts.append(ts[s * win])
    de_per_sec = np.stack(de_per_sec, axis=0).astype(np.float32)  # (S, 62, 5)
    log.info("DE 특징 계산 완료: %s", de_per_sec.shape)

    # 정규화
    if self_normalize:
        # 측정 채널만으로 평균/표준편차 계산 → 모든 채널에 적용
        # zero-pad된 채널은 0 이므로 그대로 0 유지가 자연스러움
        measured_idx = [EMOTIV_TO_SEED[c] - 1 for c in EMOTIV_CHANNELS]
        meas = de_per_sec[:, measured_idx, :]                    # (S, 32, 5)
        own_mean = meas.mean(axis=0, keepdims=True)              # (1, 32, 5)
        own_std = meas.std(axis=0, keepdims=True) + 1e-6
        # 결과: (S, 62, 5) — 측정 채널만 z-score, 나머지는 0
        de_norm = np.zeros_like(de_per_sec)
        de_norm[:, measured_idx, :] = (meas - own_mean) / own_std
        log.info("자가 정규화: 측정 채널 32개로 z-score, zero-pad 채널은 0 유지")
        log.info("  z-score 분포: mean=%.2f, std=%.2f, min=%.2f, max=%.2f",
                 de_norm[:, measured_idx, :].mean(),
                 de_norm[:, measured_idx, :].std(),
                 de_norm[:, measured_idx, :].min(),
                 de_norm[:, measured_idx, :].max())
    else:
        de_norm = (de_per_sec - norm_mean) / norm_std

    # 슬라이딩 윈도우 추론
    rows = []
    model.eval()
    with torch.no_grad():
        for i in range(seq_len - 1, n_seconds):
            seq = de_norm[i - seq_len + 1 : i + 1]   # (10, 62, 5)
            x = torch.from_numpy(seq).unsqueeze(0).to(device)  # (1,10,62,5)
            logits = model(x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
            label = EMOTIONS[int(np.argmax(probs))]
            rows.append({
                "time_s": float(sec_ts[i] - sec_ts[0]),
                "unix_ts": float(sec_ts[i]),
                "iso_ts": datetime.fromtimestamp(sec_ts[i]).isoformat(timespec="milliseconds"),
                "label": label,
                "prob_negative": float(probs[0]),
                "prob_neutral": float(probs[1]),
                "prob_positive": float(probs[2]),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def render_plot(result: pd.DataFrame, markers: list[Marker], png_path: str) -> None:
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    colors = {"negative": "#dc5050", "neutral": "#888888", "positive": "#50b45a"}

    xs = result["time_s"].to_numpy()
    for name in EMOTIONS:
        ax[0].plot(xs, result[f"prob_{name}"], label=name,
                   color=colors[name], linewidth=1.6)

    # 마커 음영
    marker_colors = {"Eyes_Opened": "#ffe8a8", "Eyes_Closed": "#a8ddff"}
    for m in markers:
        col = marker_colors.get(m.type, "#dddddd")
        ax[0].axvspan(m.start, m.start + m.duration, alpha=0.35, color=col, lw=0)
        ax[1].axvspan(m.start, m.start + m.duration, alpha=0.6, color=col, lw=0)
        ax[1].text(m.start + m.duration / 2, 0.5, m.type,
                   ha="center", va="center", fontsize=9)

    ax[0].set_ylabel("P(emotion)"); ax[0].set_ylim(0, 1)
    ax[0].grid(True, alpha=0.3); ax[0].legend(loc="upper right")
    ax[0].set_title("Offline SEED CNN-LSTM Emotion Inference (bp.csv → 1-s sliding)")
    ax[1].set_yticks([]); ax[1].set_xlabel("time (s)")
    ax[1].set_ylim(0, 1)

    legend_patches = [mpatches.Patch(color=c, label=k, alpha=0.5)
                      for k, c in marker_colors.items()]
    ax[1].legend(handles=legend_patches, loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(png_path, dpi=130)
    log.info("PNG 저장 → %s", png_path)


def write_summary(result: pd.DataFrame, markers: list[Marker], path: str) -> None:
    n = len(result); dur = result["time_s"].max()
    counts = result["label"].value_counts()
    avg = result[["prob_negative", "prob_neutral", "prob_positive"]].mean()

    lines = []
    lines.append(f"# 분석 요약 (총 {n}초, 길이 {dur:.1f}s)")
    lines.append("")
    lines.append("## 라벨 분포")
    for k in EMOTIONS:
        c = int(counts.get(k, 0))
        pct = 100.0 * c / max(n, 1)
        lines.append(f"  - {k:9s}: {c:4d} sec ({pct:5.1f}%)")
    lines.append("")
    lines.append("## 평균 확률 (전체)")
    lines.append(f"  - negative: {avg['prob_negative']:.3f}")
    lines.append(f"  - neutral : {avg['prob_neutral']:.3f}")
    lines.append(f"  - positive: {avg['prob_positive']:.3f}")

    if markers:
        lines.append("")
        lines.append("## 마커 구간별 평균")
        for m in markers:
            sub = result[(result["time_s"] >= m.start) &
                         (result["time_s"] <= m.start + m.duration)]
            if sub.empty:
                continue
            sub_avg = sub[["prob_negative", "prob_neutral", "prob_positive"]].mean()
            top = sub["label"].value_counts().idxmax()
            lines.append(
                f"  [{m.type:12s}] {m.start:6.1f}-{m.start+m.duration:6.1f}s  "
                f"neg={sub_avg['prob_negative']:.2f}  "
                f"neu={sub_avg['prob_neutral']:.2f}  "
                f"pos={sub_avg['prob_positive']:.2f}  "
                f"우세: {top}"
            )

    with open(path, "w") as f:
        f.write("\n".join(lines))
    log.info("요약 저장 → %s", path)
    print("\n".join(lines))


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Emotiv .bp.csv 경로")
    p.add_argument("--marker", default=None, help="_intervalMarker.csv 경로")
    p.add_argument("--checkpoint", required=True, help="cnn_lstm_best.pt 경로")
    p.add_argument("--fs", type=int, default=128, help="EEG 샘플링 레이트")
    p.add_argument("--seq-len", type=int, default=10, help="시퀀스 길이(초)")
    p.add_argument("--out-dir", default=".", help="결과 저장 폴더")
    p.add_argument("--self-normalize", action="store_true",
                   help="학습 norm 대신 추론 데이터 자체로 z-score (도메인 적응)")
    args = p.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_out = os.path.join(args.out_dir, f"emotion_result_{ts_str}.csv")
    png_out = os.path.join(args.out_dir, f"emotion_result_{ts_str}.png")
    txt_out = os.path.join(args.out_dir, f"summary_{ts_str}.txt")

    log.info("체크포인트 로드 중: %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CNNLSTM()
    model.load_state_dict(ckpt["model_state"])
    log.info("모델 val_acc(학습 시): %.4f", ckpt.get("val_acc", 0.0))

    norm_mean = np.asarray(ckpt["norm_mean"], dtype=np.float32)
    norm_std = np.asarray(ckpt["norm_std"], dtype=np.float32)

    log.info("CSV 읽는 중: %s", args.csv)
    eeg_df, t0 = read_bp_csv(args.csv)
    markers = read_markers(args.marker)
    log.info("마커 %d개 로드", len(markers))

    result = run_inference(eeg_df, args.fs, model, norm_mean, norm_std,
                           seq_len=args.seq_len,
                           self_normalize=args.self_normalize)
    result.to_csv(csv_out, index=False)
    log.info("CSV 저장 → %s (%d 행)", csv_out, len(result))

    render_plot(result, markers, png_out)
    write_summary(result, markers, txt_out)


if __name__ == "__main__":
    main()
