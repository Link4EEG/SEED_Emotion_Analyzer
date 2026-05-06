# 🧠 SEED Emotion Analyzer

> EEG CSV 파일로부터 **초단위 감정(Negative / Neutral / Positive)** 을 분석하는 데스크탑 애플리케이션

[![Release](https://img.shields.io/badge/release-v4.0-blue)](https://github.com/Link4EEG/SEED_Emotion_Analyzer/releases/latest)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS-lightgrey)](#-quick-start)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Research-orange)](#-license)

[Emotiv EPOC FLEX](https://www.emotiv.com/epoc-flex) 32채널 EEG 측정 데이터를 입력받아, SEED 데이터셋으로 학습된 **CNN-LSTM 모델**로 1초 단위 감정 확률을 추론합니다. 비전공자도 더블클릭 한 번으로 실행 가능하도록 설계되었습니다.

---

## ⚡ Quick Start

### 1. 다운로드
[**Releases 페이지**](https://github.com/Link4EEG/SEED_Emotion_Analyzer/releases/latest)에서 `SEED_Emotion_Analyzer_v4.0.zip`을 다운로드하고 압축 해제합니다.

### 2. 실행

| OS | 실행 방법 |
|---|---|
| 🪟 **Windows** | `START_WINDOWS.bat` 더블클릭 |
| 🍎 **macOS** | `START_MAC.command` 더블클릭 |

> 첫 실행은 **5–10분** 정도 걸립니다 (Python 가상환경 생성 + PyTorch 등 의존성 자동 설치). 두 번째부터는 GUI가 즉시 실행됩니다.

### 3. 분석
1. GUI에서 **`.bp.csv`** 파일 선택 (`app/examples/sample_eeg.bp.csv` 샘플 제공)
2. 마커 파일은 **자동 탐지**되거나 수동 선택 가능
3. **`분석 시작`** 클릭 → 1초 단위 감정 확률 + PNG 차트 + 요약 텍스트 자동 저장

---

## 🎯 주요 기능

- **📁 GUI 기반 분석** — Flet 기반 Material Design 3 데스크탑 앱
- **🤖 두 가지 사전학습 모델 동시 제공**
  - `cnn_lstm_loso_subj15.pt` — **LOSO 검증** 모델 (피험자 간 일반화, 정직한 정확도 ~65%)
  - `cnn_lstm_original.pt` — Random split 모델 (논문 비교용, 데이터 누수 있음)
- **🔄 자가 정규화** — Cross-device 도메인 적응 (Emotiv ↔ SEED 62채널 매핑)
- **📊 풍부한 시각화** — 시계열 감정 확률 + 마커 구간 색칠 + 라벨 분포 차트
- **🎹 키보드 단축키** — `Ctrl/Cmd+O` (파일 선택), `Ctrl/Cmd+R` (분석 실행), `Ctrl/Cmd+D` (다크모드)
- **🖥 크로스 플랫폼** — Windows / macOS 자동 환경 설정 런처 포함

---

## 🔬 처리 파이프라인

```
EEG CSV (32ch @ 128Hz)
   │
   ├─► [1] CSV 파싱 (메타데이터 1행 스킵)
   │
   ├─► [2] Butterworth 4차 대역필터 (0.3–50 Hz)
   │
   ├─► [3] DE 특징 추출
   │       ├─ 1초 윈도우 → Welch PSD
   │       └─ 5개 대역 (δ, θ, α, β, γ) Differential Entropy
   │
   ├─► [4] 채널 매핑 (Emotiv 32ch → SEED 62ch, zero-pad)
   │
   ├─► [5] 정규화 (학습 통계 또는 자가 z-score)
   │
   ├─► [6] CNN-LSTM 추론 (10초 슬라이딩 윈도우, stride=1초)
   │       ├─ Conv2d(1→32→64) + BN + ELU + AdaptiveAvgPool
   │       └─ 2-layer Bi-LSTM (hidden=128) → Linear(256→64→3)
   │
   └─► 출력: emotion_result_<timestamp>.{csv, png, txt}
```

---

## 📂 저장소 구조

```
SEED_Emotion_Analyzer/
├─ README.md                       이 파일
├─ README_FIRST.txt                최종 사용자용 빠른 시작 (한국어)
├─ START_WINDOWS.bat               Windows 자동 런처 (ASCII-only)
├─ START_MAC.command                macOS 자동 런처
│
├─ app/                            애플리케이션 코드
│   ├─ seed_emotion_gui.py         Flet 기반 GUI
│   ├─ offline_csv_analyzer.py     추론 엔진 + CLI
│   ├─ _launcher_msg.ps1           Windows 런처 한국어 메시지 (UTF-8 BOM)
│   ├─ requirements.txt            Python 의존성
│   ├─ checkpoints/                사전학습 CNN-LSTM 모델
│   │   ├─ cnn_lstm_loso_subj15.pt
│   │   └─ cnn_lstm_original.pt
│   └─ examples/                   60초 샘플 EEG
│       ├─ sample_eeg.bp.csv
│       └─ sample_eeg_intervalMarker.csv
│
├─ docs/                           최종 사용자 문서 (한국어)
│   ├─ User_Guide_KR.docx
│   └─ Development_Process_KR.docx
│
└─ 20200605_DDP_High_EPOCFLEX_*.csv  실측 EEG 세션 데이터 (~6분)
```

---

## 🛠 의존성

| 패키지 | 버전 | 용도 |
|---|---|---|
| `flet` | 0.27.6 | GUI 프레임워크 |
| `torch` | ≥ 2.2 | CNN-LSTM 모델 추론 |
| `numpy` | ≥ 1.26 | 수치 연산 |
| `scipy` | ≥ 1.13 | Butterworth 필터, Welch PSD |
| `pandas` | ≥ 2.0 | CSV I/O |
| `matplotlib` | ≥ 3.8 | 차트 렌더링 |

런처가 자동으로 격리된 가상환경(`%LOCALAPPDATA%\SEED_Emotion_Analyzer\.venv` on Windows, `./.venv` on macOS)에 설치합니다.

---

## 🐍 CLI 사용 (개발자용)

```bash
python app/offline_csv_analyzer.py \
    --csv input.bp.csv \
    --marker input_intervalMarker.csv \
    --checkpoint app/checkpoints/cnn_lstm_loso_subj15.pt \
    --self-normalize \
    --out-dir results/
```

---

## 🧪 모델 정보

- **데이터셋**: [SEED EEG Dataset](https://bcmi.sjtu.edu.cn/home/seed/) — 62채널 EEG, 3 감정 클래스
- **검증 방식**:
  - LOSO (Leave-One-Subject-Out) — Subject 15 hold-out → ~65% 정확도 (정직한 일반화)
  - Random split — 논문 재현용 (피험자 간 누수 있음, 비교 목적)
- **추론 디바이스**: CPU (4MB 모델, Apple Silicon / Intel / x86_64 모두 지원)

---

## ⚠️ Windows 사용자 참고

Windows 한국어 환경(CP949 codepage)에서 발생하던 인코딩 문제를 v4.0에서 모두 수정했습니다:
- `.bat` 파일은 **100% ASCII**로 작성하여 codepage와 무관하게 파싱
- 한글 메시지는 **UTF-8 BOM PowerShell 스크립트**로 분리 출력
- 가상환경은 **OneDrive 외부**(`%LOCALAPPDATA%`)에 생성하여 sync 잠금 회피

자세한 내용은 [START_WINDOWS.bat](./START_WINDOWS.bat) 주석 참조.

---

## 📝 License

Research / Educational use. SEED 데이터셋 라이선스를 따릅니다 ([SEED License](https://bcmi.sjtu.edu.cn/home/seed/downloads.html#seed-link)).

---

## 🙋 Contact

Issues는 [GitHub Issues](https://github.com/Link4EEG/SEED_Emotion_Analyzer/issues)로 보고해주세요.
