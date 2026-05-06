#!/bin/bash
# ===================================================================
#  SEED Emotion Analyzer — macOS Launcher
#  더블클릭만 하면 자동으로:
#   1) Python 확인
#   2) 가상환경(venv) 생성 (첫 실행 시)
#   3) 필요한 라이브러리 설치 (첫 실행 시)
#   4) GUI 실행
# ===================================================================
set -e
cd "$(dirname "$0")"

clear
echo "==================================================="
echo "  🧠 SEED Emotion Analyzer (macOS)"
echo "==================================================="
echo ""

# ---------- Python 확인 ----------
if ! command -v python3 >/dev/null 2>&1; then
    echo "❌ Python이 설치되어 있지 않습니다."
    echo ""
    echo "👉 다음 페이지에서 Python을 설치하세요:"
    echo "   https://www.python.org/downloads/"
    echo ""
    echo "설치 후 이 파일을 다시 더블클릭하세요."
    echo ""
    read -p "엔터를 누르면 종료합니다..."
    exit 1
fi

PY_VER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "✓ Python $PY_VER 감지됨"
echo ""

# ---------- 가상환경 ----------
VENV_DIR="$(pwd)/.venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "🛠  첫 실행입니다. 가상환경을 만들고 라이브러리를 설치합니다."
    echo "   (5~10분 정도 걸릴 수 있어요)"
    echo ""
    python3 -m venv "$VENV_DIR"
    echo "✓ 가상환경 생성 완료"
    echo ""

    source "$VENV_DIR/bin/activate"
    echo "📦 라이브러리 설치 중..."
    python -m pip install --upgrade pip --quiet
    python -m pip install -r app/requirements.txt
    echo "✓ 설치 완료"
    echo ""
else
    source "$VENV_DIR/bin/activate"
fi

# ---------- 결과 폴더 생성 ----------
mkdir -p results

# ---------- GUI 실행 ----------
echo "🚀 GUI 실행 중..."
echo "   (창이 뜨지 않으면 잠시 기다려 주세요)"
echo ""
cd app
python seed_emotion_gui.py

echo ""
echo "프로그램이 종료되었습니다. 이 창은 닫으셔도 됩니다."
