# Launcher messages (UTF-8). Loaded by START_WINDOWS.bat to avoid
# cmd.exe codepage issues with embedded Korean.
param(
    [Parameter(Mandatory=$true)][string]$Key,
    [string]$Arg1 = ""
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

switch ($Key) {
    "banner" {
        Write-Host "==================================================="
        Write-Host "  SEED Emotion Analyzer (Windows)"
        Write-Host "  EEG CSV 감정 분석 - 실행 준비 중"
        Write-Host "==================================================="
        Write-Host ""
    }
    "no_python" {
        Write-Host "[X] Python 3.10 이상이 필요합니다." -ForegroundColor Red
        Write-Host ""
        Write-Host "다음 페이지에서 설치하세요:"
        Write-Host "   https://www.python.org/downloads/" -ForegroundColor Cyan
        Write-Host ""
        Write-Host "설치 시 [Add Python to PATH] 옵션을 반드시 체크하세요." -ForegroundColor Yellow
    }
    "py_ok" {
        Write-Host "[OK] Python $Arg1 감지됨" -ForegroundColor Green
    }
    "first_run" {
        Write-Host "[*] 첫 실행입니다. 가상환경을 만들고 라이브러리를 설치합니다." -ForegroundColor Yellow
        Write-Host "    (5~10분 정도 걸릴 수 있습니다. 화면이 멈춘 것처럼"
        Write-Host "     보여도 진행 중이니 기다려 주세요.)"
        Write-Host ""
    }
    "venv_location" {
        Write-Host "[*] 가상환경 위치: $Arg1" -ForegroundColor DarkGray
        Write-Host "    (OneDrive 동기화 충돌을 피하기 위해 로컬 경로에 만듭니다)" -ForegroundColor DarkGray
        Write-Host ""
    }
    "venv_fail" {
        Write-Host "[X] 가상환경 생성 실패" -ForegroundColor Red
        Write-Host ""
        Write-Host "OneDrive 경로 동기화 충돌일 수 있습니다." -ForegroundColor Yellow
        Write-Host "폴더를 OneDrive 외부 위치(예: C:\SEED)로 복사한 뒤 다시 시도하세요."
    }
    "venv_python_missing" {
        Write-Host "[X] 가상환경의 python.exe를 찾을 수 없습니다." -ForegroundColor Red
        Write-Host "확인 경로: $Arg1"
    }
    "venv_ok" {
        Write-Host "[OK] 가상환경 생성 완료" -ForegroundColor Green
        Write-Host ""
        Write-Host "[*] pip 업그레이드 중..."
    }
    "pip_warn" {
        Write-Host "[!] pip 업그레이드 실패 (계속 진행)" -ForegroundColor Yellow
    }
    "installing" {
        Write-Host ""
        Write-Host "[*] 라이브러리 설치 중 (torch 다운로드에 시간이 걸립니다)..." -ForegroundColor Cyan
    }
    "install_fail" {
        Write-Host "[X] 라이브러리 설치 실패" -ForegroundColor Red
        Write-Host ""
        Write-Host "인터넷 연결을 확인하거나, 회사/학교 방화벽이" -ForegroundColor Yellow
        Write-Host "PyPI(pypi.org)를 차단하지 않는지 확인하세요."
    }
    "install_ok" {
        Write-Host "[OK] 설치 완료" -ForegroundColor Green
    }
    "venv_reuse" {
        Write-Host "[OK] 기존 가상환경 사용" -ForegroundColor Green
    }
    "missing_pkgs" {
        Write-Host "[!] 일부 라이브러리가 누락되었습니다. 재설치를 시도합니다..." -ForegroundColor Yellow
    }
    "reinstall_fail" {
        Write-Host "[X] 재설치 실패" -ForegroundColor Red
    }
    "launching" {
        Write-Host ""
        Write-Host "[*] GUI 실행 중..." -ForegroundColor Cyan
        Write-Host "    (창이 뜨지 않으면 잠시 기다려 주세요)"
        Write-Host ""
    }
    "gui_crash" {
        Write-Host "[X] GUI가 비정상 종료되었습니다 (exit $Arg1)" -ForegroundColor Red
    }
    "gui_ok" {
        Write-Host "[OK] 프로그램이 종료되었습니다." -ForegroundColor Green
    }
    "bye" {
        Write-Host "이 창은 닫으셔도 됩니다."
    }
    default {
        Write-Host "[unknown message: $Key]"
    }
}
