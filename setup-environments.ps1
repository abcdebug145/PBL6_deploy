# Script để setup 2 virtual environments cho 2 services

Write-Host "=== Setting up virtual environments for 2 services ===" -ForegroundColor Cyan

# 1. Setup venv-mediapipe (MediaPipe service - port 5000)
Write-Host "`n[1/2] Setting up venv-mediapipe (MediaPipe service)..." -ForegroundColor Yellow

if (Test-Path "venv-mediapipe") {
    Write-Host "venv-mediapipe đã tồn tại, bỏ qua..." -ForegroundColor Gray
} else {
    Write-Host "Tạo venv-mediapipe..." -ForegroundColor Green
    python -m venv venv-mediapipe
}

Write-Host "Activating venv-mediapipe và cài đặt dependencies..." -ForegroundColor Green
& "venv-mediapipe\Scripts\Activate.ps1"
pip install --upgrade pip
pip install -r gym-server\requirements.txt

Write-Host "✅ venv-mediapipe setup hoàn tất!" -ForegroundColor Green

# Deactivate
deactivate

# 2. Setup venv-model (Model service - port 5001)
Write-Host "`n[2/2] Setting up venv-model (Model service)..." -ForegroundColor Yellow

if (Test-Path "venv-model") {
    Write-Host "venv-model đã tồn tại, bỏ qua..." -ForegroundColor Gray
} else {
    Write-Host "Tạo venv-model..." -ForegroundColor Green
    python -m venv venv-model
}

Write-Host "Activating venv-model và cài đặt dependencies..." -ForegroundColor Green
& "venv-model\Scripts\Activate.ps1"
pip install --upgrade pip
pip install -r gym-server-model\requirements-model.txt

Write-Host "✅ venv-model setup hoàn tất!" -ForegroundColor Green

# Deactivate
deactivate

Write-Host "`n=== Setup hoàn tất! ===" -ForegroundColor Cyan
Write-Host "Chạy start-services.ps1 để khởi động 2 services." -ForegroundColor Green

