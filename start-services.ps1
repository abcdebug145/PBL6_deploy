# Script khởi động backend hợp nhất (MediaPipe + Model) trên một service

Write-Host "=== Starting unified backend service ===" -ForegroundColor Cyan

# Kiểm tra xem service đã chạy chưa
$unifiedProcess = Get-Process -Name python -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*gym-server-model*wsgi.py*" }

if ($unifiedProcess) {
    Write-Host "⚠️  Backend đã chạy (PID: $($unifiedProcess.Id))" -ForegroundColor Yellow
} else {
    Write-Host "`n[1/1] Starting backend (port 5001)..." -ForegroundColor Yellow
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "& 'new_venv\Scripts\Activate.ps1'; cd gym-server-model; python wsgi.py" -WindowStyle Normal
    Start-Sleep -Seconds 3
    Write-Host "✅ Backend đã khởi động!" -ForegroundColor Green
}

Write-Host "`n=== Service đã khởi động ===" -ForegroundColor Cyan
Write-Host "Backend (MediaPipe + Model): http://localhost:5001" -ForegroundColor Green
Write-Host "`nNhấn Ctrl+C trong cửa sổ PowerShell để dừng service." -ForegroundColor Yellow

