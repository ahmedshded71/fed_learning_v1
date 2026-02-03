# PowerShell script to run the Federated Learning System locally without Docker

Write-Host "[*] Starting Federated Learning System (Local Mode)..." -ForegroundColor Cyan

# 0. Cleanup Stale Model
if (Test-Path "server\aggregated_model.pth") {
    Remove-Item "server\aggregated_model.pth"
    Write-Host "Deleted stale model file." -ForegroundColor Gray
}

# 1. Start the Server in the background
Write-Host "Starting Server..." -ForegroundColor Yellow
$serverProcess = Start-Process -FilePath "python" -ArgumentList "main.py server" -PassThru -NoNewWindow

# Wait for server to initialize
Write-Host "Waiting 15 seconds for server to initialize..."
Start-Sleep -Seconds 15

# 2. Run the Experiment
Write-Host "[*] Running Experiment (3 Clients)..." -ForegroundColor Yellow
python main.py experiment --clients 3

# 3. Evaluate the Model
Write-Host "[*] Evaluating Final Model..." -ForegroundColor Yellow
python main.py evaluate

# 4. Cleanup
Write-Host "[*] Stopping Server..." -ForegroundColor Red
Stop-Process -Id $serverProcess.Id -Force

Write-Host "[+] Demo Completed!" -ForegroundColor Green
Pause
