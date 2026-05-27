# Traffic Counter Web Application Launcher (PowerShell)

Write-Host ""
Write-Host "========================================"
Write-Host "  Traffic Counter - Web Application"
Write-Host "========================================"
Write-Host ""

Write-Host "Starting Flask server..."
Write-Host ""
Write-Host "📱 Open your browser and go to: http://localhost:5000"
Write-Host ""
Write-Host "⛔ To stop the server, press Ctrl+C in this window"
Write-Host ""
Write-Host "========================================"
Write-Host ""

Set-Location $PSScriptRoot
python app.py

Read-Host "Press Enter to exit"
