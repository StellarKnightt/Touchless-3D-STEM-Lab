# One-command launcher for Touchless 3D STEM Lab (all 4 services)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting Touchless 3D STEM Lab..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\project'; npm run dev"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\project'; python chatbot_server.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\cube'; python app.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\project\DNA2'; python main.py"

Write-Host ""
Write-Host "Services launching:" -ForegroundColor Green
Write-Host "  Dashboard (Main UI) : http://localhost:5173/"
Write-Host "  RAG AI Assistant    : http://127.0.0.1:5001/"
Write-Host "  3D Shapes Explorer  : http://127.0.0.1:5500/"
Write-Host "  DNA + ML API Server : http://localhost:8000/ (docs: /api/docs)"
Write-Host ""
Write-Host "Tip: Open http://localhost:5173/ and click 'Live Workspace' or 'AIML Evaluation Lab'." -ForegroundColor Yellow

