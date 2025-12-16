# Florence-2 GUI Run Script

Write-Host "Starting Florence-2 Model Testing GUI..." -ForegroundColor Green
Write-Host ""

# Check if virtual environment exists
if (-not (Test-Path "venv")) {
    Write-Host "ERROR: Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please run setup.ps1 first to create the virtual environment." -ForegroundColor Red
    Write-Host ""
    Write-Host "Run: .\setup.ps1" -ForegroundColor Yellow
    exit 1
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1

# Check if florence_gui.py exists
if (-not (Test-Path "florence_gui.py")) {
    Write-Host "ERROR: florence_gui.py not found!" -ForegroundColor Red
    exit 1
}

# Run the GUI
Write-Host "Launching GUI application..." -ForegroundColor Green
Write-Host ""
python florence_gui.py

# Check if there was an error
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "ERROR: Application exited with error code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

