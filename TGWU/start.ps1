# PowerShell startup script for Extended vLLM Server

Write-Host "🚀 Starting Extended vLLM Deployment" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""

# Check if docker-compose is available
if (-not (Get-Command docker-compose -ErrorAction SilentlyContinue)) {
    Write-Host "❌ docker-compose not found. Please install Docker Compose." -ForegroundColor Red
    exit 1
}

# Check if .env exists, if not copy from example
if (-not (Test-Path .env)) {
    Write-Host "📝 Creating .env from .env.example" -ForegroundColor Yellow
    Copy-Item .env.example .env
    Write-Host "⚠️  Please edit .env file with your configuration" -ForegroundColor Yellow
}

# Check if models directory exists
if (-not (Test-Path "../models")) {
    Write-Host "❌ Models directory not found at ../models" -ForegroundColor Red
    Write-Host "   Please ensure your models are in the correct location" -ForegroundColor Red
    exit 1
}

# Build the image
Write-Host ""
Write-Host "🔨 Building Docker image..." -ForegroundColor Cyan
docker-compose -f docker-compose-extended.yml build

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Build failed" -ForegroundColor Red
    exit 1
}

# Start services
Write-Host ""
Write-Host "🚀 Starting services..." -ForegroundColor Cyan
docker-compose -f docker-compose-extended.yml up -d

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Failed to start services" -ForegroundColor Red
    exit 1
}

# Wait for services to be ready
Write-Host ""
Write-Host "⏳ Waiting for services to be ready..." -ForegroundColor Yellow
Start-Sleep -Seconds 10

# Check health
Write-Host ""
Write-Host "🏥 Checking service health..." -ForegroundColor Cyan
try {
    $response = Invoke-WebRequest -Uri http://localhost:8000/health -TimeoutSec 5 -UseBasicParsing
    if ($response.StatusCode -eq 200) {
        Write-Host "✅ vLLM Extended Server is healthy" -ForegroundColor Green
    }
} catch {
    Write-Host "⚠️  vLLM Extended Server is not responding yet" -ForegroundColor Yellow
    Write-Host "   Check logs with: docker-compose -f docker-compose-extended.yml logs -f" -ForegroundColor Yellow
}

# Show status
Write-Host ""
Write-Host "📊 Service Status:" -ForegroundColor Cyan
docker-compose -f docker-compose-extended.yml ps

# Show access information
Write-Host ""
Write-Host "✅ Deployment Complete!" -ForegroundColor Green
Write-Host "======================================" -ForegroundColor Cyan
Write-Host "🌐 Web UI:        http://localhost:3000" -ForegroundColor White
Write-Host "🔌 API Endpoint:  http://localhost:8000" -ForegroundColor White
Write-Host "📚 API Docs:      http://localhost:8000/docs" -ForegroundColor White
Write-Host "🏥 Health Check:  http://localhost:8000/health" -ForegroundColor White
Write-Host ""
Write-Host "📋 View logs:" -ForegroundColor Yellow
Write-Host "   docker-compose -f docker-compose-extended.yml logs -f" -ForegroundColor Gray
Write-Host ""
Write-Host "🛑 Stop services:" -ForegroundColor Yellow
Write-Host "   docker-compose -f docker-compose-extended.yml down" -ForegroundColor Gray


