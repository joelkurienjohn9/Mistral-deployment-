#!/bin/bash
# Startup script for Extended vLLM Server

set -e

echo "🚀 Starting Extended vLLM Deployment"
echo "======================================"

# Check if docker-compose is available
if ! command -v docker-compose &> /dev/null; then
    echo "❌ docker-compose not found. Please install Docker Compose."
    exit 1
fi

# Check if .env exists, if not copy from example
if [ ! -f .env ]; then
    echo "📝 Creating .env from .env.example"
    cp .env.example .env
    echo "⚠️  Please edit .env file with your configuration"
fi

# Check if models directory exists
if [ ! -d "../models" ]; then
    echo "❌ Models directory not found at ../models"
    echo "   Please ensure your models are in the correct location"
    exit 1
fi

# Build the image
echo ""
echo "🔨 Building Docker image..."
docker-compose -f docker-compose-extended.yml build

# Start services
echo ""
echo "🚀 Starting services..."
docker-compose -f docker-compose-extended.yml up -d

# Wait for services to be healthy
echo ""
echo "⏳ Waiting for services to be ready..."
sleep 10

# Check health
echo ""
echo "🏥 Checking service health..."
if curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "✅ vLLM Extended Server is healthy"
else
    echo "⚠️  vLLM Extended Server is not responding yet"
    echo "   Check logs with: docker-compose -f docker-compose-extended.yml logs -f"
fi

# Show status
echo ""
echo "📊 Service Status:"
docker-compose -f docker-compose-extended.yml ps

# Show access information
echo ""
echo "✅ Deployment Complete!"
echo "======================================"
echo "🌐 Web UI:        http://localhost:3000"
echo "🔌 API Endpoint:  http://localhost:8000"
echo "📚 API Docs:      http://localhost:8000/docs"
echo "🏥 Health Check:  http://localhost:8000/health"
echo ""
echo "📋 View logs:"
echo "   docker-compose -f docker-compose-extended.yml logs -f"
echo ""
echo "🛑 Stop services:"
echo "   docker-compose -f docker-compose-extended.yml down"


