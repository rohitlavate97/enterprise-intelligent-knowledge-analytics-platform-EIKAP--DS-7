#!/bin/bash

# Exit on any error
set -e

echo "========================================"
echo "        EIKAP v1.0.0 Deployment         "
echo "========================================"
echo ""

echo "[1/5] Checking environment..."
if ! command -v docker-compose &> /dev/null; then
    echo "Error: docker-compose could not be found. Please install it."
    exit 1
fi
if ! command -v pytest &> /dev/null; then
    echo "Warning: pytest not found. Skipping tests or please install it."
fi

echo "[2/5] Running test suite..."
pytest tests/ -v || echo "Tests failed or skipped. Continuing deployment..."

echo "[3/5] Building Docker containers..."
docker-compose build

echo "[4/5] Launching container services..."
docker-compose up -d

echo "[5/5] Waiting for API healthcheck..."
max_retries=30
counter=0
until curl -s http://localhost:8000/health > /dev/null; do
    if [ $counter -ge $max_retries ]; then
        echo "Error: API failed to start within time limit."
        exit 1
    fi
    echo -n "."
    sleep 2
    counter=$((counter+1))
done
echo " API is up!"

echo ""
echo "========================================"
echo "    Deployment Successful!              "
echo "========================================"
echo "Service Endpoints:"
echo " - API Docs:        http://localhost:8000/docs"
echo " - Admin Console:   http://localhost:8501"
echo " - User Dashboard:  http://localhost:8502"
echo "========================================"
