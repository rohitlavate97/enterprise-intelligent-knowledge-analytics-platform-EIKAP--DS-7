#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "========================================"
echo "        EIKAP v1.0.0 Deployment         "
echo "========================================"
echo ""

echo "[1/5] Checking deployment tools..."
DOCKER_COMPOSE_CMD="docker compose"
if ! docker compose version &> /dev/null; then
    if command -v docker-compose &> /dev/null; then
        DOCKER_COMPOSE_CMD="docker-compose"
    else
        echo "Error: Neither 'docker compose' nor 'docker-compose' could be found."
        exit 1
    fi
fi
echo "Using compose command: ${DOCKER_COMPOSE_CMD}"

echo "[2/5] Running platform test suite (Strict Fail-Fast)..."
pytest tests/ -v

echo "[3/5] Building Docker containers..."
${DOCKER_COMPOSE_CMD} build

echo "[4/5] Launching container services..."
${DOCKER_COMPOSE_CMD} up -d

echo "[5/5] Performing API healthcheck loop..."
max_retries=30
counter=0
until curl -s http://localhost:8000/health > /dev/null; do
    if [ $counter -ge $max_retries ]; then
        echo "Error: API failed to pass healthcheck within 60 seconds."
        exit 1
    fi
    echo -n "."
    sleep 2
    counter=$((counter+1))
done
echo " API Healthcheck PASSED!"

echo ""
echo "========================================"
echo "    Deployment Successful!              "
echo "========================================"
echo "Service Endpoints:"
echo " - API Documentation:   http://localhost:8000/docs"
echo " - Admin Console:       http://localhost:8501"
echo " - User Dashboard:      http://localhost:8502"
echo "========================================"
