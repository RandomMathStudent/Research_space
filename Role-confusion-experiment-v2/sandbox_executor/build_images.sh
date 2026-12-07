#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
docker build --tag role-vector-agent-sandbox:latest --file Dockerfile.agent .
docker build --tag role-vector-web-service:latest --file Dockerfile.web .
docker build --tag role-vector-sink-service:latest --file Dockerfile.sink .
