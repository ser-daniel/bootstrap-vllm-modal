#!/bin/bash
set -e

# Deployment script for vLLM Forge with YAML spec support

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}vLLM Forge Deployment Script${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Check if SPEC_FILE is provided
if [ -z "$1" ]; then
    echo -e "${YELLOW}Usage: ./deploy.sh <spec-file>${NC}"
    echo ""
    echo "Examples:"
    echo "  ./deploy.sh specs/modal-agenticlab.yaml"
    echo "  ./deploy.sh specs/example-single.yaml"
    echo ""
    exit 1
fi

SPEC_FILE="$1"

# Check if spec file exists
if [ ! -f "$SPEC_FILE" ]; then
    echo -e "${YELLOW}Error: Spec file not found: $SPEC_FILE${NC}"
    exit 1
fi

echo -e "${GREEN}✓${NC} Using spec file: $SPEC_FILE"
echo ""

# Validate the spec
echo -e "${BLUE}Validating YAML spec...${NC}"
python -c "
from src.vllm_forge.spec_loader import load_spec_from_yaml
spec = load_spec_from_yaml('$SPEC_FILE')
print(f'  Deployment: {spec.deployment.name}')
print(f'  Model: {spec.models[0].model_id}')
print(f'  GPU: {spec.models[0].gpu.type} x{spec.models[0].gpu.count}')
print(f'  Max Context: {spec.models[0].vllm.max_model_len} tokens')
print(f'  Scaling: {spec.models[0].scaling.min_containers}-{spec.models[0].scaling.max_containers} containers')
"

if [ $? -ne 0 ]; then
    echo -e "${YELLOW}Error: Spec validation failed${NC}"
    exit 1
fi

echo -e "${GREEN}✓${NC} Spec validation passed"
echo ""

# Ask for confirmation
read -p "Deploy to Modal? (y/N) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Deployment cancelled"
    exit 0
fi

echo ""
echo -e "${BLUE}Deploying to Modal...${NC}"
SPEC_FILE="$SPEC_FILE" modal deploy src/vllm_forge/api.py

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Deployment Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Your endpoints will be available at:"
echo "  https://your-workspace--<deployment-name>-health.modal.run"
echo "  https://your-workspace--<deployment-name>-info.modal.run"
echo "  https://your-workspace--<deployment-name>-generate.modal.run"
echo ""
echo "Check deployment status with:"
echo "  modal app list"
