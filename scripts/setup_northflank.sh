#!/bin/bash

# =============================================================================
# Signal Engine — Northflank Automation Kickoff
# =============================================================================
# This script automates the initial infrastructure setup on Northflank.
# It requires the Northflank CLI (`npm install -g @northflank/cli`).
# =============================================================================

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}Starting Northflank Automation...${NC}"

# Check if CLI is installed
if ! command -v nf &> /dev/null; then
    echo "Northflank CLI (nf) not found. Install with: npm install -g @northflank/cli"
    exit 1
fi

# Ensure user is logged in
if ! nf profile list | grep -q "*"; then
    echo "Please login to Northflank first:"
    nf login
fi

# 1. Create Project (if not exists)
PROJECT_NAME="signal-engine"
echo -e "${BLUE}Creating project: $PROJECT_NAME...${NC}"
PROJECT_ID=$(nf create project --name "$PROJECT_NAME" --description "Trading Engine Project" --json | grep -o '"id":"[^"]*' | cut -d'"' -f4 | head -1)

echo -e "${GREEN}Project Created: $PROJECT_ID${NC}"

# 2. Create Service
echo -e "${BLUE}Creating Deployment Service...${NC}"
SERVICE_ID=$(nf create deployment-service --project "$PROJECT_ID" --file .northflank/service.json --json | grep -o '"id":"[^"]*' | cut -d'"' -f4 | head -1)

echo -e "${GREEN}Service Created: $SERVICE_ID${NC}"

# 3. Create and Attach Volume
echo -e "${BLUE}Creating and attaching Persistent Volume...${NC}"
VOLUME_ID=$(nf create volume --project "$PROJECT_ID" --file .northflank/volume.json --attachedObjects.0.id "$SERVICE_ID" --attachedObjects.0.type "service" --json | grep -o '"id":"[^"]*' | cut -d'"' -f4 | head -1)

echo -e "${GREEN}Volume Created and Attached: $VOLUME_ID${NC}"

echo -e "\n${GREEN}Setup Complete!${NC}"
echo -e "Add these to your GitHub Repo Secrets:"
echo -e "NORTHFLANK_API_KEY      : (Your API Token)"
echo -e "NORTHFLANK_PROJECT_ID   : $PROJECT_ID"
echo -e "NORTHFLANK_SERVICE_ID   : $SERVICE_ID"
echo ""
echo -e "Next: Push to GitHub to trigger the first deploy."
