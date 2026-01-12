#!/bin/bash
# =============================================================================
# RAG Demo Setup Script for Linux
# =============================================================================
# This script will:
# 1. Create a Python virtual environment
# 2. Activate the virtual environment
# 3. Install all required dependencies
# 4. Run the RAG application
# =============================================================================

set -e  # Exit on any error

echo "=============================================="
echo "  RAG Demo Setup Script"
echo "=============================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python 3 is not installed.${NC}"
    echo "Please install Python 3.10+ and try again."
    echo "  Ubuntu/Debian: sudo apt install python3 python3-pip python3-venv"
    echo "  Fedora/RHEL:   sudo dnf install python3 python3-pip"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo -e "${GREEN}Found Python ${PYTHON_VERSION}${NC}"

# Check Python version >= 3.10
MAJOR=$(python3 -c 'import sys; print(sys.version_info.major)')
MINOR=$(python3 -c 'import sys; print(sys.version_info.minor)')
if [ "$MAJOR" -lt 3 ] || ([ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 10 ]); then
    echo -e "${YELLOW}Warning: Python 3.10+ is recommended. You have Python ${PYTHON_VERSION}${NC}"
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo -e "${GREEN}Virtual environment created.${NC}"
else
    echo -e "${YELLOW}Virtual environment already exists.${NC}"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate
echo -e "${GREEN}Virtual environment activated.${NC}"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt

echo ""
echo -e "${GREEN}=============================================="
echo "  Setup Complete!"
echo "==============================================${NC}"
echo ""
echo "To run the application:"
echo "  1. Activate the virtual environment (if not already active):"
echo "       source venv/bin/activate"
echo ""
echo "  2. Run the FastAPI server:"
echo "       python app.py"
echo ""
echo "  3. Open your browser to:"
echo "       http://localhost:8000"
echo ""
echo "Demo Accounts:"
echo "  alice / hr123      (HR department)"
echo "  bob / eng456       (Engineering)"
echo "  carol / phys789    (Physics)"
echo "  admin / admin000   (All departments)"
echo ""

# Ask if user wants to run the app now
read -p "Would you like to start the application now? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "Starting RAG Demo server..."
    echo "Press Ctrl+C to stop the server"
    echo ""
    python app.py
fi
