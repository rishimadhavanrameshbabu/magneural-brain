#!/bin/bash
set -e

# MAGNeural Brain System One-Line Installer (Mac/Linux)
# Run via: curl -sSL https://raw.githubusercontent.com/YOUR_ORG/YOUR_REPO/main/install.sh | bash

# TODO: Update this URL to the actual raw URL of your hosted repository once it's on GitHub
REPO_URL="https://github.com/your-username/magneural-brain.git"
INSTALL_DIR="$HOME/Documents/MagneuralBrain"

echo "========================================="
echo " MAGNeural Brain Setup (Mac/Linux)       "
echo "========================================="

echo -e "\n[1/4] Checking for Homebrew (macOS)..."
if [[ "$OSTYPE" == "darwin"* ]]; then
    if ! command -v brew &> /dev/null; then
        echo "Homebrew not found. Installing..."
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        eval "$(/opt/homebrew/bin/brew shellenv)"
    else
        echo "Homebrew is already installed."
    fi
else
    echo "Not macOS, skipping Homebrew check."
fi

echo -e "\n[2/4] Checking for Python 3..."
if ! command -v python3 &> /dev/null; then
    echo "Python not found."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Installing via brew..."
        brew install python
    else
        echo "Please install Python 3 manually."
        exit 1
    fi
else
    echo "Python is already installed."
fi

echo -e "\n[3/4] Checking for Git..."
if ! command -v git &> /dev/null; then
    echo "Git not found."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Installing via brew..."
        brew install git
    else
        echo "Please install Git manually."
        exit 1
    fi
else
    echo "Git is already installed."
fi

echo -e "\n[4/4] Fetching MAGNeural Code..."
if [ ! -d "$INSTALL_DIR" ]; then
    echo "Cloning repository to $INSTALL_DIR..."
    git clone $REPO_URL "$INSTALL_DIR"
else
    echo "Directory already exists. Pulling latest changes..."
    cd "$INSTALL_DIR"
    git pull
fi

cd "$INSTALL_DIR"
echo -e "\n[5/5] Running Python Setup..."
python3 setup_brain.py

echo -e "\n========================================="
echo " Setup Complete! You can close this window."
echo "========================================="
