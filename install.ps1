# MAGNeural Brain System One-Line Installer (Windows)
# Run via: Invoke-RestMethod -Uri https://raw.githubusercontent.com/YOUR_ORG/YOUR_REPO/main/install.ps1 | Invoke-Expression

# TODO: Update this URL to the actual raw URL of your hosted repository once it's on GitHub
$REPO_URL = "https://github.com/your-username/magneural-brain.git"
$INSTALL_DIR = "$HOME\Documents\MagneuralBrain"

Write-Host "========================================="
Write-Host " MAGNeural Brain Setup (Windows)         "
Write-Host "========================================="

Write-Host "`n[1/4] Checking for Python..."
if (!(Get-Command "python" -ErrorAction SilentlyContinue)) {
    Write-Host "Python not found. Installing via winget..."
    winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements
    
    # Reload environment variables for the current session
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
} else {
    Write-Host "Python is already installed."
}

Write-Host "`n[2/4] Checking for Git..."
if (!(Get-Command "git" -ErrorAction SilentlyContinue)) {
    Write-Host "Git not found. Installing via winget..."
    winget install --id Git.Git -e --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
} else {
    Write-Host "Git is already installed."
}

Write-Host "`n[3/4] Fetching MAGNeural Code..."
if (!(Test-Path $INSTALL_DIR)) {
    Write-Host "Cloning repository to $INSTALL_DIR..."
    git clone $REPO_URL $INSTALL_DIR
} else {
    Write-Host "Directory already exists at $INSTALL_DIR. Pulling latest changes..."
    Set-Location $INSTALL_DIR
    git pull
}

Write-Host "`n[4/4] Running Python Setup..."
Set-Location $INSTALL_DIR
python setup_brain.py

Write-Host "`n========================================="
Write-Host " Setup Complete! You can close this window."
Write-Host "========================================="
