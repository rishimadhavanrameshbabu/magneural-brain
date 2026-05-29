import os
import sys
import subprocess
import platform
import venv
from pathlib import Path

def setup():
    print("Magneural Brain Setup Initializing...")
    base_dir = Path(__file__).parent.absolute()
    
    # 1. Create Virtual Environment
    venv_dir = base_dir / "venv"
    if not venv_dir.exists():
        print("Creating virtual environment...")
        venv.create(venv_dir, with_pip=True)
    else:
        print("Virtual environment already exists.")
    
    # Determine python executable path inside venv
    if os.name == 'nt':
        py_exec = venv_dir / "Scripts" / "python.exe"
        pip_exec = venv_dir / "Scripts" / "pip.exe"
    else:
        py_exec = venv_dir / "bin" / "python"
        pip_exec = venv_dir / "bin" / "pip"

    # 2. Install Dependencies
    req_file = base_dir / "requirements.txt"
    if req_file.exists():
        print("Installing dependencies...")
        subprocess.check_call([str(pip_exec), "install", "-r", str(req_file)])
    else:
        print("No requirements.txt found, skipping dependency installation.")

    # 3. Setup Daemon
    print("\nRegistering background service...")
    if os.name == 'nt':
        setup_windows_startup(base_dir, py_exec)
    elif sys.platform == 'darwin':
        setup_mac_launchd(base_dir, py_exec)
    else:
        print("Linux daemon setup not fully implemented (requires systemd).")
        
    print("\nSetup Complete! The Magneural Brain daemon is configured to start on boot.")

def setup_windows_startup(base_dir, py_exec):
    """Creates a VBScript in the Windows Startup folder to run the daemon silently."""
    startup_dir = Path(os.getenv('APPDATA')) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    vbs_path = startup_dir / "magneural_brain.vbs"
    
    daemon_script = base_dir / "daemon.py"
    
    if not daemon_script.exists():
        print(f"Warning: Daemon script not found at {daemon_script}")
        return
        
    # VBScript runs the python process hidden (0)
    vbs_content = f'''Set WshShell = CreateObject("WScript.Shell")
WshShell.Run """{py_exec}"" ""{daemon_script}""", 0, False
'''
    with open(vbs_path, 'w') as f:
        f.write(vbs_content)
    
    print(f"Created Windows startup script at: {vbs_path}")
    
    print("Starting daemon now...")
    try:
        subprocess.Popen(['wscript.exe', str(vbs_path)])
    except Exception as e:
        print(f"Could not start daemon automatically: {e}")

def setup_mac_launchd(base_dir, py_exec):
    """Creates a plist file in LaunchAgents to run the daemon on Mac startup."""
    plist_dir = Path.home() / "Library" / "LaunchAgents"
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path = plist_dir / "com.magneural.brain.plist"
    
    daemon_script = base_dir / "daemon.py"
    
    if not daemon_script.exists():
        print(f"Warning: Daemon script not found at {daemon_script}")
        return
        
    plist_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.magneural.brain</string>
    <key>ProgramArguments</key>
    <array>
        <string>{py_exec}</string>
        <string>{daemon_script}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>WorkingDirectory</key>
    <string>{base_dir}</string>
    <key>StandardErrorPath</key>
    <string>{base_dir}/daemon.err</string>
    <key>StandardOutPath</key>
    <string>{base_dir}/daemon.out</string>
</dict>
</plist>
'''
    with open(plist_path, 'w') as f:
        f.write(plist_content)
    
    print(f"Created Mac launchd plist at: {plist_path}")
    
    print("Loading and starting daemon...")
    try:
        subprocess.run(["launchctl", "load", str(plist_path)])
    except Exception as e:
        print(f"Could not load daemon automatically: {e}")

if __name__ == "__main__":
    setup()
