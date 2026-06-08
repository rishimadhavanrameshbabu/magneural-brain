import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    base_dir = Path(__file__).parent.absolute()
    py_exec = sys.executable
    main_script = base_dir / "src" / "main.py"
    
    # Run src.main as a module with the correct working directory and log output
    log_file = base_dir / "daemon.log"
    with open(log_file, "a") as log:
        subprocess.run([py_exec, "-m", "src.main"], cwd=str(base_dir), stdout=log, stderr=log)
