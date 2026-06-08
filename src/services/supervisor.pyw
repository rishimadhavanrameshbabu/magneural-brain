import subprocess
import time
import os
import sys
import threading
import psutil


MAX_MEMORY_MB = 500

def get_base_dir():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def kill_dangling_port():
    try:
        output = subprocess.check_output('netstat -ano | findstr :8000', shell=True).decode()
        for line in output.splitlines():
            if 'LISTENING' in line:
                parts = line.strip().split()
                if len(parts) > 4:
                    pid = parts[-1]
                    print(f"Killing dangling process {pid} on port 8000")
                    subprocess.call(f'taskkill /PID {pid} /F', shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

def memory_watchdog(process_ref):
    """Monitors the daemon process. Kills it if memory exceeds threshold."""
    while True:
        try:
            time.sleep(10)
            p = process_ref[0]
            if p and p.poll() is None:
                proc = psutil.Process(p.pid)
                mem_mb = proc.memory_info().rss / (1024 * 1024)
                for child in proc.children(recursive=True):
                    mem_mb += child.memory_info().rss / (1024 * 1024)
                
                if mem_mb > MAX_MEMORY_MB:
                    print(f"OOM KILLER triggered. Memory at {mem_mb} MB")
                    for child in proc.children(recursive=True):
                        child.kill()
                    proc.kill()
        except Exception:
            pass

def start_supervisor():
    base_dir = get_base_dir()
    py_exec = sys.executable
    
    
    process_ref = [None]
    
    # Start Watchdog Thread
    t = threading.Thread(target=memory_watchdog, args=(process_ref,), daemon=True)
    t.start()
    
    log_file = os.path.join(base_dir, "daemon.log")
    
    backoff = 5
    while True:
        kill_dangling_port()
        
        with open(log_file, "a") as log:
            log.write(f"\n--- Starting Daemon at {time.ctime()} ---\n")
            log.flush()
            
            p = subprocess.Popen(
                [py_exec, "-m", "src.main"],
                cwd=base_dir,
                stdout=log,
                stderr=log
            )
            process_ref[0] = p
            exit_code = p.wait()
            
            log.write(f"\n--- Daemon Exited with code {exit_code} ---\n")
            log.flush()
            
        print(f"Daemon crashed. Restarting in {backoff} seconds...")
        time.sleep(backoff)
        backoff = min(backoff * 2, 60) # cap at 60s

if __name__ == "__main__":
    start_supervisor()
