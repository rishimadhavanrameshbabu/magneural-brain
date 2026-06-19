import os, sys, time, psutil, subprocess, logging
from collections import deque
from pathlib import Path
import msvcrt

SUPERVISOR_LOCK_FILE = Path("runtime/supervisor.lock")
SUPERVISOR_PID_FILE  = Path("runtime/supervisor.pid")

def acquire_supervisor_lock():
    SUPERVISOR_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        fh = open(SUPERVISOR_LOCK_FILE, "w")
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)  
        return fh
    except OSError:
        return None  

_LOCK_FH = acquire_supervisor_lock()
if _LOCK_FH is None:
    sys.exit(0)

SUPERVISOR_PID_FILE.write_text(str(os.getpid()))

logging.basicConfig(
    level=logging.INFO,
    format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
    filename="logs/supervisor.log",
    filemode="a",
)
log = logging.getLogger("supervisor")

DAEMON_CMD          = [sys.executable, "src/main.py"]
DAEMON_PID_FILE     = Path("runtime/daemon.pid")
POLL_INTERVAL_S     = 10
WARMUP_GRACE_S      = 120    
DELTA_MB_PER_MIN    = 50     
SUSTAINED_READINGS  = 3      
ABSOLUTE_CEILING_MB = 2048   

def kill_dangling_port():
    try:
        output = subprocess.check_output('netstat -ano | findstr :8000', shell=True).decode()
        for line in output.splitlines():
            if 'LISTENING' in line:
                parts = line.strip().split()
                if len(parts) > 4:
                    pid = parts[-1]
                    log.info(f"Killing dangling process {pid} on port 8000")
                    subprocess.call(f'taskkill /PID {pid} /F', shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

def spawn_daemon() -> subprocess.Popen:
    kill_dangling_port()
    p = subprocess.Popen(DAEMON_CMD, creationflags=subprocess.CREATE_NO_WINDOW)
    # The main.py will write its own PID file, but we can log the Popen pid
    log.info(f"Daemon spawned PID={p.pid}")
    return p

def mb(proc: psutil.Process) -> float:
    # Include children memory (like uvicorn workers if any)
    mem_mb = proc.memory_info().rss / 1_048_576
    try:
        for child in proc.children(recursive=True):
            mem_mb += child.memory_info().rss / 1_048_576
    except Exception:
        pass
    return mem_mb

def main():
    Path("logs").mkdir(exist_ok=True)
    proc = spawn_daemon()
    start_time = time.time()
    readings: deque = deque(maxlen=SUSTAINED_READINGS + 1)
    breach_count = 0

    while True:
        time.sleep(POLL_INTERVAL_S)

        if proc.poll() is not None:
            log.warning(f"Daemon exited with code {proc.returncode}. Restarting.")
            proc = spawn_daemon()
            start_time = time.time()
            readings.clear()
            breach_count = 0
            continue

        try:
            psproc = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            log.warning("Daemon PID no longer exists. Restarting.")
            proc = spawn_daemon()
            start_time = time.time()
            continue

        elapsed    = time.time() - start_time
        current_mb = mb(psproc)
        readings.append(current_mb)
        log.info(f"PID={proc.pid} RAM={current_mb:.1f}MB uptime={elapsed:.0f}s")

        if elapsed < WARMUP_GRACE_S:
            continue  

        if current_mb > ABSOLUTE_CEILING_MB:
            log.error(f"HARD CEILING breached: {current_mb:.0f}MB. Killing and restarting.")
            try:
                for child in psproc.children(recursive=True):
                    child.terminate()
                psproc.terminate()
            except: pass
            time.sleep(3)
            proc = spawn_daemon()
            start_time = time.time()
            readings.clear()
            breach_count = 0
            continue

        if len(readings) == readings.maxlen:
            window_min = (POLL_INTERVAL_S * (readings.maxlen - 1)) / 60.0
            delta_rate = (current_mb - readings[0]) / window_min
            if delta_rate > DELTA_MB_PER_MIN:
                breach_count += 1
                log.warning(f"Growth rate {delta_rate:.1f}MB/min "
                            f"(breach {breach_count}/{SUSTAINED_READINGS})")
                if breach_count >= SUSTAINED_READINGS:
                    log.error("Sustained leak confirmed. Killing and restarting.")
                    try:
                        for child in psproc.children(recursive=True):
                            child.terminate()
                        psproc.terminate()
                    except: pass
                    time.sleep(3)
                    proc = spawn_daemon()
                    start_time = time.time()
                    readings.clear()
                    breach_count = 0
            else:
                breach_count = 0  

if __name__ == "__main__":
    main()
