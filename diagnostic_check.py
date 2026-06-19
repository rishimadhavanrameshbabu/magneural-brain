import os
import sys
import psutil
import json
from pathlib import Path

def print_header(title):
    print(f"\n{'='*50}")
    print(f" {title.upper()} ")
    print(f"{'='*50}")

def check_process_health(pid_file_path, process_name):
    print_header(f"Checking {process_name} Status")
    pid_file = Path(pid_file_path)
    if not pid_file.exists():
        print(f"[FAIL] PID file not found: {pid_file_path}. Is the process running?")
        return None

    try:
        pid = int(pid_file.read_text().strip())
        process = psutil.Process(pid)
        
        status = process.status()
        memory_mb = process.memory_info().rss / (1024 * 1024)
        threads = process.num_threads()
        
        print(f"[OK] {process_name} is RUNNING")
        print(f"   PID:       {pid}")
        print(f"   Status:    {status}")
        print(f"   Memory:    {memory_mb:.2f} MB")
        print(f"   Threads:   {threads}")
        return pid
    except psutil.NoSuchProcess:
        print(f"[FAIL] Process with PID {pid} is DEAD, but lockfile exists.")
        return None
    except Exception as e:
        print(f"[FAIL] Error checking process: {e}")
        return None

def check_port_8000(expected_pid):
    print_header("Checking API Port (8000)")
    found = False
    for conn in psutil.net_connections(kind='tcp'):
        if conn.laddr.port == 8000 and conn.status == 'LISTEN':
            found = True
            print(f"[OK] Port 8000 is correctly bound and listening.")
            if expected_pid and conn.pid == expected_pid:
                print(f"[OK] Port is owned by the correct Daemon PID ({expected_pid}).")
            elif conn.pid:
                print(f"[WARN] WARNING: Port 8000 is owned by a DIFFERENT PID ({conn.pid}). Expected {expected_pid}.")
            else:
                print("[WARN] Port 8000 is open but owner PID is hidden (may require Admin privileges to view).")
            break
            
    if not found:
        print("[FAIL] Port 8000 is NOT listening. The API might have crashed.")

def scan_logs_for_errors(log_path, tail_lines=50):
    print_header(f"Scanning Logs: {log_path}")
    log_file = Path(log_path)
    if not log_file.exists():
        print(f"[FAIL] Log file not found: {log_path}")
        return

    try:
        with open(log_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        recent_lines = lines[-tail_lines:]
        errors_found = 0
        for line in recent_lines:
            try:
                log_obj = json.loads(line.strip())
                if log_obj.get("level") in ["ERROR", "CRITICAL"]:
                    errors_found += 1
                    msg = log_obj.get("msg", "")
                    exc = log_obj.get("exc", "")
                    print(f"   [ERROR] {log_obj.get('ts')}: {msg}")
                    if exc:
                        print(f"           {exc[0].strip() if isinstance(exc, list) else str(exc)[:200]}...")
            except json.JSONDecodeError:
                pass
                
        if errors_found == 0:
            print(f"[OK] No recent errors found in the last {tail_lines} lines.")
        else:
            print(f"\n[FAIL] Found {errors_found} recent errors in {log_path}.")
            
    except Exception as e:
        print(f"[FAIL] Could not read log file: {e}")

if __name__ == "__main__":
    print("\nMAGNeural Diagnostics System")
    
    # 1. Check Supervisor
    supervisor_pid = check_process_health("runtime/supervisor.pid", "Supervisor Watchdog")
    
    # 2. Check Daemon
    daemon_pid = check_process_health("runtime/daemon.pid", "Main Daemon (FastAPI/Pipeline)")
    
    # 3. Check Port
    check_port_8000(daemon_pid)
    
    # 4. Check Logs
    scan_logs_for_errors("logs/mag_neural.log")
    scan_logs_for_errors("logs/supervisor.log")
    
    print("\n" + "="*50)
    print(" Diagnostics Complete ".center(50, "="))
    print("="*50 + "\n")
