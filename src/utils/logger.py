import json
import logging
import traceback
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path


class JSONFormatter(logging.Formatter):
    """
    Emits one JSON object per line.
    Machine-parseable by jq, Datadog, Grafana Loki, or any log aggregator.
    Fields: ts, level, logger, func, line, msg, [exc], [extra fields]
    """
    def format(self, record: logging.LogRecord) -> str:
        obj = {
            "ts":     datetime.now(timezone.utc).isoformat(),
            "level":  record.levelname,
            "logger": record.name,
            "func":   f"{record.module}.{record.funcName}:{record.lineno}",
            "msg":    record.getMessage(),
        }
        if record.exc_info:
            obj["exc"] = traceback.format_exception(*record.exc_info)
        if hasattr(record, "extra"):
            obj.update(record.extra)
        return json.dumps(obj, default=str)


def setup_logging(log_dir: str = "logs", level: str = "INFO") -> None:
    """
    Call once at daemon startup. All subsequent logging.getLogger(name) calls
    inherit this configuration automatically.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    
    # Remove existing handlers if called multiple times
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        
    formatter = JSONFormatter()

    # Primary daemon log
    fh = RotatingFileHandler(
        f"{log_dir}/mag_neural.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # Stderr for interactive runs
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    root.addHandler(sh)

    # Supervisor gets its own separate file
    sup_fh = RotatingFileHandler(
        f"{log_dir}/supervisor.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    sup_fh.setFormatter(formatter)
    sup_logger = logging.getLogger("supervisor")
    sup_logger.propagate = False
    
    # Clear existing to avoid duplicate logs in supervisor
    for handler in sup_logger.handlers[:]:
        sup_logger.removeHandler(handler)
    sup_logger.addHandler(sup_fh)


def get_logger(name: str) -> logging.Logger:
    """Use this instead of logging.getLogger() directly throughout the codebase."""
    return logging.getLogger(f"mag_neural.{name}")
