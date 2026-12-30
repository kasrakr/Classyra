import json
import logging
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler

from classyra.config import Settings

EXTRA_FIELDS = ("method", "path", "status", "duration_ms", "task_id")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update({key: getattr(record, key) for key in EXTRA_FIELDS if hasattr(record, key)})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def configure_logging(settings: Settings) -> None:
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, "_classyra", False)]:
        root.removeHandler(handler)
        handler.close()
    handlers = [
        logging.StreamHandler(),
        RotatingFileHandler(settings.log_dir / "classyra.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"),
    ]
    for handler in handlers:
        handler._classyra = True
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
    root.setLevel(settings.log_level)
