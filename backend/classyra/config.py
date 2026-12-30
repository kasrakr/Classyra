from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Relative paths resolve against the repository root, not the current directory.
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLASSYRA_", env_file=REPO_ROOT / ".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)

    data_dir: Path = Path("data")
    database_path: Path | None = None
    dataset_root: Path | None = None
    artifact_root: Path = Path("artifacts")
    report_root: Path = Path("reports")

    allowed_origins: Annotated[list[str], NoDecode] = [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ]
    allowed_hosts: Annotated[list[str], NoDecode] = ["127.0.0.1", "localhost"]

    # Free space kept on the disk: new imports, runs and reports are refused below it.
    min_free_bytes: int = Field(500 * 1024**2, ge=0)
    max_upload_bytes: int = Field(2 * 1024**3, gt=0)
    max_archive_expanded_bytes: int = Field(10 * 1024**3, gt=0)
    max_archive_files: int = Field(200_000, gt=0)
    max_image_pixels: int = Field(64_000_000, gt=0)

    max_concurrent_tasks: int = Field(1, ge=1, le=8)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    task_poll_seconds: float = Field(0.2, gt=0)
    cancel_grace_seconds: float = Field(5.0, ge=0)
    heartbeat_timeout_seconds: float = Field(10.0, gt=0)

    @field_validator("allowed_origins", "allowed_hosts", mode="before")
    @classmethod
    def split_commas(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    def model_post_init(self, _context: object) -> None:
        self.data_dir = self._absolute(self.data_dir)
        self.database_path = self._absolute(self.database_path or self.data_dir / "classyra.db")
        self.dataset_root = self._absolute(self.dataset_root or self.data_dir / "datasets")
        self.artifact_root = self._absolute(self.artifact_root)
        self.report_root = self._absolute(self.report_root)

    @staticmethod
    def _absolute(path: Path) -> Path:
        path = path.expanduser()
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def fashionpedia_inbox(self) -> Path:
        return self.data_dir / "inbox" / "fashionpedia"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.database_path.parent,
            self.dataset_root,
            self.artifact_root,
            self.report_root,
            self.log_dir,
            self.fashionpedia_inbox,
        ):
            directory.mkdir(parents=True, exist_ok=True)
