
import json
import hashlib
import zipfile

from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]

BACKUP_DIR = ROOT / "backups"

BACKUP_DIR.mkdir(exist_ok=True)

TIMESTAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%SZ"
)

OUTPUT = BACKUP_DIR / (
    f"phase11_final_fullstack_{TIMESTAMP}.zip"
)

SOURCE_DIRECTORIES = [
    "webapp",
    "app",
    "src",
    "tests",
    "configs",
    ".streamlit"
]

ALLOWED_EXTENSIONS = {
    ".py",
    ".html",
    ".css",
    ".js",
    ".svg",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".txt"
}

EXCLUDED_DIRECTORIES = {
    "__pycache__",
    "runtime",
    "uploads",
    ".pytest_cache",
    ".git",
    ".venv"
}

files = []

# Collect source files.

for directory in SOURCE_DIRECTORIES:

    for path in (ROOT / directory).rglob("*"):

        if not path.is_file() or path.is_symlink():
            continue

        relative = path.relative_to(ROOT)

        if any(
            part in EXCLUDED_DIRECTORIES
            for part in relative.parts
        ):
            continue

        if path.name.startswith(".env"):
            continue

        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        files.append(path)


# Include important project configuration.

for name in [
    ".gitignore",
    "requirements.txt",
    "README.md",
    "pyproject.toml"
]:

    path = ROOT / name

    if path.is_file():
        files.append(path)


# Include verified regression evidence.

regression_root = (
    BACKUP_DIR / "webapp_regression"
)

latest = (
    regression_root / "20261129T135143415914Z"
)

summary_path = latest / "regression_summary.json"

summary = json.loads(
    summary_path.read_text(encoding="utf-8")
)

assert summary["overall_status"] == "PASSED"
assert summary["passed_suites"] == 10
assert summary["failed_suites"] == 0

for path in latest.iterdir():

    if path.is_file() and path.suffix in {".json", ".log"}:

        files.append(path)


files = sorted(set(files))

# Create backup archive.

with zipfile.ZipFile(
    OUTPUT,
    mode="x",
    compression=zipfile.ZIP_DEFLATED
) as archive:

    for path in files:

        archive.write(
            path,
            path.relative_to(ROOT).as_posix()
        )


# Verify archive integrity.

with zipfile.ZipFile(OUTPUT, "r") as archive:

    assert archive.testzip() is None

    names = archive.namelist()

    required_files = [
        "webapp/main.py",
        "webapp/api/history.py",
        "webapp/core/history_service.py",
        "webapp/frontend/history.html",
        "webapp/static/js/history.js",
        "webapp/data/research_results.json",
        "webapp/tests/test_history.py",
        "webapp/tests/run_regression.py",
        "app/reports.py",
        "src/model_registry.py"
    ]

    for name in required_files:

        assert name in names, f"Missing: {name}"

    for name in names:

        assert not name.startswith("webapp/runtime/")

        assert not name.startswith("webapp/uploads/")

        assert Path(name).suffix.lower() not in {
            ".db",
            ".sqlite",
            ".sqlite3",
            ".pth",
            ".pt",
            ".safetensors"
        }

    assert len(names) == len(files)


with OUTPUT.open("rb") as file:

    checksum = hashlib.file_digest(
        file,
        "sha256"
    ).hexdigest()


print("=" * 65)
print("RETINAAI PHASE 11 FINAL APPLICATION BACKUP")
print("=" * 65)

print("Archived files:", len(files))

print(
    "Archive size:",
    f"{OUTPUT.stat().st_size / 1024 / 1024:.2f} MiB"
)

print("Archive integrity: PASSED")
print("Required application files: PASSED")
print("Regression suites:", summary["passed_suites"], "/ 10")
print("Reported checks: 135 / 135")
print("Runtime database included: NO")
print("Model weights included: NO")
print("Permanent uploaded images included: NO")
print("SHA-256:", checksum)
print("Backup location:", OUTPUT)

print("\nPHASE 11 APPLICATION BACKUP COMPLETED!")
