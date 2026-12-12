import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.measure_quality import save_report

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "eval/cases.v1.jsonl"
DEFAULT_BASELINE = ROOT / "eval/baseline.v1.json"
DEFAULT_MODEL = ROOT / "models/model.bin"
INPUT_FILES = {"cases": "cases.jsonl", "baseline": "baseline.json", "model": "model.bin"}


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fingerprint(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def code_lineage() -> dict:
    sources = {}
    for package in ("bank_reco", "pipeline", "dags"):
        for path in sorted((ROOT / package).glob("*.py")):
            normalized = path.read_bytes().replace(b"\r\n", b"\n")
            sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(normalized).hexdigest()

    commit = os.environ.get("BANK_RECO_CODE_COMMIT")
    if not commit:
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None

    feature_files = {path: sources[path] for path in ("bank_reco/features.py", "bank_reco/data.py")}
    return {
        "git_commit": commit,
        "source_sha256": fingerprint(sources),
        "preprocessing_version": fingerprint(feature_files),
    }


def prepare(work_dir: Path, cases: Path, baseline: Path, model: Path, *, negative_control: bool) -> dict:
    sources = {"cases": cases, "baseline": baseline, "model": model}
    checksums = {name: sha256(source) for name, source in sources.items()}
    manifest = {
        "inputs_sha256": checksums,
        "negative_control": negative_control,
        **code_lineage(),
    }
    manifest["prepared_id"] = fingerprint(manifest)

    inputs = work_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        target = inputs / INPUT_FILES[name]
        if target.is_file() and sha256(target) == checksums[name]:
            continue
        with NamedTemporaryFile(dir=inputs, delete=False) as temporary:
            pending = Path(temporary.name)
        try:
            shutil.copyfile(source, pending)
            if sha256(pending) != checksums[name]:
                raise ValueError(f"Вход {name} изменился во время подготовки.")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    save_report(manifest, work_dir / "prepared.json")
    return manifest


def prepared_inputs(work_dir: Path) -> tuple[dict, dict[str, Path]]:
    manifest = json.loads((work_dir / "prepared.json").read_text(encoding="utf-8"))
    identity = {key: value for key, value in manifest.items() if key != "prepared_id"}
    if fingerprint(identity) != manifest["prepared_id"]:
        raise ValueError("Контрольная сумма манифеста подготовки не совпадает.")
    if any(manifest[key] != value for key, value in code_lineage().items()):
        raise ValueError("Версия кода изменилась после подготовки входов.")

    paths = {name: work_dir / "inputs" / filename for name, filename in INPUT_FILES.items()}
    if {name: sha256(path) for name, path in paths.items()} != manifest["inputs_sha256"]:
        raise ValueError("Входы изменились после подготовки.")
    return manifest, paths
