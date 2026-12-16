"""Independent numbered calibration rounds inside the project's picture folder."""

import re
import shutil
from pathlib import Path

from .board import BOARD_PATH, printed_center_distance
from .core import camera_role, digest, init_session, read_yaml, write_yaml


def round_number(path: Path) -> int | None:
    match = re.fullmatch(r"第([0-9]+)次标定", path.name)
    return int(match[1]) if match else None


def select_round(collection: Path, number: int | None = None) -> Path:
    collection = collection.expanduser().resolve()
    if number is not None:
        if number < 1:
            raise ValueError("Round number must be positive")
        path = collection / f"第{number:03d}次标定"
    else:
        pointer = collection / "current_round.yaml"
        if not pointer.exists():
            raise ValueError("No calibration round yet; start capture --purpose intrinsics first")
        record = read_yaml(pointer)
        name = record.get("directory")
        if not isinstance(name, str) or Path(name).name != name or round_number(Path(name)) is None:
            raise ValueError("Invalid current round directory")
        path = collection / name
    path = path.resolve()
    if path.parent != collection or not (path / "setup.yaml").is_file():
        raise ValueError("Calibration round missing or outside picture folder")
    setup = read_yaml(path / "setup.yaml")
    if setup.get("round_number") != round_number(path):
        raise ValueError("Round identity mismatch")
    return path


def create_round(collection: Path, template_root: Path) -> Path:
    """Copy acquisition settings only; never carry fitted parameters or measurements."""
    collection = collection.expanduser().resolve()
    template_root = template_root.expanduser().resolve()
    if any((p / ".git").exists() for p in (collection, *collection.parents)):
        raise ValueError("Personal calibration pictures must be outside the Git repository")
    template = read_yaml(template_root / "setup.yaml")
    if template.get("synthetic") or template.get("board_sha256") != digest(BOARD_PATH):
        raise ValueError("New real round requires a current real-camera settings template")
    collection.mkdir(parents=True, exist_ok=True)
    numbers = [number for path in collection.iterdir() if (number := round_number(path)) is not None]
    number = max(numbers, default=0) + 1
    path = collection / f"第{number:03d}次标定"
    init_session(
        path,
        template.get("block_top_height_mm"),
        template.get("box_rim_height_mm"),
        printed_center_distance(template),
        role=camera_role(template),
    )
    setup = read_yaml(path / "setup.yaml")
    setup["camera_device"] = template["camera_device"]
    setup.update(round_number=number, image_layout="numbered_round")
    measurement_name = template.get("print_measurement_record")
    if (
        isinstance(measurement_name, str)
        and Path(measurement_name).name == measurement_name
        and (template_root / measurement_name).is_file()
    ):
        shutil.copy2(template_root / measurement_name, path / measurement_name)
        setup["print_measurement_record"] = measurement_name
    write_yaml(path / "setup.yaml", setup, archive=True)
    write_yaml(collection / "current_round.yaml", {"directory": path.name}, archive=True)
    return path
