"""Read USB/V4L2 identity without opening or streaming a camera."""

from pathlib import Path

import yaml


def identity(device: str) -> dict:
    selected = Path(device)
    if not selected.exists():
        raise ValueError("Camera path not present: " + device)
    node = selected.resolve()
    entry = Path("/sys/class/video4linux") / node.name
    if not entry.exists():
        raise ValueError("Not a V4L2 camera node: " + device)
    usb = None
    device_path = (entry / "device").resolve()
    for parent in (device_path, *device_path.parents):
        if (parent / "idVendor").exists():
            usb = parent
            break
    result = {
        "selected_path": device,
        "resolved_node": str(node),
        "v4l2_name": (entry / "name").read_text().strip(),
    }
    if usb:
        result.update(
            {
                key: (usb / key).read_text().strip()
                for key in ["idVendor", "idProduct", "manufacturer", "product", "serial"]
                if (usb / key).exists()
            }
        )
        result["usb_port"] = usb.name
    return result


def inventory() -> list[dict]:
    result = []
    for entry in sorted(Path("/sys/class/video4linux").glob("video*")):
        try:
            item = identity("/dev/" + entry.name)
        except ValueError:
            continue
        item["stable_paths"] = []
        for folder in ["/dev/v4l/by-id", "/dev/v4l/by-path"]:
            for p in sorted(Path(folder).glob("*")):
                if str(p.resolve()) == item["resolved_node"]:
                    item["stable_paths"].append(str(p))
        result.append(item)
    return result


def require_unambiguous_path(device: str, item: dict) -> None:
    if device.startswith("/dev/video"):
        raise ValueError("Use /dev/v4l/by-path/... or a unique /dev/v4l/by-id/...; video numbers can change")
    identical = [
        x
        for x in inventory()
        if (x.get("idVendor"), x.get("idProduct")) == (item.get("idVendor"), item.get("idProduct"))
    ]
    serial_ports = {x.get("usb_port") for x in identical if x.get("serial") == item.get("serial")}
    if "/by-id/" in device and len(serial_ports) > 1:
        raise ValueError(
            "Two identical cameras without serials: select a /dev/v4l/by-path/ port for this role"
        )


def local_camera_paths(path: Path | None = None) -> dict[str, str]:
    """Optional machine-local V4L2 roles. A single role explicitly disables the other."""
    if path is None:
        path = Path.home() / "Work/DualArmLab/data/calibration/camera_ports.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw or not set(raw) <= {"top", "wrist"}:
        raise ValueError(f"{path} 只能包含 top 或 wrist 机位路径")
    for device in raw.values():
        if (
            not isinstance(device, str)
            or Path(device).parent != Path("/dev/v4l/by-path")
            or not device.endswith("-video-index0")
        ):
            raise ValueError(f"{path} 需要真实的 /dev/v4l/by-path/...-video-index0 路径")
    if len(set(raw.values())) != len(raw) or len({Path(d).resolve() for d in raw.values()}) != len(raw):
        raise ValueError("两路指向同一相机，请核对设备路径")
    return dict(raw)
