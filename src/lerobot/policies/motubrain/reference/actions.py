# Adapted from shengshu-ai/Motubrain-2.0, commit 5338d43 (CC BY-NC-SA 4.0).
"""Transform controller coordinates to and from the public world-action model layout."""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812


def _cpu(value, dtype=torch.float32):
    return torch.as_tensor(value, dtype=dtype).detach().cpu()


def _rotation_from_quat(q):
    from scipy.spatial.transform import Rotation

    if not torch.allclose(q.norm(dim=-1), torch.ones_like(q[..., 0]), atol=1e-4, rtol=0):
        raise ValueError("expected unit XYZW quaternion")
    return torch.from_numpy(Rotation.from_quat(q.numpy()).as_matrix())


def _camera_rotation(transform, dtype):
    if transform is None:
        raise ValueError("camera-relative pose requires a base_from_camera extrinsic")
    matrix = _cpu(transform, dtype).double()
    if matrix.shape != (4, 4) or not matrix.isfinite().all():
        raise ValueError("camera_extrinsic must be a finite 4x4 transform")
    r = matrix[:3, :3]
    if not (
        torch.allclose(matrix[3], matrix.new_tensor([0, 0, 0, 1]), atol=1e-5)
        and torch.allclose(r.T @ r, torch.eye(3, dtype=r.dtype), atol=1e-4)
        and abs(r.det() - 1) < 1e-4
    ):
        raise ValueError("camera_extrinsic must be a rigid transform")
    return r


def _rotation_from_columns(values):
    x, y = values.split(3, dim=-1)
    x = F.normalize(x, dim=-1)
    y = y - (x * y).sum(-1, keepdim=True) * x
    if (x.norm(dim=-1) < 0.99).any() or (y.norm(dim=-1) < 1e-8).any():
        raise ValueError("predicted rot6d has degenerate basis columns")
    y = F.normalize(y, dim=-1)
    return torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=-1)


def _quaternion(matrix, method):
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    skew = matrix - matrix.mT
    signs = skew[:, [2, 0, 1], [1, 2, 0]]
    if method == "signed_sqrt":
        # Archived controllers recover each component separately from the diagonal.
        x, y, z = diagonal.unbind(-1)
        squared = torch.stack((1 + x - y - z, 1 - x + y - z, 1 - x - y + z, 1 + x + y + z), dim=-1)
        magnitude = squared.clamp_min(0).sqrt()
        vector = magnitude[:, :3].copysign(signs)
        return F.normalize(torch.cat((vector, magnitude[:, 3:]), dim=-1), dim=-1)
    # For a rotation R, the columns below are proportional to the XYZW
    # quaternion. Choosing its largest component is stable even at half turns.
    trace = diagonal.sum(-1)
    identity = torch.eye(3, dtype=matrix.dtype, device=matrix.device)
    block = matrix + matrix.mT + (1 - trace)[:, None, None] * identity
    upper = torch.cat((block, signs.unsqueeze(-1)), dim=-1)
    lower = torch.cat((signs, (1 + trace).unsqueeze(-1)), dim=-1)
    candidates = torch.cat((upper, lower.unsqueeze(1)), dim=1)
    pivot = candidates.diagonal(dim1=-2, dim2=-1).argmax(-1)
    rows = torch.arange(len(matrix), device=matrix.device)
    quat = F.normalize(candidates[rows, pivot], dim=-1)
    return torch.where(quat[:, 3:] < 0, -quat, quat)


def _pose(values, reference, camera, kind, decode, quaternion_method):
    xyz = values[:, :3].double()
    orientation = values[:, 3:].double()
    r = _rotation_from_columns(orientation) if decode else _rotation_from_quat(orientation)
    if kind != "eef_absolute":
        if reference is None or not reference.isfinite().all():
            raise ValueError("relative EEF requires a finite observed pose")
        origin = reference[:3].double()
        r0 = _rotation_from_quat(reference[3:].double())
        if kind == "eef_camera":
            c = _camera_rotation(camera, values.dtype)
            if decode:
                xyz, r = xyz @ c.T + origin, c @ r @ c.T @ r0
            else:
                xyz, r = (xyz - origin) @ c, c.T @ r @ r0.T @ c
        elif decode:
            xyz, r = xyz + origin, r0 @ r
        else:
            xyz, r = xyz - origin, r0.T @ r
    rotation = _quaternion(r, quaternion_method) if decode else torch.cat((r[:, :, 0], r[:, :, 1]), dim=-1)
    return torch.cat((xyz, rotation), dim=-1).to(values.dtype)


class RobotActionProfile:
    """Map controller fields in wire order into named model slices and back.

    A pose on the wire is XYZ + XYZW. Its model representation is XYZ followed
    by the first and second rotation matrix columns. Relative poses and joints
    use the current observation as a fixed reference for the whole chunk.
    A field with model_used=False holds its observed value on the robot wire.
    """

    def __init__(self, spec, model_dim, *, base_dir="."):
        self.model_dim = model_dim
        self.stats_files = []
        self.quaternion_method = spec.get("quaternion_method", "largest_component")
        if self.quaternion_method not in ("largest_component", "signed_sqrt"):
            raise ValueError("unknown output quaternion_method")
        self.fields = []
        self.wire_dim = 0
        self.active = torch.zeros(model_dim, dtype=torch.bool)
        relative = torch.zeros_like(self.active)
        reserved = torch.zeros_like(self.active)
        for field in spec["fields"]:
            kind = field["kind"]
            if kind not in {
                "linear",
                "relative",
                "eef_absolute",
                "eef_relative",
                "eef_camera",
            }:
                raise ValueError(f"unsupported robot field kind {kind!r}")
            pose = kind.startswith("eef_")
            width = 7 if pose else field["width"]
            start = field["model_offset"]
            stop = start + (9 if pose else width)
            if (
                type(start) is not int
                or type(width) is not int
                or width < 1
                or not 0 <= start < stop <= model_dim
            ):
                raise ValueError(f"invalid model slice for {field['name']!r}")
            index = slice(start, stop)
            if reserved[index].any():
                raise ValueError(f"overlapping robot field {field['name']!r}")
            model_used = field.get("model_used", True)
            if not isinstance(model_used, bool):
                raise ValueError("model_used must be a boolean")
            wire = slice(self.wire_dim, self.wire_dim + width)
            scale = field.get("wire_scale", 1.0)
            limits = field.get("wire_clip")
            if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
                raise ValueError("wire_scale must be positive and finite")
            if limits is not None and (
                not isinstance(limits, (list, tuple))
                or len(limits) != 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in limits)
                or limits[0] > limits[1]
            ):
                raise ValueError("wire_clip must specify finite ordered bounds")
            if kind != "linear" and (scale != 1 or limits is not None):
                raise ValueError("wire_scale and wire_clip apply only to linear fields")
            self.fields.append((kind, wire, index, model_used, scale, limits))
            self.wire_dim += width
            reserved[index] = True
            self.active[index] = model_used
            relative[index] = kind in {"relative", "eef_relative", "eef_camera"}
        if not self.fields:
            raise ValueError("action profile requires at least one controller field")
        self.prediction_only = torch.zeros_like(self.active)
        for index in spec.get("prediction_only_indices", []):
            if type(index) is not int or not 0 <= index < model_dim or reserved[index]:
                raise ValueError("invalid or overlapping prediction-only dimension")
            reserved[index] = True
            self.active[index] = True
            self.prediction_only[index] = True
            relative[index] = True
        for index in spec.get("absolute_prediction_only_indices", []):
            if type(index) is not int or not 0 <= index < model_dim or not self.prediction_only[index]:
                raise ValueError("absolute_prediction_only_indices must belong to prediction_only_indices")
            relative[index] = False
        self.center = torch.zeros(model_dim)
        self.scale = torch.ones(model_dim)
        self.normalized = torch.zeros_like(self.active)
        self.clip = None
        if "normalization" in spec:
            self._load_stats(spec["normalization"], relative, Path(base_dir))

    def _load_stats(self, settings, relative, base_dir):
        def read_stats(name):
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".json"):
                raise ValueError("Controller statistics must name a JSON file under assets/controller")
            self.stats_files.append(name)
            return json.loads((base_dir / name).read_text())

        if isinstance(settings, str):
            settings = read_stats(settings)
        bounds = None
        if "file" in settings:
            bounds = read_stats(settings["file"])[settings["embodiment"]]["action_norm"]
        epsilon = settings.get("epsilon", 1e-3)
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("normalization epsilon must be positive")
        self.center, self.scale, self.normalized = self._stats(settings, bounds, relative, epsilon)
        self.clip = settings.get("clip")
        if self.clip is not None and (len(self.clip) != 2 or not self.clip[0] <= self.clip[1]):
            raise ValueError("normalization clip must be [minimum, maximum]")

    def _stats(self, settings, bounds, relative, epsilon):
        if bounds is not None:
            scopes = []
            for name in ("global", "stepwise"):
                data = bounds[name][settings.get("quantile", "q99")]
                low = _cpu(data["action_min"])
                high = _cpu(data["action_max"])
                if (
                    low.shape != high.shape
                    or low.ndim != (1 if name == "global" else 2)
                    or low.size(-1) != self.model_dim
                ):
                    raise ValueError(f"invalid {name} quantile bounds")
                mask = torch.as_tensor(data.get("mask", True), dtype=torch.bool)
                scopes.append(((low + high) / 2, (high - low) / 2, mask))
            center, scale, mask = [
                torch.where(relative, step, glob) for glob, step in zip(*scopes, strict=True)
            ]
        else:
            center = _cpu(settings["center"])
            scale = _cpu(settings["scale"])
            mask = torch.as_tensor(settings.get("mask", True), dtype=torch.bool)
        if center.shape != scale.shape or center.ndim not in (1, 2) or center.size(-1) != self.model_dim:
            raise ValueError("normalization constants must have equal shape [D] or [steps,D]")
        if not (center.isfinite().all() and scale.isfinite().all()) or (scale < 0).any():
            raise ValueError("normalization constants must be finite with nonnegative scale")
        enabled = self.active & mask & (scale >= epsilon)
        return torch.where(enabled, center, 0.0), torch.where(enabled, scale, 1.0), enabled

    def valid_mask(self, steps):
        return self.active.expand(steps, -1).clone()

    def _affine(self, x, decode):
        center, scale, mask = self.center, self.scale, self.normalized
        if center.ndim == 2:
            if x.size(0) > center.size(0):
                raise ValueError("action chunk exceeds the calibrated statistics horizon")
            center, scale, mask = center[: len(x)], scale[: len(x)], mask[: len(x)]
        if decode:
            return x * scale + center
        x = (x - center) / scale
        return x if self.clip is None else torch.where(mask, x.clamp(*self.clip), x)

    def encode_constraint(self, actions, *, state=None, camera_extrinsic=None):
        """Pack FP32 controller commands, including the normalized model-only slots."""
        return self._convert(actions, None, state, camera_extrinsic, decode=False)

    def decode(self, actions, valid, *, state=None, camera_extrinsic=None):
        return self._convert(actions, valid, state, camera_extrinsic, decode=True)

    def _convert(self, actions, valid, state, camera, *, decode):
        x = _cpu(actions)
        width = self.model_dim if decode else self.wire_dim
        if x.ndim != 2 or x.size(1) != width:
            raise ValueError(f"expected actions shaped [steps,{width}]")
        valid = torch.ones_like(x, dtype=torch.bool) if valid is None else torch.as_tensor(valid).cpu()
        if valid.dtype != torch.bool or valid.shape != x.shape:
            raise ValueError("action validity must be a boolean mask shaped like actions")
        if state is not None:
            state = _cpu(state)
            if state.shape != (self.wire_dim,):
                raise ValueError(f"expected observed state shaped [{self.wire_dim}]")
        out = x.new_zeros((len(x), self.wire_dim if decode else self.model_dim))
        mask = torch.zeros_like(out, dtype=torch.bool)
        if decode:
            x = self._affine(x, True)
        else:
            mask[:, self.prediction_only] = True
        for kind, wire, model, model_used, scale, limits in self.fields:
            ref = None if state is None else state[wire]
            if not model_used:
                if decode and ref is not None:
                    finite = ref.isfinite()
                    out[:, wire] = torch.where(finite, ref, 0.0)
                    mask[:, wire] = finite
                continue
            src, dst = (model, wire) if decode else (wire, model)
            values, flags = x[:, src], valid[:, src]
            if not flags.any():
                continue
            if not values[flags].isfinite().all():
                raise ValueError("valid action entries must be finite")
            if kind.startswith("eef_"):
                rows = flags.all(1)
                if not torch.equal(rows, flags.any(1)):
                    raise ValueError("all coordinates of an EEF pose must share validity")
                out[rows, dst] = _pose(values[rows], ref, camera, kind, decode, self.quaternion_method)
                mask[rows, dst] = True
            else:
                if limits is not None and not decode:
                    values = values.clamp(*limits)
                if scale != 1:
                    values = values * scale if decode else values / scale
                if limits is not None and decode:
                    values = values.clamp(*limits)
                if kind == "relative":
                    if ref is None or not ref[flags.any(0)].isfinite().all():
                        raise ValueError("relative joints require finite observed positions")
                    values = values + ref if decode else values - ref
                out[:, dst] = torch.where(flags, values, 0.0)
                mask[:, dst] = flags
        if not decode:
            out = self._affine(out, False).masked_fill(~mask, 0.0)
        return out, mask
