# Inter-frame KV cache reuse

This module contains an inference-time optimisation for vision-language-action policies: between
two consecutive decisions, cameras that did not move are not re-encoded, and a prefix whose inputs
are all unchanged is not rebuilt.

**Note**: this is not a policy. It is an opt-in wrapper around one, and it is off unless you ask
for it. User guide, measured numbers, threshold calibration and the roadmap for the other VLA
families: **[docs/source/kv_reuse.mdx](../../../../docs/source/kv_reuse.mdx)**. Supported today: π₀.₅ and SmolVLA.

```python
from lerobot.inference import KVReuseConfig, KVReusePolicy

policy = KVReusePolicy(policy, KVReuseConfig(reuse_mode="exact"))
```

---

## Module map

| File                        | What it owns                                                                                              |
| --------------------------- | --------------------------------------------------------------------------------------------------------- |
| `configuration_kv_reuse.py` | `KVReuseConfig`: the mode, the per-camera thresholds, the refresh and verification intervals.             |
| `frame_check.py`            | "Did this camera move?" — exact buffer compare, then a per-patch noise gate.                              |
| `planner.py`                | `ReuseLevel`: how much of the call the frame check permits skipping.                                      |
| `cache.py`                  | Per-camera vision features, plus the most recently built prefix KV.                                       |
| `modeling_kv_reuse.py`      | `KVReusePolicy`: the wrapper, the action queue, the bookkeeping, `KVReuseStats`.                          |
| `adapter.py`                | `KVReuseAdapter`: the boundary between the reuse machinery and any one policy, plus the adapter registry. |
| `adapters/`                 | One adapter per supported policy. Imported lazily, so a policy's optional dependencies stay optional.     |

Nothing above `adapter.py` knows which policy it is reusing, which is what makes this a framework
feature rather than a patch to a single policy. Supporting a new one means writing a
`KVReuseAdapter` and calling `register_kv_reuse_adapter`; see
[the docs](../../../../docs/source/kv_reuse.mdx#supporting-another-policy).

## Reuse levels

| Level  | Vision tower | Prefix forward | Action head |
| ------ | ------------ | -------------- | ----------- |
| `L0`   | skipped      | skipped        | runs        |
| `L1`   | skipped      | runs           | runs        |
| `FULL` | runs         | runs           | runs        |

Reuse is per call, not per camera: one camera that moved re-encodes all of them. A VLA runs its
vision tower as a single batched call over every camera, so re-encoding a subset trades one large
call for several small ones, which measured slower than the call it replaces.

## License

Apache 2.0, consistent with the LeRobot project.
