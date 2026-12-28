# Unified KV cache

This module contains an inference-time optimisation for vision-language-action policies: when more
than one consumer needs the same frame's prefix — the action head, and a text query about what the
robot is looking at — the prefix is built once and shared, with the action head at top priority.

**Note**: this is not a policy. It is an opt-in wrapper around one, and it changes nothing unless
you submit text. User guide and measured numbers:
**[docs/source/unified_cache.mdx](../../../../docs/source/unified_cache.mdx)**.

```python
from lerobot.inference import UnifiedCachePolicy

policy = UnifiedCachePolicy(policy)
action = policy.select_action(batch)                            # publishes this frame's prefix
request = policy.submit_text(prompt_ids, max_new_tokens=32)     # reads that same prefix
policy.tick()                                                   # text runs between decisions
```

---

## Module map

| File                        | What it owns                                                                                                           |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `prefix_store.py`           | `PrefixStore`: versioned, reference-counted prefix KV, so a reader survives the next frame.                            |
| `text_decode.py`            | `TextRequest` and `decode_one`: one greedy token over a prefix somebody else built.                                    |
| `worker.py`                 | `UnifiedCacheWorker`: the schedule — actions first, then text round-robin, preemptible per token.                      |
| `modeling_unified_cache.py` | `UnifiedCachePolicy`: the wrapper, the action queue, the publish point.                                                |
| `adapter.py`                | `UnifiedCacheAdapter`: the three-method boundary to a policy (`prefill`, `run_action`, `text_step`), and its registry. |
| `adapters/pi05.py`          | `PI05UnifiedCacheAdapter`: the boundary for π₀.₅, built from the policy's own `sample_actions` pieces.                 |

Nothing above `adapter.py` knows which policy it is sharing, which is what makes this a framework
feature rather than a patch to a single policy.

## The schedule

`worker.tick()` runs every pending action, then at most `text_token_budget` text tokens
round-robin, re-checking the action queue after **every token**. Two modes:

| Mode                 | Who ticks       | What it is for                                                                                                                 |
| -------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| inline (default)     | the caller      | deterministic; text advances only when the control loop asks, in the gap between frames                                        |
| threaded (`start()`) | a worker thread | text runs in the gaps by itself, and an action can arrive _mid-token_ — which is the only state where preemption is observable |

One worker, not two streams: priority needs a single point of admission, and two threads
submitting to one accelerator queue is the interleaving that makes an action wait. In threaded mode
`reset()` and `to()` run on that same worker, between tokens; a request whose decode raises ends
with the exception on `request.error` and the schedule continues; and the caller's autocast state
travels with each decision and the text that reads its prefix.

## License

Apache 2.0, consistent with the LeRobot project.
