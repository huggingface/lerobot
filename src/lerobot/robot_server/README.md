# Robot server: implementation and design reference

This is the engineering reference for the robot server: its behavior, ownership boundaries, data contracts and design tradeoffs. The [future work](#10-future-work) section lists what is not built yet; it does not describe implemented behavior.

For installation, commands and the client calls, start with the [user guide](../../../docs/source/robot_server.mdx). For implementation details, follow the source links in each section.

## 1. Product contract

One server process holds one robot and gives it to one client at a time. The client, such as an agent, a notebook or a test, asks for observations, joint moves, end-effector moves, policy runs and episodes. Only the server talks to the hardware. It checks every request against the operator's limits, sends one position target per control step, and records each episode.

The objectives are:

- no client can command a target outside the operator's limits or faster than a joint's speed limit;
- the robot holds still while the client thinks, and stops when the client leaves;
- every attempt is recorded, failed ones included, with a verdict the server decides;
- the same calls work on a real robot and a simulated one.

It is not a hard-real-time controller: the loop is Python, and a slow robot call, IK plan or policy step delays the tick. It does not protect the robot from a process on the same computer that opens the motor port itself. It serves one client at a time and has no reconnection: a client that comes back opens a new session.

### Robot server versus remote inference

|                         | Robot server                                                  | Remote inference                      |
| ----------------------- | ------------------------------------------------------------- | ------------------------------------- |
| Serves                  | The robot, to a client                                        | A policy, to the robot's computer     |
| Holds the hardware      | `lerobot-robot-server`                                        | `lerobot-rollout` on the robot's side |
| Decides the next target | The client's move, or the server's own policy in `run_policy` | The policy server's action chunks     |
| Unit of work            | A whole move, answered once the robot settles                 | An action chunk                       |
| Shared with the other   | `transport.protocol` envelope and codec, `transport.zenoh`    | Same                                  |

## 2. Ownership and package boundaries

```mermaid
flowchart LR
  subgraph AgentProcess[Agent process]
    A[Agent code] --> C[RobotClient]
  end
  C <--> Z[Zenoh transport]
  subgraph ServerProcess[Robot server process]
    Z <--> L[Control loop: RobotServer.serve]
    L <--> R[Robot or SimRobot]
    L --> P[MotionPlanner]
    L --> I[SyncInferenceEngine]
    L --> D[(LeRobotDataset)]
  end
```

| Component                                                       | Responsibility                                                                                                | Must not own                               |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [`robot_server.server`](server.py)                              | Config, admission, limits, joint paths, settling, policy clipping, episodes, verdicts and recording           | IK, path solving or policy internals       |
| [`robot_server.client`](client.py)                              | `RobotClient`: one session, one query per call, the client's presence token                                   | Retries, robot state or a torch dependency |
| [`robot_server.protocol`](protocol.py)                          | Protocol version, key prefixes, statuses and outcomes shared by both sides                                    | Behavior                                   |
| [`model.motion_planning`](../model/motion_planning.py)          | `MotionPlanner`: straight-line end-effector path, IK at every step, end-effector pose                         | Sending, timing or session state           |
| [`robots`](../robots/robot.py)                                  | Real and simulated robots, `supports_position_hold`, `start_episode` and `episode_ended` in `robots/utils.py` | Limits or sessions                         |
| [`inference`](../inference/__init__.py)                         | `SyncInferenceEngine`: the policy with its saved processors                                                   | Limits                                     |
| [`transport`](../transport/zenoh.py)                            | Envelope codec, queries and liveliness                                                                        | Robot decisions                            |
| [`lerobot_robot_server.py`](../scripts/lerobot_robot_server.py) | Parse the config, register robots and cameras, turn SIGINT and SIGTERM into a clean stop                      | Server behavior                            |

`lerobot.robot_server` exports only the client and the protocol. `RobotClient` imports neither torch nor the server, so an agent installs it with the `remote` extra alone.

### Threads

One thread runs `serve`. At every step it answers pending queries (up to 8 per channel), watches the client's presence, then observes, sends a target and records, in that order. Only this thread touches the robot, the dataset, the planner and the policy, so the server state has no locks. `stop()` is the only method meant for another thread: it sets an event.

A move does not block the loop. Its query stays open as a `PendingQuery`, and the loop answers it when the move ends. On the client, `stop` from another thread is a separate query that ends the move.

The cost is that everything runs inside the control step: planning a `move_to`, a policy's inference, saving an episode. A late step restarts the schedule rather than rushing to catch up.

## 3. Startup and admission

`RobotServerConfig.__post_init__` loads the policy config from `--policy.path` and checks the settings:

- limits are finite, with `min < max` and a positive `max_velocity` and `tolerance`;
- the end effector names only limited actions;
- recording has a `repo_id`.

`serve` then starts in this order. A failure at any step stops the server before it advertises itself.

1. Open the transport.
2. Check the robot (`_check_robot`):
   - the control rate is one it accepts (`check_control_rate`);
   - it declares `supports_position_hold`;
   - every action is observed as a float under the same name;
   - it has exactly one limit per action.
3. Build the `MotionPlanner`, if there is an end effector. It narrows the URDF's joint limits to the operator's.
4. Load the policy, if there is one. Its cameras must be a subset of the robot's, and its state and action shapes must match.
5. Connect the robot with `calibrate=False`, and refuse an uncalibrated one: the server never prompts.
6. Create the dataset.
7. Declare the `describe` and instance queryables and the instance's alive token, log `Serving …`, and set `ready`.

A client calls `describe` to learn the instance ID, then `open` on that instance. `open` is refused with `BUSY` while another session exists, and with `EXECUTION` after a fault. Otherwise the server:

- observes the robot and sets the target to the measured state, so the robot holds where it is;
- creates a session ID and subscribes to the client's liveliness;
- declares the session's alive token.

The client then declares its `client_alive` token. If that token does not appear within `initial_presence_timeout_s`, the server closes the session.

## 4. One control step

```mermaid
sequenceDiagram
  participant C as RobotClient
  participant L as Control loop
  participant R as Robot
  C->>L: move_joints / move_to / run_policy
  L->>L: Check limits, plan the whole path
  L-->>C: rejected (nothing moved)
  loop Every 1/fps
    L->>R: get_observation
    L->>R: send_action(next point, policy action or last target)
    L->>L: Record the frame, check settling
  end
  L-->>C: completed with outcome, state and pose
```

`_step` runs while a session is open, the server is not faulted, and the robot is not a simulated one waiting between moves:

1. Observe a real robot, and number the observation (`observation_id`, wall-clock `timestamp`). A simulated robot is not observed here: its state changes only on `send_action`, so the reading taken after the last action is still current.
2. If the environment ended the episode, end the move or run with `episode_end`. Nothing is sent or recorded.
3. Pick the target: the policy's action during a run, the next point during a move, otherwise the last target again.
4. Check it (`_check_target`): every joint present, finite, within its limits, and within one control step of the previous target at `max_velocity`. A target that fails is never sent: the step raises, which is a fault. Every path that sets the target goes through this check.
5. Send it. Keep the action `send_action` returned as `sent`, since a driver may clamp the target, and record the frame with it. Count the step of a policy run.
6. On a simulated robot, observe the state this action produced. If the action ended the episode (success, failure or truncation), end the move or run with `episode_end` now: the episode's end wins over settling and over the run's time limit.
7. End the run with `time_limit` once its steps are used, or check whether the robot has settled once the last point is sent.

So a simulated move or run replies with the state after its last action. A real robot's reply carries the latest observation, taken at the start of the step that resolved it. The observation after an episode's last action is in the reply, never in the dataset: each frame pairs an observation with the action sent after it, and its `frame_index` is `None` until a later action records it.

Timing guarantees:

- **Stop is cooperative.** `stop` is handled between control steps on the single control thread, so the action of the current step is sent first.
- **`max_s` counts control steps.** A run lasts `round(max_s × fps)` steps, however long each step takes.
- **The move deadline is checked while settling.** `timeout_s` bounds the trajectory's length before the move starts, and the time spent settling after it.

Any exception in the step is a fault (see [section 7](#7-faults-disconnects-and-shutdown)). Without a session the loop sends nothing, and the robot keeps whatever its driver last received.

## 5. Moves and policy runs

`open` and `start_episode` are refused (`INCOMPATIBLE`) while a measured joint is outside its limits by more than its `tolerance`, naming the joint and its position: holding it would send a target outside the limits, or pull it back at full speed. Move it inside by hand. A joint sent to a limit can settle past it by up to its tolerance, as it can settle short of any target: it is held at the limit (`_held_state`). A move whose trajectory is longer than `timeout_s` is rejected before any point is built, and a `move_to` gripper target outside its limit is rejected before planning.

Replies keep three things apart: `target`, what the server asked for; `sent`, what the driver reports it sent; and `state`, where the joints are. Recorded actions are `sent`.

### Joint moves

`_start_move_joints` checks that each target is a known action, finite and inside `[min, max]`. The path goes linearly from the **target held**, not the measured state, to the goal. It has enough steps that no joint exceeds its `max_velocity`, so all joints arrive together. A move longer than `timeout_s` at the speed limits is rejected before it starts.

### End-effector moves

`MotionPlanner.plan_cartesian_path` plans the whole path before the first point is sent:

1. Reject a goal outside `end_effector_bounds`.
2. Find the number of steps from the distance and `max_linear_velocity`, and the rotation and `max_angular_velocity`.
3. At each step, interpolate the pose with `placo.interpolate_frames` (straight line, shortest rotation). Solve the IK from the previous step's joints, and reject the path if a step misses its point by more than `position_tolerance_m`. Arms with 6 joints or more must also be within 2° of the orientation.
4. If a joint would exceed its `max_velocity`, solve again with more steps, up to 4 times. Still too fast means the IK jumped between solutions, and the move is rejected.

The server then adds the gripper. If the gripper needs more steps than the arm, the arm holds its goal meanwhile. Finally, every point is checked against the joint limits.

### Settling and outcomes

Once the last point is sent, the server compares each observation with the previous one. A joint is still when it moves slower than 5% of its `max_velocity`. After 3 steps with every joint still, `_settle` returns:

- `reached`, when every joint is within its `tolerance` of the target and, after `move_to`, the end effector is within `position_tolerance_m` of its goal;
- `contact`, when only gripper joints are short (by name: the action contains `gripper`);
- `blocked`, when another joint is short, or when every joint is within tolerance but the end effector is not: joints a few degrees short can leave it a centimetre off. The reason lists each joint and its distance, or the end effector's distance.

If the robot is still moving when `timeout_s` runs out, the outcome is `timed_out`. Every completed reply carries the state, the target, the observation reference and, with an end effector, the pose and `error_m` from the goal.

### Policy runs

The policy runs on the control thread through `SyncInferenceEngine`, one action per step. Each run starts with `reset()` and `set_task(instruction or episode task)`, so nothing queued by an earlier run is sent. A raw action that is not finite is a fault, never clipped. Each other action is clipped to the joint's `[min, max]`, and to one step of `max_velocity` from the previous target. A run lasts `round(max_s × fps)` steps, then ends with `time_limit`, or earlier with `episode_end`. Moves and runs never overlap: a new one is rejected while one is active.

### Stop

`stop` ends the active move or run with `cancelled`, observes, and replies `{"cancelled": bool, "observation_id": int}`. The robot holds the last target sent: it does not slow down along the path.

A move or run may carry the `observation_id` it was planned on (`_stale_plan`). The server rejects it if a stop or a reset came after that observation: the first observation after the last `stop` or `start_episode` with `reset` is the oldest a move may be planned on. A `stop` that arrives before a move planned on an older observation therefore leaves that move unrun, whatever order the client's threads send them in. It also rejects an `observation_id` the server has not made yet. A move without `observation_id` is not checked. A continued episode (`reset` false) keeps the world, so it does not invalidate plans.

## 6. Episodes and recording

`start_episode(task, seed, task_id, reset)` is refused while an episode or a move is active. A `seed` is refused on a real robot. A `task_id` must name the sim's own task, the descriptor's `task_id` (`<suite>/<task ID>`); a real robot has none. A recording sim requires it, so its dataset holds only judged episodes. The server then:

1. resets a simulated robot through `robots.utils.start_episode`, to the seed if given, unless `reset` is false;
2. observes, and sets the target to the measured state;
3. returns a new `episode_id`, `reset`, the `task` recorded, the `task_id` the attempt is judged on, and the `scene` a simulated robot reset to: environment, task ID and seed.

A judged episode may leave `task` out: the server then records the instruction the sim's environment gives its own task (`latest.task`), and returns it as `task`, so a client can run the sim's task without knowing its text.

With `reset` false, a simulated robot continues from where the last episode left it, so an interactive session can give it one task after another. A continued episode is never judged: the checker judges its task from a reset only, so it takes no `task_id` and no `seed`, and a recording sim refuses it. It is also refused once the environment has ended its episode (terminated or truncated): an environment is not stepped past its end. Only this refusal carries `details: {"reason": "reset_required"}`, so a client starts from a reset for it and reports every other `INCOMPATIBLE`. Error replies carry the `details` of the `ProtocolError` that caused them. The environment's step limit keeps counting across continued episodes. A real robot never resets, so `reset` only records what the client asked for.

While an episode is active and a dataset is configured, every step adds one frame: the observation, the action `send_action` returned, the task, and for a simulated robot `success` set to false. Frame _k_ is written when frame _k + 1_ arrives. The last frame waits for `end_episode`, which writes the verdict on it and saves the episode. An episode with no frame is cleared instead. A reply's `frame_index` is the frame that holds its observation.

Between moves, the loop does what the robot's physics does (`waits_for_client` in the descriptor):

| Robot     | What the loop does between moves                                                             |
| --------- | -------------------------------------------------------------------------------------------- |
| Real      | Steps: observes, sends the held target and records, since the world keeps running            |
| Simulated | Nothing: the simulation advances only on `send_action`, so it waits, as in `lerobot-rollout` |

The server decides the verdict (`_verdict`):

- **The sim's own task**, started with its `task_id`: `success` is the environment's `is_success` and `progress` its reward, whatever the client claims (`source: "environment"`).
- **Anything else**, free text on a simulated robot and every attempt on a real robot: `success` and `progress` are `None` (`source: "unverified"`). A real robot's dataset has no `success` column, so an unknown verdict is never written as a failure.

`check` returns the verdict of the active episode and the sim's step metrics (`checks`, e.g. which of its task's conditions hold) without ending it (`_check`), so a client can test a claim of success while the episode is live. For an unjudged episode the verdict is unverified and `checks` is empty. Without an active episode, `check` is `INCOMPATIBLE`.

The server never reads the task text. The `claim` is stored apart from the verdict. After the environment ends the episode, moves are rejected until `end_episode`.

`end_episode` takes the `episode_id`. Every end (`_end_episode`) builds one result: the `episode_id`, the verdict, the claim, `ended_by` (`client`, `fault` or `session_closed`), `episode_index`, `frames` and `save_error`. The server keeps the last result with its session until the next `start_episode`. An `end_episode` for that episode returns it, so a client still gets the result after a fault ended the episode or after a lost reply, and the episode is saved once. Any other `episode_id` is `INCOMPATIBLE`. A save that raises sets `save_error`, leaves `episode_index` `None` and clears the episode buffer, so the next episode starts clean.

## 7. Faults, disconnects and shutdown

| Event                                                                                             | What the server does                                                                                                                                                                                                                |
| ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A robot call, the policy or the target check raises during a step                                 | Latches `fault`, answers the active move with `fault`, saves the episode with no claim (`ended_by: fault`). Then it sends nothing and refuses `open`, moves and `observe` until it restarts; `end_episode` still returns the result |
| The client's liveliness token disappears, presence events are dropped, or the token never appears | `_close_session`: cancels the move, saves the episode with no claim (a failure on a real robot), frees the robot. The robot keeps its last target                                                                                   |
| The client calls `close`                                                                          | Same as above                                                                                                                                                                                                                       |
| SIGINT or SIGTERM                                                                                 | Closes the session, disconnects the robot with its driver's semantics, finalizes the dataset, pushes it if configured and it has episodes, closes the transport                                                                     |

The shutdown steps run in nested `finally` blocks, so a failure in one still runs the next.

## 8. Sessions, transport and wire compatibility

| Key                                                     | Use                                            |
| ------------------------------------------------------- | ---------------------------------------------- |
| `lerobot/robot/v3/{name}/describe`                      | Robot descriptor, from any client              |
| `…/{name}/instances/{instance}/open`                    | Take the robot                                 |
| `…/{name}/instances/{instance}/alive`                   | The server process is up                       |
| `…/instances/{instance}/sessions/{session}/{operation}` | `observe`, moves, `stop`, episodes and `close` |
| `…/sessions/{session}/alive` and `…/client_alive`       | Each side's presence                           |

- **Version in the key.** `PROTOCOL_VERSION` is part of every key, so a client and a server of different versions never see each other.
- **Instance and session IDs.** The instance ID changes at every start, so a client from before a restart gets `STALE`. Every session operation checks the session ID.
- **Request IDs.** The server keeps the last 128 replies by session and request ID, and resends a reply when a request repeats. It also keeps a digest of each request's key and body, and refuses (`MALFORMED`) a request ID sent again with other arguments. A repeat of the active move's request takes over its pending query. `RobotClient` makes a new ID for every call and never retries, so today this protects only other clients that resend.
- **Errors versus results.** A malformed or refused request is a `ProtocolError` (`STALE`, `BUSY`, `MALFORMED`, `INCOMPATIBLE`, `UNSUPPORTED`, `EXECUTION`), which the client raises. A move's `rejected`, `cancelled` and `fault` are results, returned as data.
- **Timeouts.** A request's reply may take `max_move_s` plus 30 s, which covers saving an episode. A move or policy run replies after its last step, however long its steps take: a sim steps slower than real time while it renders, records or runs a policy. The client bounds that wait with `reply_timeout_s`, in wall-clock seconds, by default the move's `timeout_s` or the run's `max_s` plus its own `timeout_s`. After a timeout the move may still run: `stop` ends it.
- **Payloads.** Messages are capped at 32 MiB by default. Camera images travel uncompressed.
- **Security.** The server listens on `tcp/127.0.0.1:7450` by default. TLS and access control come from a Zenoh configuration file.

## 9. Engineering decisions to preserve

| Decision                                                 | Reason and accepted tradeoff                                                                                 |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Only the server holds the robot                          | One place for limits, recording and stop; isolating the agent is the operator's job                          |
| Position targets only; hold by resending the last target | A simple, safe hold; robots that take changes of position or velocities are refused                          |
| Plan the whole move before sending                       | A rejected move never moves; planning time counts against one control step                                   |
| One thread, no locks                                     | No races between requests and the robot; slow calls delay the tick                                           |
| A simulation waits between moves; no clock option        | Same rule as `lerobot-rollout` and `lerobot-eval`; simulated scores ignore thinking time, real runs do not   |
| Reply once settled, with an outcome                      | The agent learns where the robot stopped, not just that it was sent; the rule depends on `max_velocity`      |
| Paths start from the target held, not the measured state | Moves continue from what was sent; a blocked joint's offset stays in the target                              |
| The server decides the verdict                           | A simulated attempt cannot be claimed into a success; real-robot verdicts are unknown until a checker exists |
| Limits come only from the operator                       | No client can widen them                                                                                     |
| The client never retries                                 | A move never runs twice by accident                                                                          |
| The protocol version is in the key                       | No negotiation code; an old client must be upgraded                                                          |

## 10. Future work

Each item needs a concrete use case before it is built.

| Item                                        | Scope                                                                                                                                                                                     |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Lost grasp**                              | A move that starts in `contact` and ends with the gripper fully closed reports `reached` today. Decide whether it needs its own outcome.                                                  |
| **Gripper by configuration**                | `contact` recognizes gripper joints by name. Use `end_effector.gripper`, or a per-limit flag, when a robot names its gripper differently.                                                 |
| **One joint move for resets**               | Share the joint path with rollout and RL resets, which use fixed durations today; see [huggingface/lerobot#5252](https://github.com/huggingface/lerobot/pull/5252) for arrival detection. |
| **Retries the client can use**              | Let a caller pass a request ID, e.g. for an MCP adapter with long-running tasks and cancellation.                                                                                         |
| **Simulation at real-robot speed**          | Charge the client's thinking time to the simulation (RUIBench's measured or fixed clock), so simulated runs show what slow thinking costs on a real robot.                                |
| **Real-robot success checker**              | A verdict that does not depend on the client's claim.                                                                                                                                     |
| **Operator takeover**                       | An explicit handoff between the agent and a teleoperator, recorded as such.                                                                                                               |
| **Policy inference off the control thread** | Only if a policy's inference is longer than a control step on the target hardware.                                                                                                        |
