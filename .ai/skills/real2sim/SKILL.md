---
name: real2sim
description: >
  Use when building a simulated twin of a real robot setup (the robot, its cameras, the scene and the objects) from a
  LeRobot dataset recorded on it, so that policies trained on the real data can be evaluated, replayed or recorded
  in simulation.
---

## Goal

A simulation of the user's real setup in which a policy trained on the real dataset runs unchanged and behaves as close as possible to the real robot, on the same task: same success criterion, same episode length.

This skill only covers making the twin match the real setup. For everything about building it (where it lives, the environment's code, its dependencies, testing and publishing), follow the [`simulation-integration`](../simulation-integration/SKILL.md) skill: the twin is an environment like any other.

## Setup

1. **The dataset** recorded on the real setup (Hub id). It is the reference for everything below.
2. **The simulator.** Ask the user which trade-off they want:
   - **[MuJoCo](https://mujoco.readthedocs.io/en/stable/overview.html):** fast, installs with `pip`, runs on any computer, including servers without a display, simpler visuals.
   - **[Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html):** ray-traced rendering (path tracing optional), closer to real camera images, but needs an NVIDIA RTX GPU with several GB of memory, NVIDIA's licence, and usually Docker (see the requirements in [RoboLab](../../../docs/source/robolab.mdx)).
   - **Other:** a simulator the user already knows, such as [ManiSkill](https://maniskill.readthedocs.io/en/latest/), [Genesis](https://genesis-world.readthedocs.io/en/latest/) or [PyBullet](https://pybullet.org), as long as it can be wrapped as a LeRobot environment (see [`simulation-integration`](../simulation-integration/SKILL.md)).
3. **Assets.** Search the Hugging Face Hub first, by name or by tags such as `urdf`, `mjcf`, `usd` or `simready`. Check each asset's licence against how the user plans to use the twin: for themselves, published (a public Space redistributes every file in it), or commercially.
   - **The robot:** [`lerobot/robot-urdfs`](https://huggingface.co/datasets/lerobot/robot-urdfs) and [`lerobot/robot-usds`](https://huggingface.co/datasets/lerobot/robot-usds), whose joint names match LeRobot datasets. Otherwise the manufacturer's model, or a collection: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (MJCF), [`robot_descriptions`](https://github.com/robot-descriptions/robot_descriptions.py) and [awesome-robot-descriptions](https://github.com/robot-descriptions/awesome-robot-descriptions) (URDF and MJCF), or [Isaac Sim's assets](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_overview.html) (USD). After converting a URDF ([to MJCF](https://mujoco.readthedocs.io/en/stable/modeling.html#urdf-extensions), [to USD](https://docs.isaacsim.omniverse.nvidia.com/latest/importer_exporter/ext_isaacsim_asset_importer_urdf.html)), check the joint axes and limits.
   - **Objects and scene:** simple shapes sized from measurements are often enough. Otherwise [SimReady Central](https://huggingface.co/spaces/nvidia/simready-central/raw/main/README.md) (OpenUSD, with a search API for agents: see its "AI agents" section), MJCF sets such as [`nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF), [Objaverse](https://huggingface.co/datasets/allenai/objaverse) meshes, or a scan of the real object.
4. **Photos and measurements of the scene:** object sizes, camera mounts. The more is known, the less needs fitting.
5. **A policy trained on the dataset**, if available, with its success rate on the real robot, ideally from an eval or rollout dataset.

## Key principles

**1. The dataset is the reference.** The twin uses the real robot's joint names, units and `robot_type`, as described for twins in [`sim_settings`](../../../docs/source/envhub.mdx#simsettings), and the dataset's control rate, camera names and image size. An action sent to the twin moves it as the same action moves the real robot. This way, real and simulated data are interchangeable: a policy or a teleoperator works on both, and datasets recorded on either match.

**2. Measure or fit, don't guess.** Each value comes from the real setup: from its documentation or a measurement when there is one, otherwise fitted on the dataset.

- **Joint mapping:** the zero, direction and scale between LeRobot's units and the model's joint angles. Start from the robot's calibration convention, then check it by rendering the robot at recorded joint states next to the same frames; fit offsets only where they don't line up.
- **Cameras:** pose and field of view, measured or fitted by matching the rendered robot to the robot in dataset frames, for fixed and wrist cameras.
- **Camera latency:** check whether the images lag the joint states, and reproduce the delay if they do.
- **Scene:** the table, markings and objects, measured, or back-projected from dataset images through a fitted fixed camera.
- **Initial state:** the robot's start pose and the regions objects start in, from the first frames of the episodes.

Write each value and where it comes from (documentation, measurement or fit) in the environment's README.

**3. Ask the user for feedback.** Regularly show them the rendered robot and the replayed episodes, and ask whether it looks right. If something is off, ask them to point at it on the frames or to give a measurement: text is often ambiguous.

**4. Physics and rendering: close enough for the task.** The twin never behaves exactly like the real robot. Expect gaps in:

- **Motors:** gains, backlash, sag under load, current limits.
- **Contacts:** friction, softness, deformable fingers, so grasps hold or slip differently.
- **Masses:** of links and objects, often rough in robot models.
- **Timing:** delay between a command and the motion, physics timestep against the control rate.
- **Rendering:** lighting, textures, camera noise.

Approximations are fine. Tune by replaying recorded episodes until the joints track the recorded states and grasps succeed as on the real robot, and note in the README what is approximate.

## Verify

1. **The environment works:** the checks of the [`simulation-integration`](../simulation-integration/SKILL.md) skill.
2. **Looks as agreed:** sim frames rendered at recorded joint states, side by side with the dataset frames, shown to the user. What they asked to match lines up, and they accept what is simplified.
3. **Replays track the real robot:** replay recorded episodes on the twin as a sim robot (`--robot.type=sim`, see [Run a sim robot](../../../docs/source/simulation.mdx#run-a-sim-robot)), with the objects at their start positions in those episodes. The simulated joints follow the recorded states (report the mean error per joint), and the replayed episodes complete the task.
4. **A real policy runs in it:** evaluate a policy trained on the real dataset with `lerobot-eval` (at least 50 episodes), and compare its success rate with the real one. Report both.
