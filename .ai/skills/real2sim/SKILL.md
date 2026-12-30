---
name: real2sim
description: >
  Use when building a simulated twin of a real robot setup (the robot, its cameras, the scene and the objects) from a
  LeRobot dataset recorded on it, to evaluate policies, train them with reinforcement learning, or generate data in simulation.
---

## Goal

A simulation of the user's real setup that behaves as close as possible to the real one, on the same task. What works on one side should carry over to the other: a policy trained on the real dataset runs in the twin unchanged, and data generated or a policy trained in the twin can be used on the real robot.

Ask the user what the twin is for, since it decides what matters most:

- **Evaluating policies:** the same success criterion and episode length as on the real robot, and images close to the real ones.
- **Reinforcement learning:** many fast environments, a reward, and enough randomization for the policy to transfer to the real robot.
- **Generating data:** automatically (scripted or planned trajectories, variations of recorded episodes, a trained policy) or by teleoperation. Automatic generation needs a reliable success check to keep only the good episodes, teleoperation needs the twin to run in real time, and both need varied scenes and initial states.

This skill only covers making the twin match the real setup. For everything about building it (where it lives, the environment's code, its dependencies, testing and publishing), follow the [`simulation-integration`](../simulation-integration/SKILL.md) skill: the twin is an environment like any other.

## Setup

1. **The dataset** recorded on the real setup (Hub id). It is the reference for everything below, so look at it first: check that the camera names match what the images show, and what changes between episodes (places, objects, light, camera mounts). Agree with the user on which conditions the twin reproduces, and use the variation in the dataset to choose how much to randomize.
2. **The simulator.** Ask the user which trade-off they want:
   - **[MuJoCo](https://mujoco.readthedocs.io/en/stable/overview.html):** fast, installs with `pip`, runs on any computer, including servers without a display, simpler visuals.
   - **[MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html):** the same models on a GPU, many environments at once, for reinforcement learning or large evaluations.
   - **[Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html):** ray-traced rendering (path tracing optional), closer to real camera images, but needs an NVIDIA RTX GPU with several GB of memory, NVIDIA's licence, and usually Docker (see the requirements in [RoboLab](../../../docs/source/robolab.mdx)).
   - **Other:** a simulator the user already knows, such as [ManiSkill](https://maniskill.readthedocs.io/en/latest/), [Genesis](https://genesis-world.readthedocs.io/en/latest/) or [PyBullet](https://pybullet.org), as long as it can be wrapped as a LeRobot environment (see [`simulation-integration`](../simulation-integration/SKILL.md)).
3. **Assets.** Search the Hugging Face Hub first, by name or by tags such as `urdf`, `mjcf`, `usd` or `simready`. Check each asset's licence against how the user plans to use the twin: for themselves, published (a public Space redistributes every file in it), or commercially.
   - **The robot:** [`lerobot/robot-urdfs`](https://huggingface.co/datasets/lerobot/robot-urdfs) and [`lerobot/robot-usds`](https://huggingface.co/datasets/lerobot/robot-usds), whose joint names match LeRobot datasets. Otherwise the manufacturer's model, or a collection: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (MJCF), [`robot_descriptions`](https://github.com/robot-descriptions/robot_descriptions.py) and [awesome-robot-descriptions](https://github.com/robot-descriptions/awesome-robot-descriptions) (URDF and MJCF), or [Isaac Sim's assets](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_overview.html) (USD). After converting a URDF ([to MJCF](https://mujoco.readthedocs.io/en/stable/modeling.html#urdf-extensions), [to USD](https://docs.isaacsim.omniverse.nvidia.com/latest/importer_exporter/ext_isaacsim_asset_importer_urdf.html)), check the joint axes and limits.
   - **Objects and scene:** simple shapes sized from measurements are often enough. Otherwise [SimReady Central](https://huggingface.co/spaces/nvidia/simready-central/raw/main/README.md) (OpenUSD, with a search API for agents: see its "AI agents" section), MJCF sets such as [`nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF), [Objaverse](https://huggingface.co/datasets/allenai/objaverse) meshes, or a scan of the real object.
4. **Photos, videos and measurements of the scene:** dimensions, object sizes, camera mounts. The more is known, the more can be cross-checked and improves the fitting. Don't hesitate to ask the user for more information.
5. **A policy trained on the dataset**, if available, with its success rate on the real robot, ideally from an eval or rollout dataset.

## Key principles

**1. The dataset is the reference.** The twin uses the real robot's joint names, units and `robot_type`, as described for twins in [`sim_settings`](../../../docs/source/envhub.mdx#simsettings), and the dataset's control rate, camera names and image size. An action sent to the twin moves it as the same action moves the real robot. This way, real and simulated data are interchangeable: a policy or a teleoperator works on both, and datasets recorded on either match.

**2. Measure, or guess then fit.** Take each value from documentation or a measurement when there is one. Otherwise, start from a rough guess, made by looking at the dataset's images, photos of the setup or the user's description (e.g. where a camera sits and what it points at), then fit it on the dataset. A good first guess makes the fit faster and less likely to settle on a wrong solution. Fitting takes many simulated runs: run them as fast as the simulator goes, not in real time.

- **Robot state and actions:** how each value in the dataset maps to the robot model (zero, direction, scale, reference frame). Start from the robot's calibration convention, then check it by rendering the robot at recorded states next to the same frames; fit offsets only where they don't line up.
- **Cameras:** pose, field of view and what each one is attached to, from calibration or a measurement, otherwise fitted by matching rendered images to dataset frames. Use varied frames, and check the fit on others: an error in the camera can hide one in the robot's state.
- **Camera latency:** check whether the images lag the recorded states, and reproduce the delay if they do.
- **Scene:** the surroundings and objects that matter for the task, measured, or reconstructed from the dataset's images.
- **Initial state:** where the robot and the objects start, and how much that varies, from the start of the episodes.

Write each value and where it comes from (documentation, measurement, fit, or a guess that couldn't be fitted) in the environment's README.

**3. Ask the user for feedback.** Regularly show them images and videos of the twin next to the real ones, and ask whether it looks right. If something is off, ask them to point at it on the frames or to give a measurement: text is often ambiguous.

**4. Close the gaps that matter for the task.** A first version of the twin will not move, interact or look like the real setup. Compare the two, find which differences affect the task most, and work on those first. The usual ones are:

- **Actuators:** gains, backlash, sag under load, force limits.
- **Contacts:** friction, softness, deformable parts, whether with objects or the ground.
- **Masses:** of links and objects, often rough in robot models.
- **Timing:** delay between a command and the motion, physics timestep against the control rate.
- **Rendering:** lighting, textures, camera noise, colours that differ between cameras (e.g. white balance).

For the physics, send the recorded actions to the twin, over whole episodes or short segments (see Verify), and tune until it responds as the real robot did. For the rendering, compare simulated and real frames of the same moments. Stop when what remains no longer affects the task, and note it in the README. Tune on the backend the twin will be used with: GPU physics such as MuJoCo Warp computes in float32 and can diverge from CPU MuJoCo.

## Verify

1. **The environment works:** the checks of the [`simulation-integration`](../simulation-integration/SKILL.md) skill.
2. **Looks as agreed:** sim frames rendered at recorded states, side by side with the dataset frames, shown to the user. What they asked to match lines up, and they accept what is simplified.
3. **Moves like the real robot:** send recorded actions to the twin as a sim robot (`--robot.type=sim`, see [Run a sim robot](../../../docs/source/simulation.mdx#run-a-sim-robot)), starting from the recorded state, and report the mean error between the simulated and recorded states. Use whole episodes when the task allows it, and check that they complete the task. Many tasks don't: a replay can't react, so small errors add up when the robot balances, contacts are complex, or objects deform or move on their own. Compare short segments there, each restarted from a recorded state.
4. **It does what the user built it for:**
   - **Evaluating policies:** a policy trained on the real dataset gets a success rate close to its real one, with `lerobot-eval`. If the twin moves like the real robot but the policy fails, suspect the rendering: compare the actions the policy predicts on real and simulated frames of the same moments.
   - **Reinforcement learning:** a short training run improves the reward, and the behaviour it learns is one the real robot could do, not one that exploits the simulator.
   - **Generating data:** a small generated dataset loads like the real one, with the same features, and its episodes look right to the user.

   For the last two, the final test is on the real robot, which only the user can run.
