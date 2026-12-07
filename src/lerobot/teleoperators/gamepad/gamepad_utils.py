#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import sys
from typing import TYPE_CHECKING, Literal

from lerobot.utils.import_utils import _hidapi_available, _pygame_available, require_package
from lerobot.utils.keyboard_input import pynput_can_capture

from ..utils import TeleopEvents

if TYPE_CHECKING or _pygame_available:
    import pygame
    from pygame._sdl2 import controller as sdl_controller
else:
    pygame = None  # type: ignore[assignment]
    sdl_controller = None  # type: ignore[assignment]

if TYPE_CHECKING or _hidapi_available:
    import hid
else:
    hid = None  # type: ignore[assignment]


class InputController:
    """Base class for input controllers that generate motion deltas."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0):
        """
        Initialize the controller.

        Args:
            x_step_size: Base movement step size in meters
            y_step_size: Base movement step size in meters
            z_step_size: Base movement step size in meters
        """
        self.x_step_size = x_step_size
        self.y_step_size = y_step_size
        self.z_step_size = z_step_size
        self.running = True
        self.episode_end_status = None  # None, "success", or "failure"
        self.intervention_flag = False
        self.open_gripper_command = False
        self.close_gripper_command = False

    def _clear_commands(self) -> None:
        """Discard button commands when input stops or a device is reconnected."""
        self.episode_end_status = None
        self.intervention_flag = False
        self.open_gripper_command = False
        self.close_gripper_command = False

    def start(self):
        """Start the controller and initialize resources."""
        pass

    def stop(self):
        """Stop the controller and release resources."""
        pass

    def get_deltas(self):
        """Get the current movement deltas (dx, dy, dz) in meters."""
        return 0.0, 0.0, 0.0

    def update(self):
        """Update controller state - call this once per frame."""
        pass

    def __enter__(self):
        """Support for use in 'with' statements."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Ensure resources are released when exiting 'with' block."""
        self.stop()

    def get_episode_end_status(self):
        """
        Get the current episode end status.

        Returns:
            None if episode should continue, "success" or "failure" otherwise
        """
        status = self.episode_end_status
        self.episode_end_status = None  # Reset after reading
        return status

    def should_intervene(self):
        """Return True if intervention flag was set."""
        return self.intervention_flag

    def gripper_command(self):
        """Return the current gripper command."""
        if self.open_gripper_command == self.close_gripper_command:
            return "stay"
        elif self.open_gripper_command:
            return "open"
        elif self.close_gripper_command:
            return "close"


class KeyboardController(InputController):
    """Generate motion deltas from keyboard input."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0):
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.key_states = {
            "forward_x": False,
            "backward_x": False,
            "forward_y": False,
            "backward_y": False,
            "forward_z": False,
            "backward_z": False,
            "quit": False,
            "success": False,
            "failure": False,
        }
        self.listener = None

    def start(self):
        """Start the keyboard listener."""
        if not pynput_can_capture():
            logging.warning(
                "Keyboard control is unavailable in this environment. pynput cannot capture keys "
                "on Wayland or headless machines, or on macOS without Accessibility / Input "
                "Monitoring permission. Keyboard motion will be inactive."
            )
            self.running = False
            return

        from pynput import keyboard

        def on_press(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = True
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = True
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = True
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = True
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = True
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = True
                elif key == keyboard.Key.esc:
                    self.key_states["quit"] = True
                    self.running = False
                    return False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = True
                    self.episode_end_status = TeleopEvents.SUCCESS
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = True
                    self.episode_end_status = TeleopEvents.FAILURE
            except AttributeError:
                pass

        def on_release(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = False
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = False
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = False
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = False
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = False
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = False
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = False
            except AttributeError:
                pass

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()

        print("Keyboard controls:")
        print("  Arrow keys: Move in X-Y plane")
        print("  Shift and Shift_R: Move in Z axis")
        print("  Enter: End episode with SUCCESS")
        print("  Backspace: End episode with FAILURE")
        print("  ESC: Exit")

    def stop(self):
        """Stop the keyboard listener."""
        if self.listener and self.listener.is_alive():
            self.listener.stop()

    def get_deltas(self):
        """Get the current movement deltas from keyboard state."""
        delta_x = delta_y = delta_z = 0.0

        if self.key_states["forward_x"]:
            delta_x += self.x_step_size
        if self.key_states["backward_x"]:
            delta_x -= self.x_step_size
        if self.key_states["forward_y"]:
            delta_y += self.y_step_size
        if self.key_states["backward_y"]:
            delta_y -= self.y_step_size
        if self.key_states["forward_z"]:
            delta_z += self.z_step_size
        if self.key_states["backward_z"]:
            delta_z -= self.z_step_size

        return delta_x, delta_y, delta_z


class GamepadController(InputController):
    """Generate motion deltas using SDL's controller mappings."""

    def __init__(
        self,
        x_step_size: float = 1.0,
        y_step_size: float = 1.0,
        z_step_size: float = 1.0,
        deadzone: float = 0.1,
        right_stick_axis: Literal["x", "y"] = "y",
    ) -> None:
        require_package("pygame-ce", extra="gamepad", import_name="pygame")
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.deadzone = deadzone
        self.right_stick_axis = right_stick_axis
        self.controller: sdl_controller.Controller | None = None
        self._instance_id: int | None = None
        self.running = False

    def start(self) -> None:
        """Open the first device with an SDL controller mapping."""
        self._invalidate()
        if sys.platform == "darwin":
            # SDL's HIDAPI/MFi paths can hide Bluetooth gamepads (e.g. 8BitDo Ultimate 2C).
            # IOKit enumerates them correctly; keep explicit user backend choices.
            os.environ.setdefault("SDL_JOYSTICK_HIDAPI", "0")
            os.environ.setdefault("SDL_JOYSTICK_MFI", "0")
            os.environ.setdefault("SDL_JOYSTICK_IOKIT", "1")
        pygame.init()
        sdl_controller.init()
        index = next((i for i in range(sdl_controller.get_count()) if sdl_controller.is_controller(i)), None)
        if index is None:
            logging.error(
                "No SDL-mapped gamepad detected. Connect a supported controller or supply an SDL "
                "mapping through SDL_GAMECONTROLLERCONFIG before starting."
            )
            return

        self.controller = sdl_controller.Controller(index)
        self._instance_id = self.controller.as_joystick().get_instance_id()
        self.running = True
        logging.info("Initialized gamepad: %s", self.controller.name)

        print("Gamepad controls:")
        print("  Left analog stick: Move in X-Y plane")
        print(f"  Right analog stick ({self.right_stick_axis} axis): Third motion channel")
        print("  Ctrl+C: Exit")
        print("  Y/Triangle button: End episode with SUCCESS")
        print("  A/Cross button: End episode with FAILURE")
        print("  X/Square button: Rerecord episode")
        print("  Right shoulder: Hold for intervention")
        print("  Left / right trigger: Close / open gripper")

    def stop(self) -> None:
        """Clean up pygame resources."""
        self._invalidate()
        controller, self.controller = self.controller, None
        self._instance_id = None
        try:
            if controller is not None:
                controller.quit()
        finally:
            sdl_controller.quit()
            pygame.quit()

    def _invalidate(self) -> None:
        self.running = False
        self._clear_commands()

    def update(self) -> None:
        """Latch episode button presses and poll held controls on the selected gamepad."""
        if not self.running or self.controller is None:
            return
        try:
            events = pygame.event.get()
            if not self.controller.attached():
                raise pygame.error("Gamepad disconnected")
            episode_buttons = {
                pygame.CONTROLLER_BUTTON_Y: TeleopEvents.SUCCESS,
                pygame.CONTROLLER_BUTTON_A: TeleopEvents.FAILURE,
                pygame.CONTROLLER_BUTTON_X: TeleopEvents.RERECORD_EPISODE,
            }
            for event in events:
                if getattr(event, "instance_id", None) != self._instance_id:
                    continue
                if event.type == pygame.CONTROLLERDEVICEREMOVED:
                    raise pygame.error("Gamepad disconnected")
                if event.type == pygame.CONTROLLERBUTTONDOWN and event.button in episode_buttons:
                    # Preserve a quick press/release until get_episode_end_status() consumes it.
                    self.episode_end_status = episode_buttons[event.button]
            self.intervention_flag = self.controller.get_button(pygame.CONTROLLER_BUTTON_RIGHTSHOULDER)
            # SDL trigger axes span 0..32768. Pressed means beyond halfway.
            self.close_gripper_command = self.controller.get_axis(pygame.CONTROLLER_AXIS_TRIGGERLEFT) > 16384
            self.open_gripper_command = self.controller.get_axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT) > 16384
        except pygame.error as exc:
            self._invalidate()
            logging.error("Gamepad input disabled until reconnect: %s", exc)

    def get_deltas(self) -> tuple[float, float, float]:
        """Read normalized, deadzoned stick values; a lost device produces neutral input."""
        if not self.running or self.controller is None:
            return 0.0, 0.0, 0.0
        try:
            if not self.controller.attached():
                raise pygame.error("Gamepad disconnected")
            right_axis = (
                pygame.CONTROLLER_AXIS_RIGHTX
                if self.right_stick_axis == "x"
                else pygame.CONTROLLER_AXIS_RIGHTY
            )
            axes = (pygame.CONTROLLER_AXIS_LEFTY, pygame.CONTROLLER_AXIS_LEFTX, right_axis)
            values = [self.controller.get_axis(axis) for axis in axes]
            # SDL uses signed 16-bit integers, with asymmetric negative/positive endpoints.
            x, y, z = (value / (32768.0 if value < 0 else 32767.0) for value in values)
            return (
                -x * self.x_step_size if abs(x) >= self.deadzone else 0.0,
                -y * self.y_step_size if abs(y) >= self.deadzone else 0.0,
                -z * self.z_step_size if abs(z) >= self.deadzone else 0.0,
            )

        except pygame.error as exc:
            self._invalidate()
            logging.error("Gamepad input disabled until reconnect: %s", exc)
            return 0.0, 0.0, 0.0


class GamepadControllerHID(InputController):
    """Generate motion deltas from gamepad input using HIDAPI."""

    def __init__(
        self,
        x_step_size: float = 1.0,
        y_step_size: float = 1.0,
        z_step_size: float = 1.0,
        deadzone: float = 0.1,
        right_stick_axis: Literal["x", "y"] = "y",
    ) -> None:
        """
        Initialize the HID gamepad controller.

        Args:
            step_size: Base movement step size in meters
            z_scale: Scaling factor for Z-axis movement
            deadzone: Joystick deadzone to prevent drift
        """
        require_package("hidapi", extra="gamepad", import_name="hid")
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.deadzone = deadzone
        self.right_stick_axis = right_stick_axis
        self.device = None
        self.device_info = None
        self.running = False

        # Movement values (normalized from -1.0 to 1.0)
        self.left_x = 0.0
        self.left_y = 0.0
        self.right_x = 0.0
        self.right_y = 0.0

    def _invalidate(self) -> None:
        self.running = False
        self.left_x = self.left_y = self.right_x = self.right_y = 0.0
        self._clear_commands()

    def find_device(self):
        """Look for the gamepad device by vendor and product ID."""
        devices = hid.enumerate()
        for device in devices:
            device_name = device["product_string"]
            if any(controller in device_name for controller in ["Logitech", "Xbox", "PS4", "PS5"]):
                return device

        logging.error(
            "No gamepad found, check the connection and the product string in HID to add your gamepad"
        )
        return None

    def start(self) -> None:
        """Connect to the gamepad using HIDAPI."""
        self._invalidate()
        self.device_info = self.find_device()
        if not self.device_info:
            self.running = False
            return

        try:
            logging.info(f"Connecting to gamepad at path: {self.device_info['path']}")
            self.device = hid.device()
            self.device.open_path(self.device_info["path"])
            self.device.set_nonblocking(1)

            manufacturer = self.device.get_manufacturer_string()
            product = self.device.get_product_string()
            self.running = True
            logging.info(f"Connected to {manufacturer} {product}")

            logging.info("Gamepad controls (HID mode):")
            logging.info("  Left analog stick: Move in X-Y plane")
            logging.info("  Right analog stick (%s axis): Third motion channel", self.right_stick_axis)
            logging.info("  Button 1/B/Circle: Exit")
            logging.info("  Button 2/A/Cross: End episode with SUCCESS")
            logging.info("  Button 3/X/Square: End episode with FAILURE")

        except OSError as e:
            logging.error(f"Error opening gamepad: {e}")
            logging.error("You might need to run this with sudo/admin privileges on some systems")
            self.running = False

    def stop(self) -> None:
        """Close the HID device connection."""
        self._invalidate()
        device, self.device = self.device, None
        if device is not None:
            device.close()

    def update(self) -> None:
        """
        Read and process the latest gamepad data.
        Due to an issue with the HIDAPI, we need to read the read the device several times in order to get a stable reading
        """
        for _ in range(10):
            self._update()
            if not self.running:
                break

    def _update(self) -> None:
        """Read and process the latest gamepad data."""
        if not self.device or not self.running:
            self._invalidate()
            return

        try:
            # Read data from the gamepad
            data = self.device.read(64)
            if data and len(data) < 8:
                raise OSError("Incomplete gamepad report")
            # Interpret gamepad data - this will vary by controller model
            # These offsets are for the Logitech RumblePad 2
            if data and len(data) >= 8:
                # Normalize joystick values from 0-255 to -1.0-1.0
                self.left_y = (data[1] - 128) / 128.0
                self.left_x = (data[2] - 128) / 128.0
                self.right_x = (data[3] - 128) / 128.0
                self.right_y = (data[4] - 128) / 128.0

                # Apply deadzone
                self.left_y = 0 if abs(self.left_y) < self.deadzone else self.left_y
                self.left_x = 0 if abs(self.left_x) < self.deadzone else self.left_x
                self.right_x = 0 if abs(self.right_x) < self.deadzone else self.right_x
                self.right_y = 0 if abs(self.right_y) < self.deadzone else self.right_y

                # Parse button states (byte 5 in the Logitech RumblePad 2)
                buttons = data[5]

                # Check if RB is pressed then the intervention flag should be set
                self.intervention_flag = data[6] in [2, 6, 10, 14]

                # Check if RT is pressed
                self.open_gripper_command = data[6] in [8, 10, 12]

                # Check if LT is pressed
                self.close_gripper_command = data[6] in [4, 6, 12]

                # Check if Y/Triangle button (bit 7) is pressed for saving
                # Check if X/Square button (bit 5) is pressed for failure
                # Check if A/Cross button (bit 4) is pressed for rerecording
                if buttons & 1 << 7:
                    self.episode_end_status = TeleopEvents.SUCCESS
                elif buttons & 1 << 5:
                    self.episode_end_status = TeleopEvents.FAILURE
                elif buttons & 1 << 4:
                    self.episode_end_status = TeleopEvents.RERECORD_EPISODE
                else:
                    self.episode_end_status = None

        except OSError as e:
            self._invalidate()
            logging.error("Gamepad input disabled until reconnect: %s", e)

    def get_deltas(self) -> tuple[float, float, float]:
        """Get the current movement deltas from gamepad state."""
        if not self.running:
            return 0.0, 0.0, 0.0
        # Calculate deltas - invert as needed based on controller orientation
        delta_x = -self.left_x * self.x_step_size  # Forward/backward
        delta_y = -self.left_y * self.y_step_size  # Left/right
        right_input = self.right_x if self.right_stick_axis == "x" else self.right_y
        delta_z = -right_input * self.z_step_size

        return delta_x, delta_y, delta_z
