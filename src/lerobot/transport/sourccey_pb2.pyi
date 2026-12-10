from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar

from google.protobuf import descriptor as _descriptor, message as _message
from google.protobuf.internal import containers as _containers

DESCRIPTOR: _descriptor.FileDescriptor

class CameraImage(_message.Message):
    __slots__ = ("name", "image_data")
    NAME_FIELD_NUMBER: _ClassVar[int]
    IMAGE_DATA_FIELD_NUMBER: _ClassVar[int]
    name: str
    image_data: bytes
    def __init__(self, name: str | None = ..., image_data: bytes | None = ...) -> None: ...

class MotorJoint(_message.Message):
    __slots__ = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    SHOULDER_PAN_FIELD_NUMBER: _ClassVar[int]
    SHOULDER_LIFT_FIELD_NUMBER: _ClassVar[int]
    ELBOW_FLEX_FIELD_NUMBER: _ClassVar[int]
    WRIST_FLEX_FIELD_NUMBER: _ClassVar[int]
    WRIST_ROLL_FIELD_NUMBER: _ClassVar[int]
    GRIPPER_FIELD_NUMBER: _ClassVar[int]
    shoulder_pan: float
    shoulder_lift: float
    elbow_flex: float
    wrist_flex: float
    wrist_roll: float
    gripper: float
    def __init__(
        self,
        shoulder_pan: float | None = ...,
        shoulder_lift: float | None = ...,
        elbow_flex: float | None = ...,
        wrist_flex: float | None = ...,
        wrist_roll: float | None = ...,
        gripper: float | None = ...,
    ) -> None: ...

class BaseVelocity(_message.Message):
    __slots__ = ("x_vel", "y_vel", "theta_vel")
    X_VEL_FIELD_NUMBER: _ClassVar[int]
    Y_VEL_FIELD_NUMBER: _ClassVar[int]
    THETA_VEL_FIELD_NUMBER: _ClassVar[int]
    x_vel: float
    y_vel: float
    theta_vel: float
    def __init__(
        self, x_vel: float | None = ..., y_vel: float | None = ..., theta_vel: float | None = ...
    ) -> None: ...

class BasePosition(_message.Message):
    __slots__ = ("z_pos",)
    Z_POS_FIELD_NUMBER: _ClassVar[int]
    z_pos: float
    def __init__(self, z_pos: float | None = ...) -> None: ...

class SourcceyRobotState(_message.Message):
    __slots__ = (
        "left_arm_joints",
        "right_arm_joints",
        "base_position",
        "base_velocity",
        "cameras",
        "protocol_version",
    )
    LEFT_ARM_JOINTS_FIELD_NUMBER: _ClassVar[int]
    RIGHT_ARM_JOINTS_FIELD_NUMBER: _ClassVar[int]
    BASE_POSITION_FIELD_NUMBER: _ClassVar[int]
    BASE_VELOCITY_FIELD_NUMBER: _ClassVar[int]
    CAMERAS_FIELD_NUMBER: _ClassVar[int]
    PROTOCOL_VERSION_FIELD_NUMBER: _ClassVar[int]
    left_arm_joints: MotorJoint
    right_arm_joints: MotorJoint
    base_position: BasePosition
    base_velocity: BaseVelocity
    cameras: _containers.RepeatedCompositeFieldContainer[CameraImage]
    protocol_version: int
    def __init__(
        self,
        left_arm_joints: MotorJoint | _Mapping | None = ...,
        right_arm_joints: MotorJoint | _Mapping | None = ...,
        base_position: BasePosition | _Mapping | None = ...,
        base_velocity: BaseVelocity | _Mapping | None = ...,
        cameras: _Iterable[CameraImage | _Mapping] | None = ...,
        protocol_version: int | None = ...,
    ) -> None: ...

class SourcceyRobotAction(_message.Message):
    __slots__ = (
        "left_arm_target_joints",
        "right_arm_target_joints",
        "base_target_position",
        "base_target_velocity",
        "untorque_left",
        "untorque_right",
        "update_fields",
        "protocol_version",
    )
    LEFT_ARM_TARGET_JOINTS_FIELD_NUMBER: _ClassVar[int]
    RIGHT_ARM_TARGET_JOINTS_FIELD_NUMBER: _ClassVar[int]
    BASE_TARGET_POSITION_FIELD_NUMBER: _ClassVar[int]
    BASE_TARGET_VELOCITY_FIELD_NUMBER: _ClassVar[int]
    UNTORQUE_LEFT_FIELD_NUMBER: _ClassVar[int]
    UNTORQUE_RIGHT_FIELD_NUMBER: _ClassVar[int]
    UPDATE_FIELDS_FIELD_NUMBER: _ClassVar[int]
    PROTOCOL_VERSION_FIELD_NUMBER: _ClassVar[int]
    left_arm_target_joints: MotorJoint
    right_arm_target_joints: MotorJoint
    base_target_position: BasePosition
    base_target_velocity: BaseVelocity
    untorque_left: bool
    untorque_right: bool
    update_fields: _containers.RepeatedScalarFieldContainer[str]
    protocol_version: int
    def __init__(
        self,
        left_arm_target_joints: MotorJoint | _Mapping | None = ...,
        right_arm_target_joints: MotorJoint | _Mapping | None = ...,
        base_target_position: BasePosition | _Mapping | None = ...,
        base_target_velocity: BaseVelocity | _Mapping | None = ...,
        untorque_left: bool = ...,
        untorque_right: bool = ...,
        update_fields: _Iterable[str] | None = ...,
        protocol_version: int | None = ...,
    ) -> None: ...
