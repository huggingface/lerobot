# Copyright 2026 Black Forest Labs. All rights reserved.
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
"""The VAE works without NATTEN, and a broken install fails with its own error."""

import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize(
    "case", ["missing", "broken_natten", "natten_without_kernels", "natten_with_kernels", "unrelated"]
)
def test_vae_dependencies(case):
    script = textwrap.dedent(
        """
        import builtins
        import functools
        import importlib
        import logging
        import sys
        import types

        import torch

        from lerobot.utils import import_utils

        case = sys.argv[1]
        import_utils._natten_available = "natten" in case
        if case in ("natten_without_kernels", "natten_with_kernels"):
            # A NATTEN wheel built for another torch imports, but its fused kernels do not load.
            natten = types.ModuleType("natten")
            natten.HAS_LIBNATTEN = case == "natten_with_kernels"
            natten.functional = types.ModuleType("natten.functional")
            natten.functional.na2d = natten.functional.na3d = None
            sys.modules.update({"natten": natten, "natten.functional": natten.functional})
        original_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("natten") and "natten" not in sys.modules:
                if case == "missing":
                    raise AssertionError("Missing NATTEN should not be imported")
                raise ImportError("incompatible NATTEN wheel")
            if (
                case == "unrelated"
                and name == "safetensors.torch"
                and (globals or {}).get("__name__") == "lerobot.policies.flux3.f3.video_vae"
            ):
                raise ImportError("unrelated safetensors failure")
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded_import
        try:
            f3 = importlib.import_module("lerobot.policies.flux3.f3")
        except ImportError as exc:
            expected = {
                "broken_natten": "incompatible NATTEN wheel",
                "unrelated": "unrelated safetensors failure",
            }
            assert case in expected, exc
            assert str(exc) == expected[case], exc
        else:
            assert case in ("missing", "natten_without_kernels", "natten_with_kernels")
            # The public loader with fewer, smaller layers than the real VAE, to keep the test fast.
            f3.video_vae.ViTNormInferenceParams = functools.partial(
                f3.video_vae.ViTNormInferenceParams,
                embed_dim=16,
                window_size=[3, 3, 3],
                enc_depths=[1, 1, 1, 1],
                num_heads=[1, 1, 2, 2],
            )
            warnings = []
            handler = logging.Handler()
            handler.emit = warnings.append
            logging.getLogger(f3.video_vae.__name__).addHandler(handler)
            frame = torch.rand(1, 3, 1, 96, 96, dtype=torch.bfloat16)
            assert f3.load_video_vae(None).encode_task(frame).shape == (1, 96, 1, 3, 3)
            layer = f3.load_video_vae(None, compile_model=True)._model.model.encoder.features[0]
            assert hasattr(layer, "_orig_mod") == (case == "natten_with_kernels")
            assert not warnings, warnings
            for _ in range(2):
                f3.video_vae._note_attention("cuda")
            assert len(warnings) == (0 if case == "natten_with_kernels" else 1), warnings
        """
    )
    result = subprocess.run([sys.executable, "-c", script, case], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
