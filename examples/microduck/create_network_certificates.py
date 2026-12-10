#!/usr/bin/env python
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""Create a private CA and one server/client certificate pair using OpenSSL.

The output directory must not exist. Copy only server/ to the duck; keep ca.key
private on this machine. Certificates expire after one year.
"""

import argparse
import ipaddress
import os
import re
import shutil
import subprocess
from pathlib import Path


def create_certificates(output: Path, server_name: str) -> None:
    openssl = shutil.which("openssl")
    if openssl is None:
        raise RuntimeError("Install OpenSSL before creating certificates.")
    try:
        ipaddress.ip_address(server_name)
        alternative_name = f"IP:{server_name}"
    except ValueError:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", server_name):
            raise ValueError("server-name must be an IP address or DNS name.") from None
        alternative_name = f"DNS:{server_name}"
    output.mkdir(mode=0o700, parents=True, exist_ok=False)

    def run(*args: str) -> None:
        subprocess.run([openssl, *args], cwd=output, check=True, capture_output=True, text=True)

    previous_umask = os.umask(0o077)
    try:
        run(
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "365",
            "-subj",
            "/CN=LeRobot MicroDuck CA",
            "-keyout",
            "ca.key",
            "-out",
            "ca.crt",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign,cRLSign",
        )
        for role, purpose in (("server", "serverAuth"), ("client", "clientAuth")):
            (output / role).mkdir(mode=0o700)
            extensions = (
                "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
            )
            extensions += f"extendedKeyUsage={purpose}\n"
            if role == "server":
                extensions += f"subjectAltName={alternative_name}\n"
            extension_file = output / f"{role}.ext"
            extension_file.write_text(extensions)
            run(
                "req",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-subj",
                f"/CN=lerobot-{role}",
                "-keyout",
                f"{role}/{role}.key",
                "-out",
                f"{role}.csr",
            )
            run(
                "x509",
                "-req",
                "-in",
                f"{role}.csr",
                "-CA",
                "ca.crt",
                "-CAkey",
                "ca.key",
                "-CAcreateserial",
                "-days",
                "365",
                "-extfile",
                f"{role}.ext",
                "-out",
                f"{role}/{role}.crt",
            )
            shutil.copyfile(output / "ca.crt", output / role / "ca.crt")
            extension_file.unlink()
            (output / f"{role}.csr").unlink()
    finally:
        os.umask(previous_umask)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-name", required=True)
    args = parser.parse_args()
    create_certificates(args.output.resolve(), args.server_name)
    print(f"Created certificates in {args.output}; copy only server/ to the duck.")


if __name__ == "__main__":
    main()
