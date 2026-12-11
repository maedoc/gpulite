#!/usr/bin/env python3
"""Provision Vulkan + Google Chrome + Playwright on a Colab GPU VM."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

print("=== Hardware Check ===", flush=True)
subprocess.run(["nvidia-smi"], check=False)

print("=== Apt Packages (Vulkan + wget) ===", flush=True)
subprocess.run(["apt-get", "update", "-qq"], check=True)
subprocess.run(
    ["apt-get", "install", "-y", "-qq", "libvulkan1", "vulkan-tools", "wget", "ca-certificates"],
    check=True,
)

if not shutil.which("google-chrome-stable"):
    print("=== Installing google-chrome-stable ===", flush=True)
    deb = "/tmp/google-chrome-stable_current_amd64.deb"
    subprocess.run(
        ["wget", "-q", "-O", deb, "https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb"],
        check=True,
    )
    subprocess.run(["apt-get", "install", "-y", "-qq", deb], check=True)
else:
    print("google-chrome-stable already installed:", shutil.which("google-chrome-stable"), flush=True)

subprocess.run(["google-chrome-stable", "--version"], check=True)

print("=== Installing Playwright ===", flush=True)
subprocess.run([shutil.which("python"), "-m", "pip", "install", "-q", "playwright"], check=True)

print("=== Configure NVIDIA Vulkan ICD ===", flush=True)
egl_candidates = [
    "/usr/lib64-nvidia/libEGL_nvidia.so.0",
    "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0",
]
egl_path = next((p for p in egl_candidates if Path(p).exists()), None)
if egl_path is None:
    found = subprocess.check_output(["find", "/usr", "-name", "libEGL_nvidia.so*"], text=True).splitlines()
    assert found, "Could not locate libEGL_nvidia.so*"
    egl_path = sorted(found)[0]
print(f"Using ICD library_path = {egl_path}", flush=True)

icd_dir = Path("/etc/vulkan/icd.d")
icd_dir.mkdir(parents=True, exist_ok=True)
icd_file = icd_dir / "nvidia_icd.json"
icd_file.write_text(
    json.dumps(
        {
            "file_format_version": "1.0.0",
            "ICD": {
                "library_path": egl_path,
                "api_version": "1.3.277",
            },
        },
        indent=2,
    ),
    encoding="utf-8",
)

env = os.environ.copy()
env["VK_ICD_FILENAMES"] = str(icd_file)
env["LD_LIBRARY_PATH"] = f"/usr/lib64-nvidia:/usr/lib/x86_64-linux-gnu:{env.get('LD_LIBRARY_PATH', '')}"
vi = subprocess.run(["vulkaninfo", "--summary"], env=env, text=True, capture_output=True)
print(vi.stdout, flush=True)
if vi.returncode != 0:
    print("vulkaninfo stderr:", vi.stderr, flush=True)
    raise RuntimeError(f"vulkaninfo failed with rc={vi.returncode}")

print("COLAB_SETUP_OK", flush=True)
