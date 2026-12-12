#!/usr/bin/env python3
"""Offline compiler converting canonical gpulite/shaders/*.wgsl into AOT SPIR-V 1.1 and MSL."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
SHADER_DIR = ROOT / "gpulite" / "shaders"
SRC_DIR = ROOT / "src"

SWEEP_SHADERS = (
    "0_ring_init.wgsl",
    "1_proj_csr_2step.wgsl",
    "2_mpr_heun_fused.wgsl",
    "3_mon_window_avg.wgsl",
    "4_feat_online_update.wgsl",
    "5_feat_online_finalize.wgsl",
)
DL_SHADER_DIR = ROOT / "gpulite" / "shaders_dl"
DL_SHADERS = tuple(sorted(p.name for p in DL_SHADER_DIR.glob("[0-9][0-9]_*.wgsl")))

# program name -> (shader dir, common prelude, shader list, array-name stem, header suffix)
PROGRAMS = {
    "sweep": (SHADER_DIR, "common.wgsl", SWEEP_SHADERS, "kVkShaderSpv", "kMetalShaderMsl", ""),
    "dl": (DL_SHADER_DIR, "dl_common.wgsl", DL_SHADERS, "kVkDlSpv", "kMetalDlMsl", "_dl"),
}

SPV_MAGIC = 0x07230203
SPV_OP_CAPABILITY = 17
SPV_CAP_FLOAT64 = 10


def _find_tool(name: str, extra_dirs: list[Path]) -> str:
    for d in extra_dirs:
        cand = d / name
        if cand.is_file():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required tool {name!r} not found")


def _assert_no_fp64(spv_bytes: bytes, label: str) -> tuple[int, ...]:
    if len(spv_bytes) % 4 != 0 or len(spv_bytes) < 20:
        raise RuntimeError(f"Invalid SPIR-V size {len(spv_bytes)} for {label}")
    words = struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes)
    if words[0] != SPV_MAGIC:
        raise RuntimeError(f"Bad SPIR-V magic {words[0]:#x} for {label}")
    idx = 5
    while idx < len(words):
        w = words[idx]
        wc = w >> 16
        op = w & 0xFFFF
        if wc == 0 or idx + wc > len(words):
            raise RuntimeError(f"Malformed SPIR-V word at {idx} for {label}")
        if op == SPV_OP_CAPABILITY and wc >= 2 and words[idx + 1] == SPV_CAP_FLOAT64:
            raise RuntimeError(f"Unexpected OpCapability Float64 in {label}")
        idx += wc
    return words


def _extract_msl_entry(msl_text: str, label: str) -> str:
    m = re.search(r"kernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", msl_text)
    if not m:
        raise RuntimeError(f"Could not find MSL kernel entry point in {label}")
    return m.group(1)


def _format_u32_array(name: str, words: tuple[int, ...]) -> str:
    lines = [f"inline constexpr uint32_t {name}[{len(words)}] = {{"]
    for off in range(0, len(words), 10):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[off : off + 10])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _format_raw_string(name: str, text: str) -> str:
    delim = "GPULITE_MSL"
    while delim in text:
        delim += "_X"
    return f'inline constexpr const char *{name} = R"{delim}(\n{text}\n){delim}";'


def compile_program(name, tools, tmp_dir):
    shader_dir, common_name, shaders, spv_stem, msl_stem, suffix = PROGRAMS[name]
    naga, naga_msl, spirv_val = tools
    common_src = (shader_dir / common_name).read_text(encoding="utf-8")
    spv_arrays, msl_texts, msl_entries = [], [], []
    for idx, fname in enumerate(shaders):
        stem = Path(fname).stem
        wgsl_path = tmp_dir / f"{name}_{stem}.wgsl"
        spv_path = tmp_dir / f"{name}_{stem}.spv"
        msl_path = tmp_dir / f"{name}_{stem}.metal"
        wgsl_path.write_text(common_src + "\n" + (shader_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")
        subprocess.run([naga, "--validate", "7", "--compact", "--spirv-version", "1.1", str(wgsl_path), str(spv_path)], check=True)
        subprocess.run([spirv_val, "--target-env", "vulkan1.1", str(spv_path)], check=True)
        words = _assert_no_fp64(spv_path.read_bytes(), stem)
        spv_arrays.append(words)
        subprocess.run([naga_msl, str(wgsl_path), str(msl_path)], check=True)
        msl = msl_path.read_text(encoding="utf-8")
        if "[[user(fake" in msl:
            raise RuntimeError(f"MSL fake binding found in {stem}")
        msl_texts.append(msl)
        msl_entries.append(_extract_msl_entry(msl, stem))
        print(f"[{name}:{idx}] {fname:26s} spv={len(words) * 4:6d} B msl={len(msl):6d} B", flush=True)
    n = len(shaders)
    spv = ["#pragma once", f"// Auto-generated from {shader_dir.name}/*.wgsl by tools/compile_shaders.py. Do not edit.", "",
           "#include <cstddef>", "#include <cstdint>", "", "namespace gpulite {", ""]
    for i, words in enumerate(spv_arrays):
        spv += [_format_u32_array(f"{spv_stem}_{i}", words), ""]
    spv += [f"inline constexpr const uint32_t *{spv_stem}[{n}] = {{" + ", ".join(f"{spv_stem}_{i}" for i in range(n)) + "};",
            f"inline constexpr size_t {spv_stem}Words[{n}] = {{" + ", ".join(str(len(w)) for w in spv_arrays) + "};",
            "", "}  // namespace gpulite", ""]
    (SRC_DIR / f"gpulite_vk_spv{suffix}.hpp").write_text("\n".join(spv), encoding="utf-8")
    msl = ["#pragma once", f"// Auto-generated from {shader_dir.name}/*.wgsl by tools/compile_shaders.py. Do not edit.", "",
           "namespace gpulite {", ""]
    for i, text in enumerate(msl_texts):
        msl += [_format_raw_string(f"{msl_stem}_{i}", text), ""]
    msl += [f"inline constexpr const char *{msl_stem}[{n}] = {{" + ", ".join(f"{msl_stem}_{i}" for i in range(n)) + "};",
            f"inline constexpr const char *{msl_stem}Entries[{n}] = {{" + ", ".join(f'"{e}"' for e in msl_entries) + "};",
            "", "}  // namespace gpulite", ""]
    (SRC_DIR / f"gpulite_metal_msl{suffix}.hpp").write_text("\n".join(msl), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--naga", default="", help="Path to naga CLI executable")
    parser.add_argument("--spirv-val", default="", help="Path to spirv-val executable")
    parser.add_argument("--programs", default="sweep,dl")
    args = parser.parse_args()
    extra = [Path("/tmp/gpulite-naga/bin"),
             Path.home() / ".local" / "share" / "mamba" / "envs" / "toolchain" / "bin",
             Path.home() / ".cargo" / "bin"]
    tools = (args.naga or _find_tool("naga", extra), _find_tool("gpulite-naga-msl", extra),
             args.spirv_val or _find_tool("spirv-val", extra))
    with tempfile.TemporaryDirectory(prefix="gpulite-sh-") as tmp:
        for name in args.programs.split(","):
            compile_program(name.strip(), tools, Path(tmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
