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

SHADERS = (
    "0_ring_init.wgsl",
    "1_proj_csr_2step.wgsl",
    "2_mpr_heun_fused.wgsl",
    "3_mon_window_avg.wgsl",
    "4_feat_online_update.wgsl",
    "5_feat_online_finalize.wgsl",
)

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--naga", default="", help="Path to naga CLI executable")
    parser.add_argument("--spirv-val", default="", help="Path to spirv-val executable")
    args = parser.parse_args()

    extra = [
        Path("/tmp/gpulite-naga/bin"),
        Path.home() / ".local" / "share" / "mamba" / "envs" / "toolchain" / "bin",
        Path.home() / ".cargo" / "bin",
    ]
    naga = args.naga or _find_tool("naga", extra)
    naga_msl = _find_tool("gpulite-naga-msl", extra)
    spirv_val = args.spirv_val or _find_tool("spirv-val", extra)

    common_src = (SHADER_DIR / "common.wgsl").read_text(encoding="utf-8")

    spv_arrays: list[tuple[int, ...]] = []
    msl_texts: list[str] = []
    msl_entries: list[str] = []

    with tempfile.TemporaryDirectory(prefix="gpulite-sh-") as tmp:
        tmp_dir = Path(tmp)
        for idx, fname in enumerate(SHADERS):
            stem = Path(fname).stem
            wgsl_path = tmp_dir / f"{stem}.wgsl"
            spv_path = tmp_dir / f"{stem}.spv"
            msl_path = tmp_dir / f"{stem}.metal"

            body = (SHADER_DIR / fname).read_text(encoding="utf-8")
            wgsl_path.write_text(f"{common_src}\n{body}", encoding="utf-8")

            subprocess.run(
                [
                    naga,
                    "--validate",
                    "7",
                    "--compact",
                    "--spirv-version",
                    "1.1",
                    str(wgsl_path),
                    str(spv_path),
                ],
                check=True,
            )
            subprocess.run(
                [spirv_val, "--target-env", "vulkan1.1", str(spv_path)],
                check=True,
            )
            words = _assert_no_fp64(spv_path.read_bytes(), stem)
            spv_arrays.append(words)

            subprocess.run(
                [naga_msl, str(wgsl_path), str(msl_path)],
                check=True,
            )
            msl = msl_path.read_text(encoding="utf-8")
            if "[[user(fake" in msl:
                raise RuntimeError(f"MSL fake binding found in {stem}")
            for req in ("[[buffer(5)]]", "[[buffer(6)]]"):
                if req not in msl:
                    raise RuntimeError(f"Missing expected binding {req} in {stem}")
            entry = _extract_msl_entry(msl, stem)
            msl_texts.append(msl)
            msl_entries.append(entry)
            print(
                f"[{idx}] {fname:26s} -> spv={len(words)*4:6d} B ({len(words):5d} words), "
                f"msl={len(msl):5d} B (entry={entry})",
                flush=True,
            )

    spv_hdr = SRC_DIR / "gpulite_vk_spv.hpp"
    spv_parts = [
        "#pragma once",
        "// Auto-generated from gpulite/shaders/*.wgsl by tools/compile_shaders.py.",
        "// Do not edit by hand.",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace gpulite {",
        "",
    ]
    for idx, words in enumerate(spv_arrays):
        spv_parts.append(_format_u32_array(f"kVkShaderSpv_{idx}", words))
        spv_parts.append("")
    ptr_list = ", ".join(f"kVkShaderSpv_{i}" for i in range(len(SHADERS)))
    len_list = ", ".join(str(len(w)) for w in spv_arrays)
    spv_parts.extend(
        [
            f"inline constexpr const uint32_t *kVkShaderSpv[{len(SHADERS)}] = {{{ptr_list}}};",
            f"inline constexpr size_t kVkShaderSpvWords[{len(SHADERS)}] = {{{len_list}}};",
            "",
            "}  // namespace gpulite",
            "",
        ]
    )
    spv_hdr.write_text("\n".join(spv_parts), encoding="utf-8")

    msl_hdr = SRC_DIR / "gpulite_metal_msl.hpp"
    msl_parts = [
        "#pragma once",
        "// Auto-generated from gpulite/shaders/*.wgsl by tools/compile_shaders.py.",
        "// Do not edit by hand.",
        "",
        "namespace gpulite {",
        "",
    ]
    for idx, msl in enumerate(msl_texts):
        msl_parts.append(_format_raw_string(f"kMetalShaderMsl_{idx}", msl))
        msl_parts.append("")
    m_ptr_list = ", ".join(f"kMetalShaderMsl_{i}" for i in range(len(SHADERS)))
    m_ent_list = ", ".join(f'"{e}"' for e in msl_entries)
    msl_parts.extend(
        [
            f"inline constexpr const char *kMetalShaderMsl[{len(SHADERS)}] = {{{m_ptr_list}}};",
            f"inline constexpr const char *kMetalEntryNames[{len(SHADERS)}] = {{{m_ent_list}}};",
            "",
            "}  // namespace gpulite",
            "",
        ]
    )
    msl_hdr.write_text("\n".join(msl_parts), encoding="utf-8")
    print(f"Wrote {spv_hdr} and {msl_hdr}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
