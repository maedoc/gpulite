"""Native WebGPU runner backed by wgpu-py (lazy-imported)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from . import _gpulite_cpp

SHADER_FILES = (
    "0_ring_init.wgsl",
    "1_proj_csr_2step.wgsl",
    "2_mpr_heun_fused.wgsl",
    "3_mon_window_avg.wgsl",
    "4_feat_online_update.wgsl",
    "5_feat_online_finalize.wgsl",
)
SHADER_DIR = Path(__file__).resolve().parent / "shaders"
DL_SHADER_DIR = Path(__file__).resolve().parent / "shaders_dl"
_RUNNER_CACHE: dict[int, "_WgpuDeviceRunner"] = {}


def _import_wgpu():
    try:
        import wgpu
    except ImportError as exc:
        raise RuntimeError(
            "The native 'wgpu' backend requires the optional 'wgpu' package "
            "(install with: pip install wgpu)"
        ) from exc
    return wgpu


def _adapter_info_dict(adapter: Any) -> dict[str, Any]:
    raw = getattr(adapter, "info", {})
    if isinstance(raw, dict):
        return dict(raw)
    out: dict[str, Any] = {}
    for key in (
        "vendor",
        "architecture",
        "device",
        "description",
        "backend_type",
        "adapter_type",
    ):
        val = getattr(raw, key, None)
        if val is not None:
            out[key] = str(val)
    return out


def _adapter_is_hardware(info: dict[str, Any]) -> bool:
    atype = str(info.get("adapter_type", "")).lower()
    desc = " ".join(
        str(info.get(k, ""))
        for k in ("device", "description", "vendor", "architecture")
    ).lower()
    if "cpu" in atype:
        return False
    for sw in ("llvmpipe", "lavapipe", "swiftshader", "software", "warp", "basic render"):
        if sw in desc:
            return False
    return ("discrete" in atype) or ("integrated" in atype)


def _adapter_limits_dict(obj: Any) -> dict[str, int]:
    raw = getattr(obj, "limits", {})
    if isinstance(raw, dict):
        return {str(k): int(v) for k, v in raw.items() if isinstance(v, (int, float))}
    out: dict[str, int] = {}
    for key in (
        "max_storage_buffer_binding_size",
        "max_buffer_size",
        "max_compute_workgroups_per_dimension",
        "max_compute_invocations_per_workgroup",
        "max_compute_workgroup_size_x",
        "maxStorageBufferBindingSize",
        "maxBufferSize",
        "maxComputeWorkgroupsPerDimension",
    ):
        val = getattr(raw, key, None)
        if isinstance(val, (int, float)):
            out[key] = int(val)
    return out


def _limit_val(limits: dict[str, int], snake: str, camel: str, default: int) -> int:
    if snake in limits:
        return int(limits[snake])
    if camel in limits:
        return int(limits[camel])
    return int(default)


def _list_raw_adapters() -> list[tuple[int, Any, dict[str, Any]]]:
    wgpu = _import_wgpu()
    adapters = list(wgpu.gpu.enumerate_adapters_sync())
    items: list[tuple[int, Any, dict[str, Any]]] = []
    for raw_idx, adapter in enumerate(adapters):
        info = _adapter_info_dict(adapter)
        items.append((raw_idx, adapter, info))
    return items


def enumerate_wgpu_adapters() -> list[dict[str, Any]]:
    """Return available wgpu-py adapters ordered hardware GPU first."""
    try:
        raw_items = _list_raw_adapters()
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for idx, (_, adapter, info) in enumerate(raw_items):
        lims = _adapter_limits_dict(adapter)
        name = (
            str(info.get("device") or "").strip()
            or str(info.get("description") or "").strip()
            or getattr(adapter, "summary", "")
            or f"wgpu:{idx}"
        )
        btype = str(info.get("backend_type") or "")
        if btype and btype.lower() not in name.lower():
            name = f"{name} ({btype})"
        max_bind = _limit_val(
            lims,
            "max_storage_buffer_binding_size",
            "maxStorageBufferBindingSize",
            128 * 1024 * 1024,
        )
        max_buf = _limit_val(lims, "max_buffer_size", "maxBufferSize", 256 * 1024 * 1024)
        max_wg_x = _limit_val(
            lims,
            "max_compute_workgroups_per_dimension",
            "maxComputeWorkgroupsPerDimension",
            65535,
        )
        out.append(
            {
                "backend": "wgpu",
                "index": idx,
                "id": f"wgpu:{idx}",
                "name": name,
                "is_hardware_gpu": _adapter_is_hardware(info),
                "supports_fp64": False,
                "device_local_bytes": max_buf,
                "max_storage_binding_bytes": max_bind,
                "max_buffer_bytes": max_buf,
                "max_wg_x": min(max_wg_x, 0x7FFFFFFF),
                "adapter_info": info,
            }
        )
    out.sort(key=lambda d: (0 if d["is_hardware_gpu"] else 1, d["index"]))
    return out


def wgpu_device_info(device_index: int = -1) -> dict[str, Any]:
    """Probe native wgpu availability, adapter metadata, and active limits."""
    try:
        _import_wgpu()
    except RuntimeError as exc:
        return {"available": False, "backend": "wgpu", "reason": str(exc)}
    adapters = enumerate_wgpu_adapters()
    if not adapters:
        return {
            "available": False,
            "backend": "wgpu",
            "reason": "no wgpu adapters found",
        }
    if device_index < 0:
        chosen = adapters[0]
    else:
        matches = [a for a in adapters if a["index"] == device_index]
        if not matches:
            return {
                "available": False,
                "backend": "wgpu",
                "reason": f"invalid wgpu device_index={device_index}",
            }
        chosen = matches[0]
    return {
        "available": True,
        "backend": "wgpu",
        "adapter": chosen["adapter_info"],
        "device_name": chosen["name"],
        "is_hardware_gpu": chosen["is_hardware_gpu"],
        "limits": {
            "maxStorageBufferBindingSize": chosen["max_storage_binding_bytes"],
            "maxBufferSize": chosen["max_buffer_bytes"],
            "maxComputeWorkgroupsPerDimension": chosen["max_wg_x"],
        },
    }


def _slice_spec(spec: Any, start: int, count: int) -> Any:
    from . import SweepSpec

    end = start + count
    n_nodes = spec.n_nodes
    params_2d = np.asarray(spec.params, dtype=np.float32).reshape(spec.n_sweep, n_nodes * 7)
    x0_2d = np.asarray(spec.x0, dtype=np.float32).reshape(spec.n_sweep, 2 * n_nodes)
    return SweepSpec(
        n_sweep=count,
        n_steps=spec.n_steps,
        n_nodes=n_nodes,
        dt=spec.dt,
        istep=spec.istep,
        retain_traces=spec.retain_traces,
        compute_features=spec.compute_features,
        indptr=spec.indptr,
        indices=spec.indices,
        weights=spec.weights,
        idelays=spec.idelays,
        cfun_a=spec.cfun_a,
        cfun_b=spec.cfun_b,
        coupling_scale=np.ascontiguousarray(spec.coupling_scale[start:end]),
        params=np.ascontiguousarray(params_2d[start:end].ravel()),
        x0=np.ascontiguousarray(x0_2d[start:end].ravel()),
        noise_active=spec.noise_active,
        noise_seed=spec.noise_seed,
        nsig0=spec.nsig0,
        nsig1=spec.nsig1,
    )


def _pad4(n_bytes: int) -> int:
    return max(256, (int(n_bytes) + 255) & ~255)


class _WgpuDeviceRunner:
    def __init__(self, raw_idx: int) -> None:
        wgpu = _import_wgpu()
        raw_items = _list_raw_adapters()
        if raw_idx < 0 or raw_idx >= len(raw_items):
            raise RuntimeError(f"Invalid wgpu device index {raw_idx}")
        _, adapter, info = raw_items[raw_idx]
        self.wgpu = wgpu
        self.raw_idx = raw_idx
        self.adapter_info = info
        self.device_name = (
            str(info.get("device") or "").strip()
            or str(info.get("description") or "").strip()
            or f"wgpu:{raw_idx}"
        )
        btype = str(info.get("backend_type") or "")
        if btype and btype.lower() not in self.device_name.lower():
            self.device_name = f"{self.device_name} ({btype})"

        alims = _adapter_limits_dict(adapter)
        req_lims: dict[str, int] = {}
        for snake, camel in (
            ("max_storage_buffer_binding_size", "maxStorageBufferBindingSize"),
            ("max_buffer_size", "maxBufferSize"),
            ("max_compute_workgroups_per_dimension", "maxComputeWorkgroupsPerDimension"),
        ):
            if snake in alims or camel in alims:
                req_lims[snake] = _limit_val(alims, snake, camel, 0)

        try:
            self.device = adapter.request_device_sync(required_limits=req_lims or None)
        except Exception:
            self.device = adapter.request_device_sync()

        dlims = _adapter_limits_dict(self.device)
        self.max_bind = _limit_val(
            dlims,
            "max_storage_buffer_binding_size",
            "maxStorageBufferBindingSize",
            _limit_val(alims, "max_storage_buffer_binding_size", "maxStorageBufferBindingSize", 128 * 1024 * 1024),
        )
        self.max_buf = _limit_val(
            dlims,
            "max_buffer_size",
            "maxBufferSize",
            _limit_val(alims, "max_buffer_size", "maxBufferSize", 256 * 1024 * 1024),
        )
        self.max_wg_x = min(
            _limit_val(
                dlims,
                "max_compute_workgroups_per_dimension",
                "maxComputeWorkgroupsPerDimension",
                65535,
            ),
            0x7FFFFFFF,
        )

        BU = wgpu.BufferUsage
        SS = wgpu.ShaderStage
        BT = wgpu.BufferBindingType

        bgl_entries = [
            {"binding": 0, "visibility": SS.COMPUTE, "buffer": {"type": BT.read_only_storage}},
            {"binding": 1, "visibility": SS.COMPUTE, "buffer": {"type": BT.storage}},
            {"binding": 2, "visibility": SS.COMPUTE, "buffer": {"type": BT.storage}},
            {"binding": 3, "visibility": SS.COMPUTE, "buffer": {"type": BT.storage}},
            {"binding": 4, "visibility": SS.COMPUTE, "buffer": {"type": BT.storage}},
            {"binding": 5, "visibility": SS.COMPUTE, "buffer": {"type": BT.uniform, "min_binding_size": 128}},
            {
                "binding": 6,
                "visibility": SS.COMPUTE,
                "buffer": {"type": BT.uniform, "has_dynamic_offset": True, "min_binding_size": 64},
            },
        ]
        self.bgl = self.device.create_bind_group_layout(entries=bgl_entries)
        self.pl = self.device.create_pipeline_layout(bind_group_layouts=[self.bgl])

        common_wgsl = (SHADER_DIR / "common.wgsl").read_text(encoding="utf-8")
        self.pipelines = []
        for fname in SHADER_FILES:
            src = common_wgsl + "\n" + (SHADER_DIR / fname).read_text(encoding="utf-8")
            sm = self.device.create_shader_module(code=src)
            pipe = self.device.create_compute_pipeline(
                layout=self.pl,
                compute={"module": sm, "entry_point": "main"},
            )
            self.pipelines.append(pipe)

        self.dl_pipelines = None
        self.buf_usage_rw = BU.STORAGE | BU.COPY_SRC | BU.COPY_DST
        self.buf_static = None
        self.buf_sim = None
        self.buf_mf = None
        self.buf_out = None
        self.buf_flags = None
        self.buf_ubo = self.device.create_buffer(size=256, usage=BU.UNIFORM | BU.COPY_DST)
        self.buf_pc = None
        self.read_out = None
        self.read_flags = None

        self.caps: dict[str, int] = {
            "static": 0,
            "sim": 0,
            "mf": 0,
            "out": 0,
            "flags": 0,
            "pc": 0,
            "read_out": 0,
            "read_flags": 0,
        }
        self._bg = None
        self._bg_key: tuple[int, ...] = ()

    def _ensure_buf(self, name: str, req_bytes: int, usage: int):
        target = _pad4(req_bytes)
        cur = getattr(self, f"buf_{name}" if not name.startswith("read_") else name)
        if cur is not None and self.caps[name] >= target:
            return cur
        alloc = _pad4(target + target // 4)
        new_buf = self.device.create_buffer(size=alloc, usage=usage)
        if name.startswith("read_"):
            setattr(self, name, new_buf)
        else:
            setattr(self, f"buf_{name}", new_buf)
        self.caps[name] = alloc
        return new_buf

    def _get_bind_group(self):
        key = (
            id(self.buf_static),
            id(self.buf_sim),
            id(self.buf_mf),
            id(self.buf_out),
            id(self.buf_flags),
            id(self.buf_ubo),
            id(self.buf_pc),
        )
        if self._bg is not None and self._bg_key == key:
            return self._bg
        entries = [
            {"binding": 0, "resource": {"buffer": self.buf_static, "offset": 0, "size": self.caps["static"]}},
            {"binding": 1, "resource": {"buffer": self.buf_sim, "offset": 0, "size": self.caps["sim"]}},
            {"binding": 2, "resource": {"buffer": self.buf_mf, "offset": 0, "size": self.caps["mf"]}},
            {"binding": 3, "resource": {"buffer": self.buf_out, "offset": 0, "size": self.caps["out"]}},
            {"binding": 4, "resource": {"buffer": self.buf_flags, "offset": 0, "size": self.caps["flags"]}},
            {"binding": 5, "resource": {"buffer": self.buf_ubo, "offset": 0, "size": 128}},
            {"binding": 6, "resource": {"buffer": self.buf_pc, "offset": 0, "size": 64}},
        ]
        self._bg = self.device.create_bind_group(layout=self.bgl, entries=entries)
        self._bg_key = key
        return self._bg

    def ensure_dl(self):
        if self.dl_pipelines is not None:
            return
        common = (DL_SHADER_DIR / "dl_common.wgsl").read_text(encoding="utf-8")
        pipes = []
        for fname in sorted(p.name for p in DL_SHADER_DIR.glob("[0-9][0-9]_*.wgsl")):
            sm = self.device.create_shader_module(code=common + "\n" + (DL_SHADER_DIR / fname).read_text(encoding="utf-8"))
            pipes.append(self.device.create_compute_pipeline(
                layout=self.pl, compute={"module": sm, "entry_point": "main"}))
        self.dl_pipelines = pipes

    def run_tape(self, tape_args):
        """Execute a generic training tape (see gpulite.dl). tape_args from dl.backends.tape_arrays."""
        t0 = time.perf_counter()
        self.ensure_dl()
        t1 = time.perf_counter()
        static, sim_init, meta, pc, sim_total, mf_total, out_total = tape_args
        chunks = []
        for s0 in range(0, meta.shape[0], 4096):
            m = meta[s0:s0 + 4096].copy()
            m[:, 2] = np.arange(m.shape[0], dtype=np.uint32) * 256
            chunks.append({"n_cmds": m.shape[0], "cmd_meta": m, "pc_words": np.ascontiguousarray(pc[s0:s0 + 4096])})
        plan = {"chunks": chunks, "static_words": np.ascontiguousarray(static).view(np.uint32),
                "sim_init_words": np.ascontiguousarray(sim_init).view(np.uint32),
                "ubo_words": np.zeros(32, np.uint32), "sim_total_words": sim_total,
                "mf_total_words": mf_total, "out_total_words": out_total, "flags_total_words": 0}
        out_words, _ = self._exec(plan, self.dl_pipelines, 12)
        t2 = time.perf_counter()
        return {"out": out_words.view(np.float32).copy(), "device_name": self.device_name,
                "timings": {"init_compile_s": t1 - t0, "gpu_exec_map_s": t2 - t1}}

    def _exec(self, plan, pipes, npipes):
        """Run a prepared command plan; returns (out_words, flags_words)."""
        BU = self.wgpu.BufferUsage
        chunks = plan["chunks"]
        max_pc_b = max((int(ch["pc_words"].nbytes) for ch in chunks), default=256)

        st_arr = plan["static_words"]
        sim_init_arr = plan["sim_init_words"]
        ubo_arr = plan["ubo_words"]

        st_b = int(st_arr.nbytes)
        sim_b = int(plan["sim_total_words"]) * 4
        mf_b = int(plan["mf_total_words"]) * 4
        out_b = int(plan["out_total_words"]) * 4
        flg_b = int(plan["flags_total_words"]) * 4

        self._ensure_buf("static", st_b, self.buf_usage_rw)
        self._ensure_buf("sim", sim_b, self.buf_usage_rw)
        self._ensure_buf("mf", mf_b, self.buf_usage_rw)
        self._ensure_buf("out", out_b, self.buf_usage_rw)
        self._ensure_buf("flags", flg_b, self.buf_usage_rw)
        self._ensure_buf("pc", max_pc_b, BU.UNIFORM | BU.COPY_DST)
        self._ensure_buf("read_out", out_b, BU.COPY_DST | BU.MAP_READ)
        self._ensure_buf("read_flags", flg_b, BU.COPY_DST | BU.MAP_READ)

        bg = self._get_bind_group()
        q = self.device.queue
        if st_b > 0:
            q.write_buffer(self.buf_static, 0, memoryview(st_arr).cast("B"))
        if int(sim_init_arr.nbytes) > 0:
            q.write_buffer(self.buf_sim, 0, memoryview(sim_init_arr).cast("B"))
        q.write_buffer(self.buf_ubo, 0, memoryview(ubo_arr).cast("B"))

        zeros_mf = b"\x00" * min(mf_b, 4 * 1024 * 1024)
        for ci, ch in enumerate(chunks):
            pc_arr = ch["pc_words"]
            if int(pc_arr.nbytes) > 0:
                q.write_buffer(self.buf_pc, 0, memoryview(pc_arr).cast("B"))
            enc = self.device.create_command_encoder()
            if ci == 0:
                for buf, bsz in (
                    (self.buf_mf, mf_b),
                    (self.buf_out, out_b),
                    (self.buf_flags, flg_b),
                ):
                    if bsz <= 0:
                        continue
                    if hasattr(enc, "clear_buffer"):
                        enc.clear_buffer(buf, 0, bsz)
                    else:
                        q.write_buffer(buf, 0, b"\x00" * bsz)
                        if len(zeros_mf) < 0:
                            pass

            n_cmds = int(ch["n_cmds"])
            meta = ch["cmd_meta"]
            last_pid = -1
            cpass = enc.begin_compute_pass()
            for k in range(n_cmds):
                pid = int(meta[k, 0])
                wg_x = int(meta[k, 1])
                pc_off = int(meta[k, 2])
                if wg_x <= 0 or pid >= npipes:
                    continue
                if pid != last_pid:
                    cpass.set_pipeline(pipes[pid])
                    last_pid = pid
                cpass.set_bind_group(0, bg, [pc_off])
                cpass.dispatch_workgroups(min(wg_x, self.max_wg_x), 1, 1)
            cpass.end()

            if ci + 1 == len(chunks):
                if out_b > 0:
                    enc.copy_buffer_to_buffer(self.buf_out, 0, self.read_out, 0, out_b)
                if flg_b > 0:
                    enc.copy_buffer_to_buffer(self.buf_flags, 0, self.read_flags, 0, flg_b)
            q.submit([enc.finish()])

        if out_b > 0:
            self.read_out.map_sync(self.wgpu.MapMode.READ)
            out_words = np.frombuffer(self.read_out.read_mapped(0, out_b), dtype=np.uint32).copy()
            self.read_out.unmap()
        else:
            out_words = np.empty(0, dtype=np.uint32)

        if flg_b > 0:
            self.read_flags.map_sync(self.wgpu.MapMode.READ)
            flags_words = np.frombuffer(self.read_flags.read_mapped(0, flg_b), dtype=np.uint32).copy()
            self.read_flags.unmap()
        else:
            flags_words = np.empty(0, dtype=np.uint32)
        return out_words, flags_words

    def run_batch(self, spec: Any, row_seed_offset: int) -> tuple[dict[str, Any], dict[str, float]]:
        BU = self.wgpu.BufferUsage
        t_p0 = time.perf_counter()
        plan = _gpulite_cpp.prepare_gpu_sweep(
            int(spec.n_sweep),
            int(spec.n_steps),
            int(spec.n_nodes),
            float(spec.dt),
            int(spec.istep),
            bool(spec.retain_traces),
            bool(spec.compute_features),
            np.ascontiguousarray(spec.indptr, dtype=np.int32).reshape(-1),
            np.ascontiguousarray(spec.indices, dtype=np.int32).reshape(-1),
            np.ascontiguousarray(spec.weights, dtype=np.float32).reshape(-1),
            np.ascontiguousarray(spec.idelays, dtype=np.uint32).reshape(-1),
            float(spec.cfun_a),
            float(spec.cfun_b),
            np.ascontiguousarray(spec.coupling_scale, dtype=np.float32).reshape(-1),
            np.ascontiguousarray(spec.params, dtype=np.float32).reshape(-1),
            np.ascontiguousarray(spec.x0, dtype=np.float32).reshape(-1),
            bool(spec.noise_active),
            int(spec.noise_seed),
            float(spec.nsig0),
            float(spec.nsig1),
            int(row_seed_offset),
            int(self.max_wg_x),
        )
        t_p1 = time.perf_counter()

        t_g0 = time.perf_counter()
        out_words, flags_words = self._exec(plan, self.pipelines, 6)
        t_g1 = time.perf_counter()

        t_u0 = time.perf_counter()
        res = _gpulite_cpp.unpack_gpu_sweep(
            int(plan["n_sweep"]),
            int(plan["n_emit"]),
            int(plan["n_nodes"]),
            bool(plan["has_traces"]),
            bool(plan["has_features"]),
            int(plan["feat_out_off_words"]),
            np.ascontiguousarray(out_words, dtype=np.uint32),
            np.ascontiguousarray(flags_words, dtype=np.uint32),
        )
        t_u1 = time.perf_counter()
        return res, {
            "prepare_s": t_p1 - t_p0,
            "gpu_exec_map_s": t_g1 - t_g0,
            "unpack_s": t_u1 - t_u0,
        }


def _get_runner(device_index: int) -> tuple[_WgpuDeviceRunner, float]:
    adapters = enumerate_wgpu_adapters()
    if not adapters:
        raise RuntimeError("No native wgpu adapters found")
    if device_index < 0:
        raw_idx = int(adapters[0]["index"])
    else:
        matches = [a for a in adapters if a["index"] == device_index]
        if not matches:
            raise RuntimeError(f"Invalid wgpu device_index={device_index}")
        raw_idx = int(matches[0]["index"])
    if raw_idx in _RUNNER_CACHE:
        return _RUNNER_CACHE[raw_idx], 0.0
    t0 = time.perf_counter()
    runner = _WgpuDeviceRunner(raw_idx)
    t1 = time.perf_counter()
    _RUNNER_CACHE[raw_idx] = runner
    return runner, t1 - t0


def sweep_wgpu_native(spec: Any, *, device_index: int = -1) -> dict[str, Any]:
    """Execute an MPR sweep via native wgpu-py."""
    t_all0 = time.perf_counter()
    runner, init_s = _get_runner(device_index)

    max_idelay = int(spec.idelays.max()) if spec.idelays.size > 0 else 0
    h_cap = 4
    while h_cap < max_idelay + 4:
        h_cap <<= 1
    n_emit = (spec.n_steps // spec.istep) if spec.istep > 0 else 0

    b_cap = _gpulite_cpp.compute_max_batch_size(
        int(spec.n_nodes),
        int(h_cap),
        int(n_emit),
        bool(spec.retain_traces),
        bool(spec.compute_features),
        int(runner.max_bind),
        int(runner.max_buf),
        int(spec.n_sweep),
    )

    sub_results: list[dict[str, Any]] = []
    timings = {
        "init_compile_s": init_s,
        "prepare_s": 0.0,
        "gpu_exec_map_s": 0.0,
        "unpack_s": 0.0,
    }
    for start in range(0, spec.n_sweep, b_cap):
        count = min(b_cap, spec.n_sweep - start)
        sub_spec = spec if (start == 0 and count == spec.n_sweep) else _slice_spec(spec, start, count)
        sr, tm = runner.run_batch(sub_spec, row_seed_offset=start)
        sub_results.append(sr)
        for k in ("prepare_s", "gpu_exec_map_s", "unpack_s"):
            timings[k] += tm[k]

    if len(sub_results) == 1:
        merged = sub_results[0]
    else:
        merged = {
            "n_sweep": spec.n_sweep,
            "n_emit": sub_results[0]["n_emit"],
            "n_nodes": spec.n_nodes,
            "had_nonfinite": np.concatenate([r["had_nonfinite"] for r in sub_results], axis=0),
            "traces": (
                np.concatenate([r["traces"] for r in sub_results], axis=0)
                if sub_results[0]["traces"] is not None
                else None
            ),
            "features": (
                {
                    k: np.concatenate([r["features"][k] for r in sub_results], axis=0)
                    for k in ("mean", "std", "skewness", "kurtosis")
                }
                if sub_results[0]["features"] is not None
                else None
            ),
        }

    merged["backend"] = "wgpu"
    merged["device_used"] = f"wgpu:{runner.device_name}"
    merged["device_name"] = runner.device_name
    merged["adapter"] = runner.adapter_info
    merged["gpu_batch_size"] = int(b_cap)
    merged["timings"] = timings
    merged["wall_s"] = time.perf_counter() - t_all0
    return merged


def run_tape_wgpu(tape_args, device_index: int = -1) -> dict[str, Any]:
    """Run a generic training tape on native wgpu (WGSL kernels, Vulkan/Metal/DX12 backend)."""
    runner, init_s = _get_runner(device_index)
    res = runner.run_tape(tape_args)
    res["timings"]["init_compile_s"] += init_s
    return res
