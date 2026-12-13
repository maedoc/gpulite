"""pyjs + WebGPU compute executor for gpulite MPR sweeps."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from . import _gpulite_cpp

_SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_SHADER_FILES = (
    "0_ring_init.wgsl",
    "1_proj_csr_2step.wgsl",
    "2_mpr_heun_fused.wgsl",
    "3_mon_window_avg.wgsl",
    "4_feat_online_update.wgsl",
    "5_feat_online_finalize.wgsl",
)

_RUNNER_JS = r"""
if (!globalThis.__gpuliteWebGPURunner) {
  class GpuliteWebGPURunner {
    constructor() {
      this.ready = false;
      this.initPromise = null;
      this.adapter = null;
      this.device = null;
      this.adapterInfo = {};
      this.bgl = null;
      this.pipelineLayout = null;
      this.pipelines = [];
      this.dlPipelines = [];
      this.activePipes = null;
      this.bindGroup = null;
      this.staticBuf = null;
      this.simBuf = null;
      this.mfBuf = null;
      this.outBuf = null;
      this.flagsBuf = null;
      this.uboBuf = null;
      this.pcBuf = null;
      this.outStage = null;
      this.flagsStage = null;
      this.caps = { static: 0, sim: 0, mf: 0, out: 0, flags: 0, pc: 0 };
      this.lastErrors = [];
    }

    _toU32View(arr) {
      return new Uint32Array(arr.buffer, arr.byteOffset, arr.byteLength >>> 2);
    }

    async ensureReady(shaderSources) {
      if (this.ready) return this.info();
      if (this.initPromise) return await this.initPromise;
      this.initPromise = this._init(shaderSources);
      try {
        return await this.initPromise;
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    }

    async _init(shaderSources) {
      if (typeof navigator === "undefined" || !navigator.gpu) {
        throw new Error("navigator.gpu is unavailable in this browser/worker context");
      }
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (!adapter) {
        throw new Error("navigator.gpu.requestAdapter() returned null (no GPU adapter)");
      }
      this.adapter = adapter;

      let rawInfo = {};
      try {
        if (adapter.info) {
          rawInfo = adapter.info;
        } else if (typeof adapter.requestAdapterInfo === "function") {
          rawInfo = await adapter.requestAdapterInfo();
        }
      } catch (_e) {
        rawInfo = {};
      }
      this.adapterInfo = {
        vendor: String(rawInfo.vendor || ""),
        architecture: String(rawInfo.architecture || ""),
        device: String(rawInfo.device || ""),
        description: String(rawInfo.description || ""),
        isFallbackAdapter: Boolean(
          rawInfo.isFallbackAdapter !== undefined
            ? rawInfo.isFallbackAdapter
            : adapter.isFallbackAdapter
        ),
      };

      const wantMaxBinding = Math.min(
        Number(adapter.limits.maxStorageBufferBindingSize || (128 * 1024 * 1024)),
        1024 * 1024 * 1024
      );
      const wantMaxBuffer = Math.min(
        Number(adapter.limits.maxBufferSize || (256 * 1024 * 1024)),
        2 * 1024 * 1024 * 1024 - 4
      );
      const device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: wantMaxBinding,
          maxBufferSize: wantMaxBuffer,
        },
      });
      this.device = device;
      device.addEventListener("uncapturederror", (ev) => {
        const msg = ev && ev.error ? ev.error.message : String(ev);
        this.lastErrors.push(msg);
      });

      this.bgl = device.createBindGroupLayout({
        label: "gpulite_bgl",
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
        ],
      });
      this.pipelineLayout = device.createPipelineLayout({
        label: "gpulite_layout",
        bindGroupLayouts: [this.bgl],
      });

      this.pipelines = [];
      for (let i = 0; i < shaderSources.length; i++) {
        const code = String(shaderSources[i]);
        device.pushErrorScope("validation");
        const mod = device.createShaderModule({ label: "gpulite_" + i, code });
        const compInfo = await mod.getCompilationInfo();
        const errs = (compInfo.messages || []).filter((m) => m.type === "error");
        if (errs.length > 0) {
          await device.popErrorScope();
          throw new Error(
            "WGSL compile error in shader " + i + ": " +
            errs.map((m) => "L" + m.lineNum + ":" + m.linePos + " " + m.message).join("; ")
          );
        }
        const pipe = await device.createComputePipelineAsync({
          label: "gpulite_pipe_" + i,
          layout: this.pipelineLayout,
          compute: { module: mod, entryPoint: "main" },
        });
        const valErr = await device.popErrorScope();
        if (valErr) {
          throw new Error("Pipeline validation error in shader " + i + ": " + valErr.message);
        }
        this.pipelines.push(pipe);
      }

      this.activePipes = this.pipelines;
      this.uboBuf = device.createBuffer({
        label: "gpulite_ubo",
        size: 128,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.ready = true;
      return this.info();
    }

    async ensureDl(sources) {
      if (this.dlPipelines.length > 0) return;
      const device = this.device;
      for (let i = 0; i < sources.length; i++) {
        device.pushErrorScope("validation");
        const mod = device.createShaderModule({ label: "gpulite_dl_" + i, code: String(sources[i]) });
        const compInfo = await mod.getCompilationInfo();
        const errs = (compInfo.messages || []).filter((m) => m.type === "error");
        if (errs.length > 0) {
          await device.popErrorScope();
          throw new Error("WGSL compile error in dl shader " + i + ": " +
            errs.map((m) => "L" + m.lineNum + ":" + m.linePos + " " + m.message).join("; "));
        }
        const pipe = await device.createComputePipelineAsync({
          label: "gpulite_dl_pipe_" + i, layout: this.pipelineLayout,
          compute: { module: mod, entryPoint: "main" },
        });
        const valErr = await device.popErrorScope();
        if (valErr) throw new Error("Pipeline validation error in dl shader " + i + ": " + valErr.message);
        this.dlPipelines.push(pipe);
      }
    }

    setProgram(name) {
      this.activePipes = name === "dl" ? this.dlPipelines : this.pipelines;
    }

    info() {
      if (!this.device) {
        return { available: false };
      }
      return {
        available: true,
        adapter: this.adapterInfo,
        limits: {
          maxStorageBufferBindingSize: Number(this.device.limits.maxStorageBufferBindingSize),
          maxBufferSize: Number(this.device.limits.maxBufferSize),
          maxComputeWorkgroupsPerDimension: Number(this.device.limits.maxComputeWorkgroupsPerDimension),
          maxComputeWorkgroupStorageSize: Number(this.device.limits.maxComputeWorkgroupStorageSize),
        },
      };
    }

    _ensureBuffers(staticBytes, simBytes, mfBytes, outBytes, flagsBytes, pcBytes) {
      const dev = this.device;
      let rebind = !this.bindGroup;
      const align4 = (n) => Math.max(64, (n + 3) & ~3);
      const growCap = (need, cur) => (need <= cur ? cur : Math.max(need, cur * 2));

      const sNeed = align4(staticBytes);
      if (sNeed > this.caps.static) {
        if (this.staticBuf) this.staticBuf.destroy();
        this.caps.static = growCap(sNeed, this.caps.static);
        this.staticBuf = dev.createBuffer({
          size: this.caps.static,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      const simNeed = align4(simBytes);
      if (simNeed > this.caps.sim) {
        if (this.simBuf) this.simBuf.destroy();
        this.caps.sim = simNeed;
        this.simBuf = dev.createBuffer({
          size: this.caps.sim,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      const mfNeed = align4(mfBytes);
      if (mfNeed > this.caps.mf) {
        if (this.mfBuf) this.mfBuf.destroy();
        this.caps.mf = mfNeed;
        this.mfBuf = dev.createBuffer({
          size: this.caps.mf,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      const outNeed = align4(outBytes);
      if (outNeed > this.caps.out) {
        if (this.outBuf) this.outBuf.destroy();
        if (this.outStage) this.outStage.destroy();
        this.caps.out = outNeed;
        this.outBuf = dev.createBuffer({
          size: this.caps.out,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.outStage = dev.createBuffer({
          size: this.caps.out,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      const flgNeed = align4(flagsBytes);
      if (flgNeed > this.caps.flags) {
        if (this.flagsBuf) this.flagsBuf.destroy();
        if (this.flagsStage) this.flagsStage.destroy();
        this.caps.flags = growCap(flgNeed, this.caps.flags);
        this.flagsBuf = dev.createBuffer({
          size: this.caps.flags,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.flagsStage = dev.createBuffer({
          size: this.caps.flags,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      const pcNeed = Math.max(256, align4(pcBytes));
      if (pcNeed > this.caps.pc) {
        if (this.pcBuf) this.pcBuf.destroy();
        this.caps.pc = growCap(pcNeed, this.caps.pc);
        this.pcBuf = dev.createBuffer({
          size: this.caps.pc,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      if (rebind) {
        this.bindGroup = dev.createBindGroup({
          layout: this.bgl,
          entries: [
            { binding: 0, resource: { buffer: this.staticBuf, offset: 0, size: this.caps.static } },
            { binding: 1, resource: { buffer: this.simBuf, offset: 0, size: this.caps.sim } },
            { binding: 2, resource: { buffer: this.mfBuf, offset: 0, size: this.caps.mf } },
            { binding: 3, resource: { buffer: this.outBuf, offset: 0, size: this.caps.out } },
            { binding: 4, resource: { buffer: this.flagsBuf, offset: 0, size: this.caps.flags } },
            { binding: 5, resource: { buffer: this.uboBuf, offset: 0, size: 128 } },
            { binding: 6, resource: { buffer: this.pcBuf, offset: 0, size: 64 } },
          ],
        });
      }
    }

    uploadInputs(
      staticArr,
      simInitArr,
      uboArr,
      simTotalWords,
      mfTotalWords,
      outTotalWords,
      flagsTotalWords,
      maxPcWords
    ) {
      const staticU32 = this._toU32View(staticArr);
      const simInitU32 = this._toU32View(simInitArr);
      const uboU32 = this._toU32View(uboArr);
      this._ensureBuffers(
        staticU32.byteLength,
        simTotalWords * 4,
        mfTotalWords * 4,
        outTotalWords * 4,
        flagsTotalWords * 4,
        maxPcWords * 4
      );
      this.lastErrors.length = 0;
      const q = this.device.queue;
      q.writeBuffer(this.staticBuf, 0, staticU32);
      q.writeBuffer(this.simBuf, 0, simInitU32);
      q.writeBuffer(this.uboBuf, 0, uboU32);

      // Clear zero-initialized arenas on GPU
      const enc = this.device.createCommandEncoder();
      enc.clearBuffer(this.mfBuf, 0, mfTotalWords * 4);
      enc.clearBuffer(this.outBuf, 0, outTotalWords * 4);
      enc.clearBuffer(this.flagsBuf, 0, flagsTotalWords * 4);
      q.submit([enc.finish()]);
    }

    uploadChunk(metaArr, pcArr) {
      const metaU32 = this._toU32View(metaArr);
      const pcU32 = this._toU32View(pcArr);
      this._curMeta = new Uint32Array(metaU32);
      this.device.queue.writeBuffer(this.pcBuf, 0, pcU32);
    }

    async dispatchChunk(isLast, outTotalWords, flagsTotalWords, waitWorkDone) {
      const dev = this.device;
      const meta = this._curMeta;
      const nCmds = (meta.length / 3) | 0;

      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      let lastPipe = -1;
      for (let i = 0; i < nCmds; i++) {
        const pid = meta[i * 3 + 0];
        const wgX = meta[i * 3 + 1];
        const pcOff = meta[i * 3 + 2];
        if (wgX === 0) continue;
        if (pid !== lastPipe) {
          pass.setPipeline((this.activePipes || this.pipelines)[pid]);
          lastPipe = pid;
        }
        pass.setBindGroup(0, this.bindGroup, [pcOff]);
        pass.dispatchWorkgroups(wgX, 1, 1);
      }
      pass.end();

      if (isLast) {
        enc.copyBufferToBuffer(this.outBuf, 0, this.outStage, 0, outTotalWords * 4);
        enc.copyBufferToBuffer(this.flagsBuf, 0, this.flagsStage, 0, flagsTotalWords * 4);
      }
      dev.queue.submit([enc.finish()]);

      if (waitWorkDone && !isLast) {
        await dev.queue.onSubmittedWorkDone();
      }
      if (isLast) {
        await Promise.all([
          this.outStage.mapAsync(GPUMapMode.READ, 0, outTotalWords * 4),
          this.flagsStage.mapAsync(GPUMapMode.READ, 0, flagsTotalWords * 4),
        ]);
      }
      if (this.lastErrors.length > 0) {
        throw new Error("WebGPU uncaptured error: " + this.lastErrors.join("; "));
      }
    }

    readMappedAndUnmap(outDstArr, flagsDstArr, outTotalWords, flagsTotalWords) {
      const outDst = this._toU32View(outDstArr);
      const flagsDst = this._toU32View(flagsDstArr);
      const outMapped = new Uint32Array(
        this.outStage.getMappedRange(0, outTotalWords * 4)
      );
      const flagsMapped = new Uint32Array(
        this.flagsStage.getMappedRange(0, flagsTotalWords * 4)
      );
      outDst.set(outMapped);
      flagsDst.set(flagsMapped);
      this.outStage.unmap();
      this.flagsStage.unmap();
    }
  }
  globalThis.__gpuliteWebGPURunner = new GpuliteWebGPURunner();
}
return globalThis.__gpuliteWebGPURunner;
"""


_SYNC_WORKER_BODY_JS = r"""
"use strict";
const runner = (new Function(__RUNNER_JS_JSON__))();
const enc = new TextEncoder();
function reply(ctrlSab, metaSab, status, obj) {
  const ctrl = new Int32Array(ctrlSab);
  const meta = new Uint8Array(metaSab);
  const bytes = enc.encode(JSON.stringify(obj));
  const n = Math.min(bytes.length, meta.length);
  meta.set(bytes.subarray(0, n), 0);
  Atomics.store(ctrl, 1, n);
  Atomics.store(ctrl, 0, status);
  Atomics.notify(ctrl, 0, 1);
}
self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.op === "init") {
      const info = await runner.ensureReady(m.shaderSources);
      reply(m.ctrlSab, m.metaSab, 1, info);
    } else if (m.op === "ensureDl") {
      await runner.ensureDl(m.dlSources);
      reply(m.ctrlSab, m.metaSab, 1, { ok: true });
    } else if (m.op === "runBatch") {
      runner.setProgram(m.program);
      try {
        runner.uploadInputs(
          new Uint32Array(m.staticBuf),
          new Uint32Array(m.simInitBuf),
          new Uint32Array(m.uboBuf),
          m.simTotal,
          m.mfTotal,
          m.outTotal,
          m.flagsTotal,
          m.maxPcWords
        );
        const nChunks = m.chunkMetas.length;
        for (let i = 0; i < nChunks; i++) {
          runner.uploadChunk(
            new Uint32Array(m.chunkMetas[i]),
            new Uint32Array(m.chunkPcs[i])
          );
          await runner.dispatchChunk(
            i === nChunks - 1,
            m.outTotal,
            m.flagsTotal,
            m.syncPerChunk
          );
        }
        const outView = new Uint32Array(m.outSab, 0, m.outTotal);
        const flagsView = new Uint32Array(m.outSab, m.outTotal * 4, m.flagsTotal);
        runner.readMappedAndUnmap(outView, flagsView, m.outTotal, m.flagsTotal);
      } finally {
        runner.setProgram("sweep");
      }
      reply(m.ctrlSab, m.metaSab, 1, { ok: true });
    } else {
      throw new Error("Unknown sync WebGPU worker op: " + m.op);
    }
  } catch (err) {
    const msg = err && err.stack ? String(err.stack) : String(err);
    reply(m.ctrlSab, m.metaSab, -1, { error: msg });
  }
};
"""


def render_sync_worker_js() -> str:
    """Render standalone JS for pre-spawning the sync WebGPU helper worker at kernel boot."""
    import json as _json

    return _SYNC_WORKER_BODY_JS.replace("__RUNNER_JS_JSON__", _json.dumps(_RUNNER_JS))


_SYNC_BRIDGE_JS = r"""
if (!globalThis.__gpuliteSyncWebGPUBridge) {
  const WORKER_SRC = __WORKER_SRC_JSON__;

  class GpuliteSyncWebGPUBridge {
    constructor() {
      this.worker = null;
      this.ready = false;
      this.dlReady = false;
      this.cachedInfo = null;
      this.ctrlSab = null;
      this.metaSab = null;
      this.outSab = null;
      this.dec = new TextDecoder();
      this._pendingMetas = [];
      this._pendingPcs = [];
    }

    beginChunks() {
      this._pendingMetas = [];
      this._pendingPcs = [];
    }

    pushChunk(metaArr, pcArr) {
      this._pendingMetas.push(this._copyBuf(metaArr));
      this._pendingPcs.push(this._copyBuf(pcArr));
    }

    canSync() {
      return (
        typeof SharedArrayBuffer !== "undefined" &&
        typeof Atomics !== "undefined" &&
        typeof Atomics.wait === "function" &&
        typeof Worker !== "undefined" &&
        typeof URL !== "undefined" &&
        typeof URL.createObjectURL === "function" &&
        typeof self !== "undefined" &&
        typeof self.document === "undefined"
      );
    }

    _ensureWorker() {
      if (this.worker) return;
      if (!this.canSync()) {
        throw new Error(
          "Sync WebGPU requires crossOriginIsolated Worker context (SharedArrayBuffer + Atomics.wait)"
        );
      }
      this.ctrlSab = new SharedArrayBuffer(64);
      this.metaSab = new SharedArrayBuffer(65536);
      this.outSab = new SharedArrayBuffer(4096);
      if (globalThis.__gpuliteSyncWorker) {
        this.worker = globalThis.__gpuliteSyncWorker;
      } else {
        const blob = new Blob([WORKER_SRC], { type: "application/javascript" });
        const url = URL.createObjectURL(blob);
        this.worker = new Worker(url);
      }
      this.worker.onerror = (ev) => {
        const ctrl = new Int32Array(this.ctrlSab);
        const meta = new Uint8Array(this.metaSab);
        const bytes = new TextEncoder().encode(
          JSON.stringify({ error: "WebGPU worker error: " + (ev && ev.message ? ev.message : String(ev)) })
        );
        meta.set(bytes.subarray(0, Math.min(bytes.length, meta.length)), 0);
        Atomics.store(ctrl, 1, Math.min(bytes.length, meta.length));
        Atomics.store(ctrl, 0, -1);
        Atomics.notify(ctrl, 0, 1);
      };
    }

    _rpc(msg, transfers, timeoutMs = 120000) {
      this._ensureWorker();
      const ctrl = new Int32Array(this.ctrlSab);
      Atomics.store(ctrl, 0, 0);
      Atomics.store(ctrl, 1, 0);
      msg.ctrlSab = this.ctrlSab;
      msg.metaSab = this.metaSab;
      this.worker.postMessage(msg, transfers || []);
      const res = Atomics.wait(ctrl, 0, 0, timeoutMs);
      if (res === "timed-out") {
        throw new Error("Sync WebGPU worker timed out after " + timeoutMs + " ms");
      }
      const status = Atomics.load(ctrl, 0);
      const n = Atomics.load(ctrl, 1);
      const copy = new Uint8Array(n);
      copy.set(new Uint8Array(this.metaSab, 0, n));
      const payload = n > 0 ? JSON.parse(this.dec.decode(copy)) : {};
      if (status !== 1) {
        throw new Error(payload.error || "Sync WebGPU worker call failed");
      }
      return payload;
    }

    _copyBuf(arr) {
      const view = new Uint32Array(arr.buffer, arr.byteOffset, arr.byteLength >>> 2);
      const out = new Uint32Array(view.length);
      out.set(view);
      return out.buffer;
    }

    ensureReadySync(shaderSources) {
      if (this.ready && this.cachedInfo) return this.cachedInfo;
      const info = this._rpc({ op: "init", shaderSources: Array.from(shaderSources) });
      this.ready = true;
      this.cachedInfo = info;
      return info;
    }

    ensureDlSync(dlSources) {
      if (this.dlReady) return;
      this._rpc({ op: "ensureDl", dlSources: Array.from(dlSources) });
      this.dlReady = true;
    }

    runBatchSync(
      program,
      staticArr,
      simInitArr,
      uboArr,
      simTotal,
      mfTotal,
      outTotal,
      flagsTotal,
      maxPcWords,
      syncPerChunk,
      outDstArr,
      flagsDstArr
    ) {
      const needBytes = Math.max(4096, (outTotal + flagsTotal) * 4);
      if (!this.outSab || this.outSab.byteLength < needBytes) {
        this.outSab = new SharedArrayBuffer(Math.max(needBytes, Math.ceil(needBytes * 1.25)));
      }
      const staticBuf = this._copyBuf(staticArr);
      const simInitBuf = this._copyBuf(simInitArr);
      const uboBuf = this._copyBuf(uboArr);
      const chunkMetas = this._pendingMetas;
      const chunkPcs = this._pendingPcs;
      this._pendingMetas = [];
      this._pendingPcs = [];
      const transfers = [staticBuf, simInitBuf, uboBuf, ...chunkMetas, ...chunkPcs];
      this._rpc(
        {
          op: "runBatch",
          program,
          staticBuf,
          simInitBuf,
          uboBuf,
          simTotal,
          mfTotal,
          outTotal,
          flagsTotal,
          maxPcWords,
          chunkMetas,
          chunkPcs,
          syncPerChunk: Boolean(syncPerChunk),
          outSab: this.outSab,
        },
        transfers
      );
      const outDst = new Uint32Array(outDstArr.buffer, outDstArr.byteOffset, outDstArr.byteLength >>> 2);
      const flagsDst = new Uint32Array(flagsDstArr.buffer, flagsDstArr.byteOffset, flagsDstArr.byteLength >>> 2);
      outDst.set(new Uint32Array(this.outSab, 0, outTotal));
      flagsDst.set(new Uint32Array(this.outSab, outTotal * 4, flagsTotal));
    }
  }
  globalThis.__gpuliteSyncWebGPUBridge = new GpuliteSyncWebGPUBridge();
}
return globalThis.__gpuliteSyncWebGPUBridge;
"""


def _get_sync_bridge():
    import json as _json
    import pyjs

    src = _SYNC_BRIDGE_JS.replace("__WORKER_SRC_JSON__", _json.dumps(render_sync_worker_js()))
    return pyjs.js.Function(src)(), pyjs


def webgpu_sync_available() -> bool:
    """Return True if synchronous WebGPU execution via SharedArrayBuffer+Worker is available."""
    try:
        bridge, pyjs = _get_sync_bridge()
        return bool(pyjs.to_py(bridge.canSync())) and bool(
            pyjs.to_py(pyjs.js.Reflect.has(pyjs.js.navigator, "gpu"))
        )
    except Exception:
        return False


def webgpu_device_info_sync() -> dict[str, Any]:
    """Synchronously probe browser WebGPU availability, adapter info, and active limits."""
    try:
        bridge, pyjs = _get_sync_bridge()
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
    if not bool(pyjs.to_py(bridge.canSync())):
        return {
            "available": False,
            "reason": "Sync WebGPU requires crossOriginIsolated Worker (SharedArrayBuffer + Atomics.wait)",
        }
    if not bool(pyjs.to_py(pyjs.js.Reflect.has(pyjs.js.navigator, "gpu"))):
        return {"available": False, "reason": "navigator.gpu missing"}
    try:
        info = bridge.ensureReadySync(pyjs.to_js(_load_shader_sources()))
        return pyjs.to_py(info)
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _run_gpu_batch_sync(
    bridge: Any,
    pyjs: Any,
    sub_spec: Any,
    *,
    row_seed_offset: int,
    max_wg_x: int,
    sync_per_chunk: bool,
) -> tuple[dict[str, Any], dict[str, float]]:
    t_prep0 = time.perf_counter()
    plan = _gpulite_cpp.prepare_gpu_sweep(
        sub_spec.n_sweep,
        sub_spec.n_steps,
        sub_spec.n_nodes,
        sub_spec.dt,
        sub_spec.istep,
        sub_spec.retain_traces,
        sub_spec.compute_features,
        sub_spec.indptr,
        sub_spec.indices,
        sub_spec.weights,
        sub_spec.idelays,
        sub_spec.cfun_a,
        sub_spec.cfun_b,
        sub_spec.coupling_scale,
        sub_spec.params,
        sub_spec.x0,
        sub_spec.noise_active,
        sub_spec.noise_seed,
        sub_spec.nsig0,
        sub_spec.nsig1,
        row_seed_offset,
        max_wg_x,
    )
    t_prep1 = time.perf_counter()

    chunks = plan["chunks"]
    max_pc_words = max((int(ch["pc_words"].size) for ch in chunks), default=64)
    out_total_words = int(plan["out_total_words"])
    flags_total_words = int(plan["flags_total_words"])
    out_words = np.empty(out_total_words, dtype=np.uint32)
    flags_words = np.empty(flags_total_words, dtype=np.uint32)

    t_gpu0 = time.perf_counter()
    bridge.beginChunks()
    for ch in chunks:
        bridge.pushChunk(
            pyjs.buffer_to_js_typed_array(ch["cmd_meta"].reshape(-1), view=True),
            pyjs.buffer_to_js_typed_array(ch["pc_words"].reshape(-1), view=True),
        )
    bridge.runBatchSync(
        "sweep",
        pyjs.buffer_to_js_typed_array(plan["static_words"].reshape(-1), view=True),
        pyjs.buffer_to_js_typed_array(plan["sim_init_words"].reshape(-1), view=True),
        pyjs.buffer_to_js_typed_array(plan["ubo_words"].reshape(-1), view=True),
        int(plan["sim_total_words"]),
        int(plan["mf_total_words"]),
        out_total_words,
        flags_total_words,
        max_pc_words,
        bool(sync_per_chunk),
        pyjs.buffer_to_js_typed_array(out_words, view=True),
        pyjs.buffer_to_js_typed_array(flags_words, view=True),
    )
    t_gpu1 = time.perf_counter()

    t_unp0 = time.perf_counter()
    res = _gpulite_cpp.unpack_gpu_sweep(
        int(plan["n_sweep"]),
        int(plan["n_emit"]),
        int(plan["n_nodes"]),
        bool(plan["has_traces"]),
        bool(plan["has_features"]),
        int(plan["feat_out_off_words"]),
        out_words,
        flags_words,
    )
    t_unp1 = time.perf_counter()
    return res, {
        "prepare_s": t_prep1 - t_prep0,
        "gpu_exec_map_s": t_gpu1 - t_gpu0,
        "unpack_s": t_unp1 - t_unp0,
    }


def sweep_webgpu_sync(spec: Any, *, sync_per_chunk: bool = True) -> dict[str, Any]:
    """Synchronously execute an MPR parameter sweep on browser WebGPU via helper Worker + Atomics.wait."""
    t_init0 = time.perf_counter()
    bridge, pyjs = _get_sync_bridge()
    info = pyjs.to_py(bridge.ensureReadySync(pyjs.to_js(_load_shader_sources())))
    t_init1 = time.perf_counter()
    limits = info["limits"]

    max_idelay = int(spec.idelays.max()) if spec.idelays.size > 0 else 0
    h_cap = 4
    while h_cap < max_idelay + 4:
        h_cap <<= 1
    n_emit = (spec.n_steps // spec.istep) if spec.istep > 0 else 0

    b_cap = _gpulite_cpp.compute_max_batch_size(
        spec.n_nodes,
        h_cap,
        n_emit,
        spec.retain_traces,
        spec.compute_features,
        int(limits["maxStorageBufferBindingSize"]),
        int(limits["maxBufferSize"]),
        spec.n_sweep,
    )
    max_wg_x = int(limits.get("maxComputeWorkgroupsPerDimension", 65535))

    sub_results = []
    timings = {"init_compile_s": t_init1 - t_init0, "prepare_s": 0.0, "gpu_exec_map_s": 0.0, "unpack_s": 0.0}
    for start in range(0, spec.n_sweep, b_cap):
        count = min(b_cap, spec.n_sweep - start)
        sub_spec = spec if (start == 0 and count == spec.n_sweep) else _slice_spec(spec, start, count)
        sr, tm = _run_gpu_batch_sync(
            bridge,
            pyjs,
            sub_spec,
            row_seed_offset=start,
            max_wg_x=max_wg_x,
            sync_per_chunk=sync_per_chunk,
        )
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

    merged["backend"] = "webgpu"
    merged["device_used"] = "webgpu"
    merged["adapter"] = info.get("adapter", {})
    merged["gpu_batch_size"] = int(b_cap)
    merged["timings"] = timings
    merged["wall_s"] = time.perf_counter() - t_init0
    return merged


def run_tape_webgpu_sync(tape_args, *, sync_per_chunk: bool = False) -> dict[str, Any]:
    """Synchronously execute a generic training tape (gpulite.dl) on browser WebGPU."""
    bridge, pyjs = _get_sync_bridge()
    t0 = time.perf_counter()
    bridge.ensureReadySync(pyjs.to_js(_load_shader_sources()))
    bridge.ensureDlSync(pyjs.to_js(_load_dl_sources()))
    t1 = time.perf_counter()
    static, sim_init, meta, pc, sim_total, mf_total, out_total = tape_args
    n = meta.shape[0]
    flags_total = 1
    out_words = np.empty(int(out_total), dtype=np.uint32)
    flags_words = np.empty(flags_total, dtype=np.uint32)
    bridge.beginChunks()
    for s0 in range(0, n, 4096):
        m = np.ascontiguousarray(meta[s0:s0 + 4096]).copy()
        m[:, 2] = np.arange(m.shape[0], dtype=np.uint32) * 256
        p = np.ascontiguousarray(pc[s0:s0 + 4096])
        bridge.pushChunk(
            pyjs.buffer_to_js_typed_array(m.reshape(-1), view=True),
            pyjs.buffer_to_js_typed_array(p.reshape(-1), view=True),
        )
    ubo_zero = np.zeros(32, np.uint32)
    static_c = np.ascontiguousarray(static).reshape(-1)
    sim_init_c = np.ascontiguousarray(sim_init).reshape(-1)
    bridge.runBatchSync(
        "dl",
        pyjs.buffer_to_js_typed_array(static_c, view=True),
        pyjs.buffer_to_js_typed_array(sim_init_c, view=True),
        pyjs.buffer_to_js_typed_array(ubo_zero, view=True),
        int(sim_total),
        int(mf_total),
        int(out_total),
        flags_total,
        4096 * 64,
        bool(sync_per_chunk),
        pyjs.buffer_to_js_typed_array(out_words, view=True),
        pyjs.buffer_to_js_typed_array(flags_words, view=True),
    )
    t2 = time.perf_counter()
    return {"out": out_words.view(np.float32).copy(), "device_name": "webgpu",
            "timings": {"init_compile_s": t1 - t0, "gpu_exec_map_s": t2 - t1}}


def _load_shader_sources() -> list[str]:
    common = (_SHADER_DIR / "common.wgsl").read_text(encoding="utf-8")
    sources = []
    for fname in _SHADER_FILES:
        body = (_SHADER_DIR / fname).read_text(encoding="utf-8")
        sources.append(f"{common}\n{body}")
    return sources


_DL_SHADER_DIR = Path(__file__).resolve().parent / "shaders_dl"


def _load_dl_sources() -> list[str]:
    common = (_DL_SHADER_DIR / "dl_common.wgsl").read_text(encoding="utf-8")
    names = sorted(p.name for p in _DL_SHADER_DIR.glob("[0-9][0-9]_*.wgsl"))
    return [f"{common}\n" + (_DL_SHADER_DIR / n).read_text(encoding="utf-8") for n in names]


def _get_js_runner():
    import pyjs

    factory = pyjs.js.Function(_RUNNER_JS)
    return factory(), pyjs


async def _ensure_runner_ready():
    runner, pyjs = _get_js_runner()
    if not bool(pyjs.to_py(runner.ready)):
        shader_sources = _load_shader_sources()
        js_sources = pyjs.to_js(shader_sources)
        await runner.ensureReady(js_sources)
    return runner, pyjs


async def webgpu_device_info() -> dict[str, Any]:
    """Probe browser WebGPU availability, adapter info, and active limits."""
    try:
        import pyjs
    except ImportError:
        return {"available": False, "reason": "pyjs unavailable"}

    if not bool(pyjs.to_py(pyjs.js.Reflect.has(pyjs.js.navigator, "gpu"))):
        return {"available": False, "reason": "navigator.gpu missing"}
    try:
        runner, pyjs = await _ensure_runner_ready()
        return pyjs.to_py(runner.info())
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _slice_spec(spec: Any, start: int, count: int) -> Any:
    from . import SweepSpec

    n_nodes = spec.n_nodes
    params_2d = spec.params.reshape(spec.n_sweep, n_nodes * 7)
    x0_2d = spec.x0.reshape(spec.n_sweep, 2 * n_nodes)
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
        coupling_scale=np.ascontiguousarray(spec.coupling_scale[start : start + count]),
        params=np.ascontiguousarray(params_2d[start : start + count].ravel()),
        x0=np.ascontiguousarray(x0_2d[start : start + count].ravel()),
        noise_active=spec.noise_active,
        noise_seed=spec.noise_seed,
        nsig0=spec.nsig0,
        nsig1=spec.nsig1,
    )


async def _run_gpu_batch(
    runner: Any,
    pyjs: Any,
    sub_spec: Any,
    *,
    row_seed_offset: int,
    max_wg_x: int,
    sync_per_chunk: bool,
) -> tuple[dict[str, Any], dict[str, float]]:
    t_prep0 = time.perf_counter()
    plan = _gpulite_cpp.prepare_gpu_sweep(
        sub_spec.n_sweep,
        sub_spec.n_steps,
        sub_spec.n_nodes,
        sub_spec.dt,
        sub_spec.istep,
        sub_spec.retain_traces,
        sub_spec.compute_features,
        sub_spec.indptr,
        sub_spec.indices,
        sub_spec.weights,
        sub_spec.idelays,
        sub_spec.cfun_a,
        sub_spec.cfun_b,
        sub_spec.coupling_scale,
        sub_spec.params,
        sub_spec.x0,
        sub_spec.noise_active,
        sub_spec.noise_seed,
        sub_spec.nsig0,
        sub_spec.nsig1,
        row_seed_offset,
        max_wg_x,
    )
    t_prep1 = time.perf_counter()

    chunks = plan["chunks"]
    max_pc_words = max((int(ch["pc_words"].size) for ch in chunks), default=64)
    out_total_words = int(plan["out_total_words"])
    flags_total_words = int(plan["flags_total_words"])

    t_gpu0 = time.perf_counter()
    runner.uploadInputs(
        pyjs.buffer_to_js_typed_array(plan["static_words"].reshape(-1), view=True),
        pyjs.buffer_to_js_typed_array(plan["sim_init_words"].reshape(-1), view=True),
        pyjs.buffer_to_js_typed_array(plan["ubo_words"].reshape(-1), view=True),
        int(plan["sim_total_words"]),
        int(plan["mf_total_words"]),
        out_total_words,
        flags_total_words,
        max_pc_words,
    )

    n_chunks = len(chunks)
    for idx, ch in enumerate(chunks):
        runner.uploadChunk(
            pyjs.buffer_to_js_typed_array(ch["cmd_meta"].reshape(-1), view=True),
            pyjs.buffer_to_js_typed_array(ch["pc_words"].reshape(-1), view=True),
        )
        is_last = idx == (n_chunks - 1)
        await runner.dispatchChunk(
            is_last, out_total_words, flags_total_words, sync_per_chunk
        )

    out_words = np.empty(out_total_words, dtype=np.uint32)
    flags_words = np.empty(flags_total_words, dtype=np.uint32)
    runner.readMappedAndUnmap(
        pyjs.buffer_to_js_typed_array(out_words, view=True),
        pyjs.buffer_to_js_typed_array(flags_words, view=True),
        out_total_words,
        flags_total_words,
    )
    t_gpu1 = time.perf_counter()

    t_unp0 = time.perf_counter()
    res = _gpulite_cpp.unpack_gpu_sweep(
        int(plan["n_sweep"]),
        int(plan["n_emit"]),
        int(plan["n_nodes"]),
        bool(plan["has_traces"]),
        bool(plan["has_features"]),
        int(plan["feat_out_off_words"]),
        out_words,
        flags_words,
    )
    t_unp1 = time.perf_counter()

    timing = {
        "prepare_s": t_prep1 - t_prep0,
        "gpu_exec_map_s": t_gpu1 - t_gpu0,
        "unpack_s": t_unp1 - t_unp0,
    }
    return res, timing


async def sweep_webgpu(
    spec: Any, *, sync_per_chunk: bool = True
) -> dict[str, Any]:
    """Execute an MPR parameter sweep on browser WebGPU via pyjs."""
    t_init0 = time.perf_counter()
    runner, pyjs = await _ensure_runner_ready()
    t_init1 = time.perf_counter()
    info = pyjs.to_py(runner.info())
    limits = info["limits"]

    max_idelay = int(spec.idelays.max()) if spec.idelays.size > 0 else 0
    h_cap = 4
    while h_cap < max_idelay + 4:
        h_cap <<= 1
    n_emit = (spec.n_steps // spec.istep) if spec.istep > 0 else 0

    b_cap = _gpulite_cpp.compute_max_batch_size(
        spec.n_nodes,
        h_cap,
        n_emit,
        spec.retain_traces,
        spec.compute_features,
        int(limits["maxStorageBufferBindingSize"]),
        int(limits["maxBufferSize"]),
        spec.n_sweep,
    )
    max_wg_x = int(limits.get("maxComputeWorkgroupsPerDimension", 65535))

    sub_results = []
    timings = {"init_compile_s": t_init1 - t_init0, "prepare_s": 0.0, "gpu_exec_map_s": 0.0, "unpack_s": 0.0}
    for start in range(0, spec.n_sweep, b_cap):
        count = min(b_cap, spec.n_sweep - start)
        sub_spec = spec if (start == 0 and count == spec.n_sweep) else _slice_spec(spec, start, count)
        sr, tm = await _run_gpu_batch(
            runner,
            pyjs,
            sub_spec,
            row_seed_offset=start,
            max_wg_x=max_wg_x,
            sync_per_chunk=sync_per_chunk,
        )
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

    merged["backend"] = "webgpu"
    merged["device_used"] = "webgpu"
    merged["adapter"] = info.get("adapter", {})
    merged["gpu_batch_size"] = int(b_cap)
    merged["timings"] = timings
    merged["wall_s"] = time.perf_counter() - t_init0
    return merged


async def sweep(spec: Any, *, device: str = "auto") -> dict[str, Any]:
    """Run an MPR sweep transparently on WebGPU ('webgpu'/'auto') or WASM CPU ('cpu')."""
    from . import sweep_cpu

    if device == "cpu":
        return sweep_cpu(spec)
    if device == "webgpu":
        return await sweep_webgpu(spec)
    if device == "auto":
        info = await webgpu_device_info()
        if info.get("available"):
            return await sweep_webgpu(spec)
        return sweep_cpu(spec)
    raise ValueError(f"Unknown sweep device {device!r}; expected 'auto', 'webgpu', or 'cpu'")


async def run_tape_webgpu(tape_args, *, sync_per_chunk: bool = False) -> dict[str, Any]:
    """Run a generic training tape (gpulite.dl) on browser WebGPU via pyjs."""
    runner, pyjs = await _ensure_runner_ready()
    t0 = time.perf_counter()
    await runner.ensureDl(pyjs.to_js(_load_dl_sources()))
    t1 = time.perf_counter()
    static, sim_init, meta, pc, sim_total, mf_total, out_total = tape_args
    n = meta.shape[0]
    flags_total = 1
    runner.setProgram("dl")
    try:
        runner.uploadInputs(
            pyjs.buffer_to_js_typed_array(np.ascontiguousarray(static).reshape(-1), view=True),
            pyjs.buffer_to_js_typed_array(np.ascontiguousarray(sim_init).reshape(-1), view=True),
            pyjs.buffer_to_js_typed_array(np.zeros(32, np.uint32), view=True),
            int(sim_total), int(mf_total), int(out_total), flags_total, 4096 * 64,
        )
        starts = list(range(0, n, 4096))
        for idx, s0 in enumerate(starts):
            m = np.ascontiguousarray(meta[s0:s0 + 4096]).copy()
            m[:, 2] = np.arange(m.shape[0], dtype=np.uint32) * 256
            runner.uploadChunk(
                pyjs.buffer_to_js_typed_array(m.reshape(-1), view=True),
                pyjs.buffer_to_js_typed_array(np.ascontiguousarray(pc[s0:s0 + 4096]).reshape(-1), view=True),
            )
            await runner.dispatchChunk(idx == len(starts) - 1, int(out_total), flags_total, sync_per_chunk)
        out_words = np.empty(int(out_total), dtype=np.uint32)
        flags_words = np.empty(flags_total, dtype=np.uint32)
        runner.readMappedAndUnmap(
            pyjs.buffer_to_js_typed_array(out_words, view=True),
            pyjs.buffer_to_js_typed_array(flags_words, view=True),
            int(out_total), flags_total,
        )
    finally:
        runner.setProgram("sweep")
    t2 = time.perf_counter()
    return {"out": out_words.view(np.float32).copy(), "device_name": "webgpu",
            "timings": {"init_compile_s": t1 - t0, "gpu_exec_map_s": t2 - t1}}
