#!/usr/bin/env python3
"""Serve built JupyterLite site on Colab T4 and execute mpr_cpu_vs_webgpu.ipynb via Chrome WebGPU."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import functools
import http.server
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import threading

from playwright.sync_api import sync_playwright

SITE_TAR = Path("/content/gpulite_site.tar.gz")
SITE_DIR = Path("/content/site")
OUT_JSON = Path(os.environ.get("GPULITE_OUT", "/content/colab_webgpu_results.json"))
NB_NAME = os.environ.get("GPULITE_NB", "mpr_cpu_vs_webgpu.ipynb")
REQUIRE_KEYS = [k for k in os.environ.get("GPULITE_REQUIRE", "deterministic,stoch_feat_512").split(",") if k]


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".json": "application/json",
        ".wgsl": "text/plain",
        ".gz": "application/gzip",
    }

    def log_message(self, format, *args):
        pass


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    assert SITE_TAR.is_file(), f"Missing {SITE_TAR}"
    shutil.rmtree(SITE_DIR, ignore_errors=True)
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(SITE_TAR), "-C", str(SITE_DIR)], check=True)

    nb_candidates = list(SITE_DIR.rglob(NB_NAME))
    assert nb_candidates, f"Notebook not found in {SITE_DIR}"
    nb_path = nb_candidates[0]
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        ("".join(c["source"]), idx)
        for idx, c in enumerate(nb_data["cells"])
        if c.get("cell_type") == "code" and "".join(c["source"]).strip()
    ]
    print(f"Found notebook {nb_path} with {len(code_cells)} code cells", flush=True)

    handler = functools.partial(_QuietHandler, directory=str(SITE_DIR))
    server = _ReusableTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    print(f"Serving {SITE_DIR} on {base_url}", flush=True)

    browser_env = os.environ.copy()
    browser_env["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
    browser_env["LD_LIBRARY_PATH"] = (
        f"/usr/lib64-nvidia:/usr/lib/x86_64-linux-gnu:{browser_env.get('LD_LIBRARY_PATH', '')}"
    )

    chrome_bin = shutil.which("google-chrome-stable") or "/usr/bin/google-chrome-stable"
    launch_args = [
        "--no-sandbox",
        "--headless=new",
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan",
        "--use-angle=vulkan",
        "--disable-vulkan-surface",
        "--ignore-gpu-blocklist",
        "--disable-dev-shm-usage",
    ]

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=chrome_bin,
                headless=False,  # --headless=new is in args
                args=launch_args,
                env=browser_env,
            )
            context = browser.new_context()
            page = context.new_page()

            console_errors: list[str] = []

            def on_console(msg):
                if msg.type in ("error", "warning"):
                    line = f"[{msg.type}] {msg.text}"
                    console_errors.append(line)
                    if msg.type == "error":
                        print("CONSOLE ERROR:", msg.text, flush=True)

            page.on("console", on_console)
            page.on("pageerror", lambda err: (console_errors.append(f"[pageerror] {err}"), print("PAGEERROR:", err, flush=True)))

            print("Opening JupyterLite Lab...", flush=True)
            page.goto(f"{base_url}/lab/index.html", wait_until="domcontentloaded", timeout=60000)

            page.wait_for_function("() => Boolean(window.crossOriginIsolated && window.jupyterapp && window.jupyterapp.restored)", timeout=90000)
            page.evaluate("() => window.jupyterapp.restored")

            gpu_probe = page.evaluate(
                """async () => {
                  if (!navigator.gpu) return { ok: false, reason: "no navigator.gpu" };
                  const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
                  if (!ad) return { ok: false, reason: "null adapter" };
                  return {
                    ok: true,
                    info: ad.info || {},
                    isFallback: ad.isFallbackAdapter,
                    limits: {
                      maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize,
                      maxBufferSize: ad.limits.maxBufferSize,
                    },
                  };
                }"""
            )
            print("Browser GPU probe:", json.dumps(gpu_probe), flush=True)

            print("Starting xpython kernel...", flush=True)
            page.evaluate(
                """async () => {
                  await window.jupyterapp.serviceManager.ready;
                  await window.jupyterapp.serviceManager.kernelspecs.ready;
                  const kernel = await window.jupyterapp.serviceManager.kernels.startNew({ name: "xpython" });
                  window.__testKernel = kernel;
                }"""
            )

            bench_summary = None
            for cell_code, cell_idx in code_cells:
                print(f"\n--- Executing notebook cell {cell_idx} ---", flush=True)
                res = page.evaluate(
                    """async (code) => {
                      const kernel = window.__testKernel;
                      const future = kernel.requestExecute({ code, stop_on_error: true });
                      const stdout = [];
                      const errors = [];
                      future.onIOPub = (msg) => {
                        const t = msg.header.msg_type;
                        if (t === "stream") {
                          stdout.push(msg.content.text || "");
                        } else if (t === "execute_result" && msg.content.data && msg.content.data["text/plain"]) {
                          stdout.push(msg.content.data["text/plain"] + "\\n");
                        } else if (t === "error") {
                          errors.push({
                            ename: msg.content.ename,
                            evalue: msg.content.evalue,
                            traceback: msg.content.traceback,
                          });
                        }
                      };
                      const reply = await future.done;
                      return {
                        status: reply && reply.content ? reply.content.status : "unknown",
                        stdout: stdout.join(""),
                        errors,
                      };
                    }""",
                    cell_code,
                )
                if res["stdout"]:
                    for line in res["stdout"].splitlines():
                        if line.startswith("GPULITE_BENCH_JSON:"):
                            bench_summary = json.loads(line[len("GPULITE_BENCH_JSON:") :])
                            print("Captured GPULITE_BENCH_JSON!", flush=True)
                        else:
                            print(line, flush=True)
                if res["status"] != "ok" or res["errors"]:
                    print("CELL ERROR:", json.dumps(res["errors"], indent=2), flush=True)
                    raise RuntimeError(f"Notebook cell {cell_idx} failed: {res['errors']}")

            if console_errors:
                print("Browser console errors:", "\n".join(console_errors[:10]), flush=True)

            assert bench_summary is not None, "Did not capture GPULITE_BENCH_JSON output"
            assert bench_summary["gpu_info"].get("available") is True, (
                f"WebGPU unavailable in kernel: {bench_summary['gpu_info']}"
            )
            adapter_info = bench_summary["gpu_info"].get("adapter", {})
            assert not adapter_info.get("isFallbackAdapter", False), (
                f"Refusing software fallback WebGPU adapter: {adapter_info}"
            )
            for key in REQUIRE_KEYS:
                assert key in bench_summary.get("parity", {}), f"Missing parity result {key!r}"
            bench_summary["browser_gpu_probe"] = gpu_probe
            bench_summary["console_errors"] = console_errors
            OUT_JSON.write_text(json.dumps(bench_summary, indent=2), encoding="utf-8")
            print(f"\nSaved benchmark summary to {OUT_JSON}", flush=True)

            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    return 0


if __name__ == "__main__":
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False
    if in_loop:
        with ThreadPoolExecutor(max_workers=1) as ex:
            rc = ex.submit(main).result()
    else:
        rc = main()
    if rc:
        raise SystemExit(rc)
