#!/usr/bin/env python3
"""Build gpulite-cpp WASM package and minimal JupyterLite site into _output/."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent


def _resolve_tool(name: str) -> str:
    cur_dir = Path(sys.executable).resolve().parent
    if (
        (cur_dir / "rattler-build").is_file()
        and (cur_dir / "jupyter").is_file()
        and (cur_dir / name).is_file()
        and os.access(cur_dir / name, os.X_OK)
    ):
        return str(cur_dir / name)
    env_bin = Path.home() / ".micromamba" / "envs" / "build-tvbl" / "bin" / name
    if env_bin.is_file() and os.access(env_bin, os.X_OK):
        return str(env_bin)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required build tool {name!r} not found")


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def build_wasm_pkg(*, force: bool = False) -> Path:
    channel_dir = ROOT / "local-channel"
    existing = sorted((channel_dir / "emscripten-wasm32").glob("gpulite-cpp-*.conda"))
    if existing and not force:
        print(f"Reusing local WASM package: {existing[-1]}", flush=True)
        return existing[-1]

    if channel_dir.exists():
        shutil.rmtree(channel_dir)
    channel_dir.mkdir(parents=True, exist_ok=True)
    rattler = _resolve_tool("rattler-build")
    # cross-python's activate script uses `sed -i "s@...@@"` with `@` as
    # delimiter, so rattler-build's output/bld prefix must not contain `@`.
    with tempfile.TemporaryDirectory(prefix="gpulite-rattler-") as tmp_out:
        _run(
            [
                rattler,
                "build",
                "--recipe",
                "wasm-recipe",
                "--target-platform",
                "emscripten-wasm32",
                "--test",
                "skip",
                "--output-dir",
                tmp_out,
                "-c",
                "https://repo.prefix.dev/emscripten-forge-4x",
                "-c",
                "https://repo.prefix.dev/emscripten-forge-dev",
                "-c",
                "https://repo.prefix.dev/conda-forge",
                "-c",
                "microsoft",
                "-m",
                "wasm-recipe/variant.yaml",
            ]
        )
        for sub in ("emscripten-wasm32", "noarch"):
            src_sub = Path(tmp_out) / sub
            if src_sub.is_dir():
                shutil.copytree(src_sub, channel_dir / sub, dirs_exist_ok=True)
    built = sorted((channel_dir / "emscripten-wasm32").glob("gpulite-cpp-*.conda"))
    if not built:
        raise RuntimeError(f"Expected gpulite-cpp-*.conda in {channel_dir / 'emscripten-wasm32'}")
    return built[-1]


def write_ci_env(channel_dir: Path) -> Path:
    lines = (ROOT / "environment.yml").read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    for line in lines:
        out.append(line)
        if line.strip() == "channels:":
            out.append(f"  - file://{channel_dir.resolve()}")
        elif line.strip() == "dependencies:":
            out.append("  - gpulite-cpp")
    ci_env = ROOT / "environment.ci.yml"
    ci_env.write_text("\n".join(out) + "\n", encoding="utf-8")
    return ci_env


def build_xeus_prefix(env_file: Path, *, force: bool = False) -> Path:
    build_py = _resolve_tool("python")
    cache_dir = ROOT / "_build" / "xeus-prefix"
    prefix_dir = cache_dir / "envs" / "xeus-kernel"
    stamp_file = cache_dir / ".env-hash"

    h = hashlib.sha256()
    h.update(env_file.read_bytes())
    for item in sorted((ROOT / "local-channel").rglob("*")):
        if item.is_file():
            h.update(item.name.encode())
            h.update(item.read_bytes())
    env_hash = h.hexdigest()

    if (
        not force
        and stamp_file.is_file()
        and stamp_file.read_text(encoding="utf-8").strip() == env_hash
        and (prefix_dir / "conda-meta" / "history").is_file()
    ):
        print(f"Reusing cached xeus prefix: {prefix_dir}", flush=True)
        return prefix_dir

    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "import yaml; from pathlib import Path; "
        "from jupyterlite_xeus.create_conda_env import create_conda_env_from_env_file; "
        "cfg = yaml.safe_load(Path('environment.ci.yml').read_text()); "
        "create_conda_env_from_env_file(Path('_build/xeus-prefix').resolve(), cfg, Path('.').resolve())"
    )
    _run([build_py, "-c", code])
    stamp_file.write_text(env_hash + "\n", encoding="utf-8")
    return prefix_dir


def stage_contents() -> Path:
    contents = ROOT / "_build" / "lite_contents"
    if contents.exists():
        shutil.rmtree(contents)
    contents.mkdir(parents=True, exist_ok=True)
    for nb_file in sorted((ROOT / "notebooks").glob("*.ipynb")):
        shutil.copy2(nb_file, contents / nb_file.name)
    shutil.copy2(ROOT / "README.md", contents / "README.md")
    return contents


def _patch_coi(out_dir: Path) -> None:
    """Enable crossOriginIsolated (SharedArrayBuffer + Atomics.wait) via JupyterLite's service-worker.js."""
    sw_path = out_dir / "service-worker.js"
    if sw_path.is_file():
        sw = sw_path.read_text(encoding="utf-8")
        marker = "/* gpulite-coi */"
        if marker not in sw:
            coi_fn = (
                f"{marker}function _gpuliteCoi(r){{"
                "if(!r||r.status===0||(r.status>=300&&r.status<400))return r;"
                "const h=new Headers(r.headers);"
                'h.set("Cross-Origin-Opener-Policy","same-origin");'
                'h.set("Cross-Origin-Embedder-Policy","require-corp");'
                'h.set("Cross-Origin-Resource-Policy","cross-origin");'
                "return new Response(r.body,{status:r.status,statusText:r.statusText,headers:h});}"
            )
            needle = "n=maybeFromCache(e)"
            if needle not in sw:
                raise RuntimeError("Unexpected service-worker.js format; cannot inject COI headers")
            sw = sw.replace(needle, "n=maybeFromCache(e).then(_gpuliteCoi)", 1) + "\n" + coi_fn + "\n"
            sw_path.write_text(sw, encoding="utf-8")
            print(f"Patched COOP/COEP headers in {sw_path}", flush=True)

    reload_snippet = (
        "<script>/* gpulite-coi */"
        "(function(){"
        'if(window.crossOriginIsolated||!("serviceWorker" in navigator))return;'
        "function r(){if(!window.crossOriginIsolated&&!sessionStorage.getItem('gpulite_coi_reloaded')){"
        "sessionStorage.setItem('gpulite_coi_reloaded','1');window.location.reload();}}"
        "if(navigator.serviceWorker.controller){r();return;}"
        "navigator.serviceWorker.addEventListener('controllerchange',r,{once:true});"
        "})();</script>"
    )
    for rel in ("index.html", "lab/index.html", "notebooks/index.html", "repl/index.html"):
        hp = out_dir / rel
        if hp.is_file():
            txt = hp.read_text(encoding="utf-8")
            if "/* gpulite-coi */" not in txt and "<head>" in txt:
                hp.write_text(txt.replace("<head>", "<head>\n    " + reload_snippet, 1), encoding="utf-8")
                print(f"Injected COI bootstrap into {hp}", flush=True)


def _emit_sync_worker(out_dir: Path) -> None:
    """Emit standalone sync WebGPU helper worker and pre-spawn it at xpython.js boot."""
    import ast

    src = (ROOT / "gpulite" / "webgpu_runner.py").read_text(encoding="utf-8")
    mod = ast.parse(src)
    vals = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in mod.body
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("_RUNNER_JS", "_SYNC_WORKER_BODY_JS")
    }
    worker_js = vals["_SYNC_WORKER_BODY_JS"].replace("__RUNNER_JS_JSON__", json.dumps(vals["_RUNNER_JS"]))
    worker_path = out_dir / "gpulite-sync-worker.js"
    worker_path.write_text(worker_js, encoding="utf-8")
    print(f"Wrote {worker_path} ({len(worker_js)} bytes)", flush=True)

    # Pre-spawn at xpython.js boot so the nested worker is already ready before Cell 1 runs.
    prespawn = (
        "/* gpulite-sync-worker */"
        'if(typeof SharedArrayBuffer!=="undefined"&&typeof Worker!=="undefined"&&'
        'typeof self!=="undefined"&&typeof self.document==="undefined"&&!globalThis.__gpuliteSyncWorker){'
        'try{const _b=self.location.href.replace(/\\/(extensions|xeus|build)\\/.*$/,"/");'
        'globalThis.__gpuliteSyncWorker=new Worker(_b+"gpulite-sync-worker.js");}catch(_e){}}\n'
    )
    for js_file in out_dir.rglob("xpython.js"):
        txt = js_file.read_text(encoding="utf-8")
        if "/* gpulite-sync-worker */" not in txt:
            js_file.write_text(prespawn + txt, encoding="utf-8")
            print(f"Injected sync WebGPU worker pre-spawn into {js_file}", flush=True)


def patch_and_verify(out_dir: Path) -> None:
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    _patch_coi(out_dir)
    _emit_sync_worker(out_dir)
    for js_file in list(out_dir.rglob("xpython.js")) + list(out_dir.rglob("pyjs_runtime_browser.js")):
        txt = js_file.read_text(encoding="utf-8")
        if 'return"local"' in txt:
            js_file.write_text(txt.replace('return"local"', 'return"global"'), encoding="utf-8")
            print(f"Patched RTLD_GLOBAL in {js_file}", flush=True)

    assert (out_dir / "lab" / "index.html").is_file(), "Missing _output/lab/index.html"
    assert (out_dir / "xeus" / "kernels.json").is_file(), "Missing _output/xeus/kernels.json"

    jl_cfg = json.loads((out_dir / "jupyter-lite.json").read_text(encoding="utf-8")).get("jupyter-config-data", {})
    assert jl_cfg.get("exposeAppInBrowser") is True, f"exposeAppInBrowser missing from {out_dir / 'jupyter-lite.json'}"
    assert jl_cfg.get("defaultKernelName") == "xpython", f"defaultKernelName mismatch: {jl_cfg.get('defaultKernelName')}"

    pkg_archives = sorted(out_dir.rglob("gpulite-cpp-*.tar.gz"))
    assert pkg_archives, f"gpulite-cpp-*.tar.gz not packed into {out_dir}"
    with tarfile.open(pkg_archives[0], "r:gz") as tf:
        names = tf.getnames()
    assert any("_gpulite_cpp" in n and n.endswith(".so") for n in names), f"Missing .so in {names}"
    assert any(n.endswith("shaders/common.wgsl") for n in names), f"Missing common.wgsl in {names}"
    assert any(n.endswith("data/connectivity_76.npz") for n in names), f"Missing connectivity_76.npz in {names}"
    print(f"Verified JupyterLite site in {out_dir} ({len(names)} files in {pkg_archives[0].name})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Force full rebuild of WASM package and prefix")
    parser.add_argument("--skip-wasm", action="store_true", help="Reuse existing local-channel package")
    args = parser.parse_args()

    if not args.skip_wasm:
        build_wasm_pkg(force=args.force)
    ci_env = write_ci_env(ROOT / "local-channel")
    prefix = build_xeus_prefix(ci_env, force=args.force)
    contents = stage_contents()

    out_dir = ROOT / "_output"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for db in ROOT.glob(".jupyterlite.doit.db*"):
        db.unlink(missing_ok=True)

    jupyter = _resolve_tool("jupyter")
    _run(
        [
            jupyter,
            "lite",
            "build",
            "--contents",
            str(contents),
            "--output-dir",
            str(out_dir),
            f"--XeusAddon.prefix={prefix}",
        ]
    )
    patch_and_verify(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
