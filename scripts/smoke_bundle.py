import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def workflow(checkpoint=None):
    if not checkpoint:
        image = {"class_type": "EmptyImage", "inputs": {
            "width": 32, "height": 32, "batch_size": 1, "color": 0x336699}}
        graph = {"1": image}
    else:
        graph = {
            "1": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 2]}},
            "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["2", 1]}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 1]}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {
                "width": 256, "height": 256, "batch_size": 1}},
            "6": {"class_type": "KSampler", "inputs": {
                "model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0],
                "latent_image": ["5", 0], "seed": 1, "steps": 2, "cfg": 7,
                "sampler_name": "euler", "scheduler": "normal", "denoise": 1}},
        }
    graph["7"] = {"class_type": "SaveImage", "inputs": {
        "images": ["1", 0], "filename_prefix": "smoke"}}
    return graph


def request(url, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{url}: {exc.read()!r}") from exc


def wait_for(server, description, probe, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with {server.returncode} waiting for {description}")
        result = probe()
        if result:
            return result
        time.sleep(1)
    raise TimeoutError(f"Timed out waiting for {description}")


def exercise(server, url, output, checkpoint):
    def stats():
        try:
            return request(url + "/system_stats")
        except urllib.error.URLError:
            return None

    info = wait_for(server, "system stats", stats)
    device = info["devices"][0]
    print(f'ComfyUI {info["system"]["comfyui_version"]}, {device}', flush=True)
    if device["type"] != ("cuda" if checkpoint else "cpu"):
        raise RuntimeError(f"Unexpected primary device: {device}")
    prompt = request(url + "/prompt", {"prompt": workflow(checkpoint)})
    prompt_id = prompt["prompt_id"]
    history = wait_for(server, "prompt completion",
                       lambda: request(f"{url}/history/{prompt_id}").get(prompt_id))
    status = history["status"]
    if status["status_str"] != "success" or not status["completed"]:
        raise RuntimeError(f"Workflow failed: {status}")
    image = history["outputs"]["7"]["images"][0]
    file = output / image["subfolder"] / image["filename"]
    if not file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError(f"Invalid output image: {file}")
    print(f"Workflow {prompt_id} saved {file.name}")


def find_7z():
    for candidate in ["7z", "7za", r"C:\Program Files\7-Zip\7z.exe"]:
        found = shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)
        if found:
            return found
    raise SystemExit("7z not found on PATH (install 7-Zip / p7zip)")


def smoke(archive, root, checkpoint=None):
    if archive.name.endswith(".tar.gz"):
        subprocess.run(["tar", "-xzf", archive, "-C", root], check=True)
    else:
        subprocess.run([find_7z(), "x", archive, f"-o{root}", "-y"], check=True)
    python = root / "standalone-env" / ("python.exe" if os.name == "nt" else "bin/python3")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    output = root / "output"
    command = [python, "-s", "ComfyUI/main.py", "--disable-auto-launch", "--listen", "127.0.0.1",
               "--port", str(port), "--output-directory", output]
    if checkpoint:
        config = root / "models.yaml"
        config.write_text(json.dumps({"smoke": {"checkpoints": str(checkpoint.parent)}}))
        command.extend(["--extra-model-paths-config", config])
    else:
        command.append("--cpu")
    server = subprocess.Popen(command, cwd=root)
    try:
        exercise(server, f"http://127.0.0.1:{port}", output, checkpoint.name if checkpoint else None)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--gpu-sha256")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if not args.gpu_sha256:
            smoke(Path(args.archive).resolve(), root)
            return
        checkpoint = Path(os.environ["COMFY_SMOKE_CHECKPOINT"]).resolve(strict=True)
        archive = root / "bundle.7z"
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", archive, args.archive], check=True)
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != args.gpu_sha256:
                raise RuntimeError("The downloaded GPU bundle does not match the staged archive")
        smoke(archive, root, checkpoint)


if __name__ == "__main__":
    main()
