import json
import re
import subprocess

PACKAGES = ("torch", "torchvision", "torchaudio")
TRACKS = {
    "nvidia": "cu130",
    "nvidia-arm64": "cu135",
    "cpu": "cpu",
    "intel-xpu": "xpu",
    "amd": "rocm7.14",
    "mps": "",
}


def pins(text):
    return dict(re.findall(r"^(torch|torchvision|torchaudio)(?:\[device-all\])?==(\S+)$", text, re.MULTILINE))


def require_track(variant, versions):
    track = TRACKS[variant.removeprefix("beta-").split("-", 1)[1]]
    tags = {versions[pkg].partition("+")[2] for pkg in PACKAGES}
    if track == "rocm7.14" and len(tags) == 1 and re.fullmatch(r"rocm7\.14\.\d+", next(iter(tags))):
        return
    if tags != {track}:
        raise ValueError(f"Wrong torch wheels for {variant}: {versions}")


def live_minimums(live):
    minimums = []
    for pkg, version in live.items():
        public, _, backend = version.partition("+")
        if pkg not in PACKAGES or not re.fullmatch(r"\d+(?:\.\d+)+(?:\.post\d+)?", public):
            raise ValueError(f"Invalid live package version: {pkg} {version}")
        minimums.append(f"{pkg}>={public}\n")
        if pkg == "torch" and backend.startswith("rocm"):
            if not re.fullmatch(r"rocm\d+\.\d+\.\d+", backend):
                raise ValueError(f"Invalid live ROCm version: {version}")
            minimums.append(f"rocm>={backend.removeprefix('rocm')}\n")
    return "".join(minimums)


def resolve_torch(work, variant, vendor, deps, live, uv, python):
    minimums = live_minimums(live)
    fixed = pins(vendor)
    if len(fixed) == len(PACKAGES):
        require_track(variant, fixed)
        return minimums
    if variant == "beta-win-nvidia-arm64":
        raise ValueError("Windows ARM64 requires three exact NVIDIA pins")

    config = work / "torch.toml"
    indexes = re.findall(r"^--(?:extra-)?index-url\s+(\S+)", vendor, re.MULTILINE)
    index = next((url for url in indexes if url.rstrip("/") != "https://pypi.org/simple"), None)
    settings = ""
    if index:
        settings = f'[[index]]\nname = "vendor"\nurl = {json.dumps(index)}\n'
        if variant.endswith("-amd"):
            settings += "ignore-error-codes = [403]\n"
    config.write_text(settings, encoding="utf-8")

    inputs = work / "torch.in"
    packages = [line for line in vendor.splitlines() if not line.startswith(("--index-url", "--extra-index-url"))]
    inputs.write_text("\n".join(packages) + "\n" + minimums + deps + "pygit2\n", encoding="utf-8")
    resolved = subprocess.check_output([
        str(uv), "--config-file", str(config), "pip", "compile", str(inputs),
        "--python", str(python), "--index-strategy", "first-index", "--prerelease", "disallow",
        "--only-binary", ",".join(PACKAGES), "--no-header", "--no-annotate",
    ], cwd=work, text=True)
    versions = pins(resolved)
    if len(versions) != len(PACKAGES):
        raise ValueError(f"Incomplete torch resolution for {variant}: {versions}")
    require_track(variant, versions)
    return "".join(f"{pkg}=={versions[pkg]}\n" for pkg in PACKAGES)
