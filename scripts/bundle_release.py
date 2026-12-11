import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from build_local import VARIANTS, archive_filename, build_number_from_tag, is_safe_tag, write_manifest
from serve_local import check_entry_servable, release_entry


class R2:
    prefix = "standalone-environments/"

    def __init__(self):
        import boto3

        self.bucket = os.environ["R2_BUCKET_NAME"]
        self.client = boto3.client("s3", region_name="auto", endpoint_url=os.environ["R2_ENDPOINT"],
                                   aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                                   aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])

    def keys(self, prefix):
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix + prefix)
        return [item["Key"].removeprefix(self.prefix)
                for page in pages for item in page.get("Contents", [])]

    def read(self, key):
        obj = self.client.get_object(Bucket=self.bucket, Key=self.prefix + key)
        return json.load(obj["Body"])

    def write(self, key, value):
        self.client.put_object(Bucket=self.bucket, Key=self.prefix + key,
                               Body=json.dumps(value, indent=2).encode(),
                               ContentType="application/json", CacheControl="public, max-age=60")

    def upload(self, key, archive, digest):
        self.client.upload_file(str(archive), self.bucket, self.prefix + key,
                                ExtraArgs={"Metadata": {"sha256": digest}})

    def verify(self, key, size, digest):
        obj = self.client.head_object(Bucket=self.bucket, Key=self.prefix + key)
        if obj["ContentLength"] != size or (digest and obj["Metadata"].get("sha256") != digest):
            raise ValueError(f"Archive does not match metadata: {key}")


def output(**values):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as file:
        for key, value in values.items():
            if not isinstance(value, str):
                value = json.dumps(value, separators=(",", ":"))
            print(f"{key}={value}", file=file)


def stable_ref(release):
    tag = release["tag_name"]
    if release["draft"] or release["prerelease"] or not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError(f"Expected a published stable ComfyUI release, got {tag!r}")
    return tag


def already_staged(store, keys, ref, previous):
    for key in keys:
        if key.endswith("/candidate.json"):
            candidate = store.read(key)
            if candidate["previous"] == previous and candidate["entry"]["comfyui_version"] == ref:
                return True
    return False


def plan(store, variants, ref, requested="", override="", scheduled=False):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]*", ref) or ".." in ref:
        raise ValueError(f"Invalid ComfyUI ref: {ref!r}")
    if not is_safe_tag(override or ref):
        raise ValueError("Use a safe release tag for branch refs containing slashes")
    wanted = set(requested.replace(",", " ").split())
    unknown = wanted - {v["id"] for v in variants}
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}")
    if scheduled and not store:
        raise ValueError("Scheduled builds require R2")
    latest = store.read("latest.json") if store else {}
    selected = []
    highest = 0
    for variant in variants:
        name = variant["id"]
        current = latest.get(name, {})
        if current.get("comfyui_version") == ref:
            highest = max(highest, build_number_from_tag(current["tag"]))
            if scheduled:
                continue
        if wanted and name not in wanted:
            continue
        if store and override:
            if store.keys(f"{name}/{override}/"):
                raise ValueError(f"Refusing to replace {name}/{override}")
        elif store:
            keys = store.keys(f"{name}/{ref}-env")
            for key in keys:
                highest = max(highest, build_number_from_tag(key.split("/")[1]))
            if scheduled and already_staged(store, keys, ref, current.get("tag", "")):
                continue
        selected.append({**variant, "previous": current.get("tag", "")})
    return selected, override or f"{ref}-env{highest + 1}"


def select_variants():
    variants = json.loads(subprocess.check_output(
        ["yq", "--output-format=json", ".", ".github/build-variants.yml"]))
    ref = os.environ.get("COMFYUI_REF") or stable_ref(json.loads(subprocess.check_output(
        ["gh", "api", "repos/Comfy-Org/ComfyUI/releases/latest"])))
    store = R2() if os.environ.get("R2_BUCKET_NAME") else None
    selected, tag = plan(store, variants, ref, os.environ.get("REQUESTED", ""),
                         os.environ.get("RELEASE_TAG", ""), os.environ["GITHUB_EVENT_NAME"] == "schedule")
    print(f"{ref} → {tag}:", ", ".join(v["id"] for v in selected) or "nothing to build")
    output(include=selected, ref=ref, tag=tag)


def stage(store, manifest, previous):
    variant, tag = manifest["id"], manifest["version"]
    archive = Path(archive_filename(variant, tag))
    entry = release_entry(manifest, archive.name, archive.stat().st_size)
    problems = check_entry_servable(variant, entry)
    if problems:
        raise ValueError(problems)
    prefix = f"{variant}/{tag}/"
    if store.keys(prefix):
        raise ValueError(f"Refusing to overwrite {prefix}")
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    store.upload(prefix + archive.name, archive, digest)
    store.verify(prefix + archive.name, entry["size"], digest)
    store.write(prefix + "manifest.json", manifest)
    store.write(prefix + "candidate.json", {"previous": previous, "entry": entry, "sha256": digest})
    print(f"Staged {variant}/{tag} (sha256 {digest})")


def history_before_change(store, variant, current, operation, tag):
    if not current:
        return []
    releases = store.read(f"{variant}/releases.json")["releases"]
    if releases and releases[0] == current:
        return releases
    if operation == "promote" and releases[1:2] == [current] and releases[0]["tag"] == tag:
        return releases[1:]
    if operation == "rollback" and releases and current not in releases:
        candidate = store.read(f"{variant}/{current['tag']}/candidate.json")
        if candidate["entry"] == current and candidate["previous"] == releases[0]["tag"]:
            return [current, *releases]
    raise ValueError(f"Inconsistent live catalogs for {variant}")


def prepare(store, variant, operation, tag):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    latest = store.read("latest.json")
    current = latest.get(variant)
    previous = current["tag"] if current else ""
    releases = history_before_change(store, variant, current, operation, tag)
    if operation == "rollback":
        if tag or len(releases) < 2:
            raise ValueError("Rollback requires a previous release and an empty tag input")
        target = releases[1]
        digest = ""
        updated = releases[1:]
    elif operation == "promote" and is_safe_tag(tag):
        prefix = f"{variant}/{tag}/"
        candidate = store.read(prefix + "candidate.json")
        if candidate["previous"] != previous or previous == tag:
            raise ValueError(f"Stale candidate: expected {candidate['previous']}, live is {previous}")
        target = candidate["entry"]
        digest = candidate["sha256"]
        manifest = store.read(prefix + "manifest.json")
        expected = release_entry(manifest, archive_filename(variant, tag), target["size"])
        if (manifest["id"] != variant or target["tag"] != tag or target != expected
                or not re.fullmatch("[a-f0-9]{64}", digest)):
            raise ValueError("Candidate does not match its manifest")
        updated = [target, *releases]
    else:
        raise ValueError("Provide a valid staged tag to promote")
    problems = check_entry_servable(variant, target)
    if problems:
        raise ValueError(problems)
    key = f"{variant}/{target['tag']}/{target['file']}"
    store.verify(key, target["size"], digest)
    change = {"previous": previous, "tag": target["tag"], "key": key, "sha256": digest}
    return change, latest, releases, updated


def publish(store, variant, operation, tag, approved):
    change, latest, original, updated = prepare(store, variant, operation, tag)
    if change != approved:
        raise ValueError("Deployment changed since review")
    latest[variant] = updated[0]
    history = f"{variant}/releases.json"
    store.write(history, {"releases": updated})
    try:
        store.write("latest.json", latest)
    except Exception:
        if store.read("latest.json").get(variant) != updated[0]:
            store.write(history, {"releases": original})
        raise
    print(f"{variant}: {change['previous']} → {change['tag']}")


def require_reviewers():
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/environments/standalone-production"
    environment = json.loads(subprocess.check_output(["gh", "api", endpoint]))
    if not any(rule["type"] == "required_reviewers" and rule["reviewers"]
               for rule in environment["protection_rules"]):
        raise ValueError("Configure required reviewers on standalone-production before publishing")


def gpu_runner(variant, operation, config):
    if operation == "rollback":
        return ""
    runners = json.loads(config or "{}")
    for name, label in runners.items():
        if name not in VARIANTS or not re.fullmatch(r"[a-zA-Z0-9._-]+", label):
            raise ValueError(f"Invalid STANDALONE_GPU_RUNNERS mapping for {name}")
    return runners.get(variant, "")


def main():
    command = sys.argv[1]
    if command == "plan":
        select_variants()
        return
    if command == "manifest":
        write_manifest(Path.cwd(), os.environ["VARIANT"], os.environ["RELEASE_TAG"], os.environ["REF"])
        return
    store = R2()
    if command == "stage":
        stage(store, json.loads(Path("manifest.json").read_text(encoding="utf-8")), os.environ["PREVIOUS"])
        return
    require_reviewers()
    variant = os.environ["VARIANT"]
    operation = os.environ["OPERATION"]
    tag = os.environ["RELEASE_TAG"]
    if command == "prepare":
        change, *_ = prepare(store, variant, operation, tag)
        runner = gpu_runner(variant, operation, os.environ.get("GPU_RUNNERS"))
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print(f"**{variant}** `{change['previous']}` → `{change['tag']}`", file=summary)
            if change["sha256"]:
                print(f"\nArchive SHA-256 `{change['sha256']}`", file=summary)
            if runner:
                print(f"\nGPU runner `{runner}`", file=summary)
        output(change=change, runner=runner)
    elif command == "publish":
        publish(store, variant, operation, tag, json.loads(os.environ["APPROVED_CHANGE"]))
    else:
        raise ValueError(command)


if __name__ == "__main__":
    main()
