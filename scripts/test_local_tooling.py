#!/usr/bin/env python3
"""Deterministic tests for build_local.py and serve_local.py metadata
generation - no network, no actual environment builds.

Run: python3 -m unittest scripts.test_local_tooling -v
 (or from scripts/: python3 -m unittest test_local_tooling)
"""

import base64
import hashlib
import importlib.metadata
import json
import re
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_local  # noqa: E402
import build_opencv_arm64  # noqa: E402
import serve_local  # noqa: E402


def manifest(**overrides):
    """A build_local-shaped manifest.json for the win-amd variant."""
    m = {
        "id": "win-amd",
        "version": "v0.4.61-local1",
        "build": 0,
        "archive_base": "comfyui-standalone-win-amd-v0.4.61-local1",
        "files": [],
        "comfyui_ref": "v0.4.61",
        "comfyui_commit": "a" * 40,
        "python_version": "3.13.12",
        "torch_version": "2.10.0+rocm7.14.0",
        "torchvision_version": "0.25.0+rocm7.14.0",
        "torchaudio_version": "2.10.0+rocm7.14.0",
        "pbs_release": "20260211",
        "uv_version": "0.9.5",
        "vendor_requirements": "requirements-amd-win.txt",
        "vendor_requirements_content": "torch",
        "comfyui_requirements_content": "x",
        "manager_requirements_content": "y",
        "build_date": "2026-07-26T12:00:00Z",
    }
    m.update(overrides)
    return m


class BuildNumberFromTag(unittest.TestCase):
    def test_env_suffix_extracted(self):
        self.assertEqual(build_local.build_number_from_tag("v0.4.61-env3"), 3)

    def test_non_env_tags_are_build_zero(self):
        for tag in ["v0.4.61-local1", "v0.4.61", "test"]:
            self.assertEqual(build_local.build_number_from_tag(tag), 0)


class SafeTag(unittest.TestCase):
    def test_accepts_release_and_local_tags(self):
        for tag in ["v0.4.61", "v0.4.61-env3", "v0.4.61-local1", "mybranch-local1"]:
            self.assertTrue(build_local.is_safe_tag(tag), tag)

    def test_rejects_tags_that_break_paths_or_urls(self):
        # Branch refs with '/' are the common footgun (default tag is
        # derived from --comfyui-ref); traversal must never reach disk.
        for tag in ["feature/foo-local1", "../evil", "a..b", "", ".hidden", "a b"]:
            self.assertFalse(build_local.is_safe_tag(tag), tag)


class VariantPythonVersion(unittest.TestCase):
    def test_overrides_win_over_default(self):
        try:
            build_local.VARIANT_PYTHON_VERSIONS["win-amd"] = "3.12.12"
            self.assertEqual(build_local.variant_python_version("win-amd"), "3.12.12")
        finally:
            del build_local.VARIANT_PYTHON_VERSIONS["win-amd"]

    def test_variants_without_override_use_workflow_default(self):
        for v in ["beta-win-nvidia-arm64", "win-nvidia", "win-amd", "linux-amd", "mac-mps"]:
            self.assertEqual(build_local.variant_python_version(v),
                             build_local.PYTHON_VERSION)


class WindowsArm64Requirements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (Path(__file__).resolve().parent.parent
                / "requirements-nvidia-arm64.txt")
        cls.text = path.read_text(encoding="utf-8")

    def test_nvidia_torch_pins_share_cuda_version(self):
        pins = dict(re.findall(
            r"^(torch|torchvision|torchaudio)==\S+\+(cu\d+)$", self.text, re.M))
        self.assertEqual(set(pins), {"torch", "torchvision", "torchaudio"})
        self.assertEqual(set(pins.values()), {"cu135"})

    def test_prereleases_are_not_enabled_for_all_comfyui_dependencies(self):
        self.assertNotRegex(self.text, r"(?m)^\s*--pre\s*$")

    def test_cryptography_uses_last_public_windows_arm64_wheel(self):
        self.assertIn("cryptography==46.0.3", self.text)

    def test_every_opencv_name_pins_the_build_from_the_pinned_commit(self):
        # find_version.py appends the 7-character commit (core.abbrev 7), so
        # bumping OPENCV_REF without these pins only fails at release install.
        pins = dict(re.findall(r"^(opencv[\w-]*)==([\d.]+\+[0-9a-f]+)$", self.text, re.M))
        self.assertEqual(len(re.findall(r"^opencv", self.text, re.M)), len(pins))
        self.assertEqual(set(pins),
                         {build_opencv_arm64.PROVIDER, *build_opencv_arm64.ALIASES})
        versions = set(pins.values())
        self.assertEqual(len(versions), 1, versions)
        self.assertTrue(versions.pop().endswith(f"+{build_opencv_arm64.OPENCV_REF[:7]}"))


class WindowsArm64NativeDependencies(unittest.TestCase):
    def test_install_resolves_opencv_with_full_requirements(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            wheels = [work / "opencv_contrib_python-4.14.0+c9cce3d-cp37-abi3-win_arm64.whl",
                      *(work / f"{build_opencv_arm64.wheel_name(name)}-4.14.0+c9cce3d-py3-none-any.whl"
                        for name in build_opencv_arm64.ALIASES)]
            with patch.object(build_local, "HOST_OS", "win"), \
                    patch.object(build_local.subprocess, "run"), \
                    patch.object(build_local, "run") as run, \
                    patch.object(build_local, "build_opencv_wheels", return_value=wheels) as build:
                build_local.install_requirements(
                    work, "beta-win-nvidia-arm64", "requirements-nvidia-arm64.txt")
            build.assert_called_once_with(work / "opencv-build")
            install = run.call_args_list[-1].args[0]
            for wheel in wheels:
                self.assertIn(str(wheel), install)
            self.assertIn("requirements_final.txt", install)
            requirements = (work / "requirements_final.txt").read_text()
            self.assertIn("--only-binary=blake3", requirements)
            self.assertIn("--only-binary=kornia-rs", requirements)
            self.assertIn("blake3==1.0.11", requirements)
            self.assertIn("kornia-rs==0.1.15", requirements)
            self.assertIn("-r ComfyUI/requirements.txt", requirements)
            self.assertIn("-r ComfyUI/manager_requirements.txt", requirements)

    def test_x64_install_does_not_build_or_install_arm64_wheels(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(build_local, "HOST_OS", "win"), \
                    patch.object(build_local.subprocess, "run"), \
                    patch.object(build_local, "run") as run, \
                    patch.object(build_local, "resolve_torch", return_value=""), \
                    patch.object(build_local, "build_opencv_wheels") as build:
                build_local.install_requirements(Path(tmp), "win-nvidia", "requirements-nvidia.txt")
            build.assert_not_called()
            self.assertFalse(any(str(arg).endswith(".whl") for arg in run.call_args.args[0]))

    def test_wheel_selection_requires_one_native_contrib_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ["opencv_contrib_python-4.14.0-cp37-abi3-win_amd64.whl",
                         "opencv_python-4.14.0-cp37-abi3-win_arm64.whl",
                         "opencv_contrib_python_headless-4.14.0-cp37-abi3-win_arm64.whl"]:
                wheel = directory / name
                wheel.touch()
                with self.assertRaises(RuntimeError):
                    build_opencv_arm64.find_wheel(directory)
                wheel.unlink()
            wheel = directory / "opencv_contrib_python-4.14.0+c9cce3d-cp37-abi3-win_arm64.whl"
            wheel.touch()
            self.assertEqual(build_opencv_arm64.find_wheel(directory), wheel)
            (directory / "extra.whl").touch()
            with self.assertRaises(RuntimeError):
                build_opencv_arm64.find_wheel(directory)

    def test_alias_wheels_hold_only_metadata_that_pins_the_provider(self):
        version = "4.14.0+c9cce3d"
        with tempfile.TemporaryDirectory() as tmp:
            for name in build_opencv_arm64.ALIASES:
                directory = Path(tmp) / name
                directory.mkdir()
                wheel = build_opencv_arm64.write_alias_wheel(directory, name, version)
                dist_info = f"{build_opencv_arm64.wheel_name(name)}-{version}.dist-info"
                self.assertEqual(wheel.name,
                                 f"{build_opencv_arm64.wheel_name(name)}-{version}-py3-none-any.whl")
                with zipfile.ZipFile(wheel) as zf:
                    contents = {path: zf.read(path) for path in zf.namelist()}
                    zf.extractall(directory / "site")
                # No cv2 files: uninstalling an alias must never touch the provider's.
                self.assertTrue(all(path.startswith(f"{dist_info}/") for path in contents))
                for line in contents[f"{dist_info}/RECORD"].decode().splitlines():
                    path, hash_, size = line.rsplit(",", 2)
                    if path.endswith("/RECORD"):
                        continue
                    digest = base64.urlsafe_b64encode(
                        hashlib.sha256(contents[path]).digest()).rstrip(b"=").decode()
                    self.assertEqual(hash_, f"sha256={digest}", path)
                    self.assertEqual(int(size), len(contents[path]), path)
                dist, = importlib.metadata.distributions(path=[str(directory / "site")])
                self.assertEqual(dist.metadata["Name"], name)
                self.assertEqual(dist.version, version)
                self.assertEqual(dist.requires, [f"{build_opencv_arm64.PROVIDER}=={version}"])
                # Identical bytes on every build keep the cached wheels stable.
                again = Path(tmp) / f"{name}-again"
                again.mkdir()
                self.assertEqual(
                    build_opencv_arm64.write_alias_wheel(again, name, version).read_bytes(),
                    wheel.read_bytes())

    def test_foreign_host_is_rejected_before_running_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "build"
            with patch.object(build_opencv_arm64.sys, "platform", "linux"), \
                    patch.object(build_opencv_arm64.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    build_opencv_arm64.build(work)
            run.assert_not_called()
            self.assertFalse(work.exists())


class OpenCvWheelCache(unittest.TestCase):
    """build-win-arm64-wheels.yml caches a smoke-tested wheel that
    build-standalone-env.yml restores at release time. The main workflow
    never runs on pull requests, so drift here would first fail a release."""

    @classmethod
    def setUpClass(cls):
        workflows = Path(__file__).resolve().parent.parent / ".github" / "workflows"
        cls.wheels = (workflows / "build-win-arm64-wheels.yml").read_text(encoding="utf-8")
        cls.release = (workflows / "build-standalone-env.yml").read_text(encoding="utf-8")

    @staticmethod
    def cache_entries(text):
        return re.findall(
            r"uses: actions/cache(?:/restore)?@\S+\n\s+with:\n\s+path: (\S+)\n\s+key: (opencv-python-.+)$",
            text, re.M)

    def test_release_restores_the_entry_the_wheel_workflow_saves(self):
        saved = self.cache_entries(self.wheels)
        self.assertEqual(len(saved), 1)
        self.assertEqual(self.cache_entries(self.release), saved)

    def test_key_follows_the_recipe_and_path_matches_the_build_output(self):
        (path, key), = self.cache_entries(self.wheels)
        self.assertIn("hashFiles('scripts/build_opencv_arm64.py')", key)
        # build_opencv_arm64.build() writes its wheel to <work-dir>/wheels.
        self.assertEqual(path, "build/opencv/wheels")
        for text in (self.wheels, self.release):
            self.assertIn("scripts/build_opencv_arm64.py --work-dir build/opencv", text)
        self.assertIn("build/opencv/wheels/*.whl", self.release)

    def test_platform_builds_wait_only_for_variant_selection(self):
        build_job = self.release[self.release.index("\n  build:\n"):
                                 self.release.index("\n  publish-manifests:\n")]
        self.assertEqual(re.findall(r"(?m)^    needs: (.+)$", build_job), ["plan"])

    def test_metadata_publishes_are_serialized_and_merge_manifests(self):
        publish = self.release[self.release.index("\n  publish-manifests:\n"):]
        self.assertRegex(publish, r"(?m)^    concurrency:\n      group: \S+\n"
                                  r"      cancel-in-progress: false$")
        # The tag comes from the built manifests, which carry it even when a
        # dispatch auto-computed it, and the release's manifests.json is merged.
        self.assertIn("tag_name: ${{ steps.combine.outputs.tag }}", publish)
        self.assertIn('"gh", "release", "download", tag', publish)


class WorkflowParity(unittest.TestCase):
    """build_local.py mirrors the CI workflow's env and the variants in
    .github/build-variants.yml; these fail when either changes without
    updating the tooling."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent.parent
        cls.text = (root / ".github" / "workflows"
                    / "build-standalone-env.yml").read_text(encoding="utf-8")
        matrix = (root / ".github" / "build-variants.yml").read_text(encoding="utf-8")
        # Commented-out entries don't match the anchored regex.
        starts = [(m.start(), m.group(1))
                  for m in re.finditer(r"^- id: ([\w-]+)$", matrix, re.M)]
        ends = [s for s, _ in starts[1:]] + [len(matrix)]
        cls.entries = {vid: matrix[start:end]
                       for (start, vid), end in zip(starts, ends)}

    def test_build_matrix_comes_from_the_variants_file(self):
        planner = Path(__file__).with_name("bundle_release.py").read_text(encoding="utf-8")
        self.assertIn("python scripts/bundle_release.py plan", self.text)
        self.assertIn('".github/build-variants.yml"', planner)
        self.assertIn("include: ${{ fromJSON(needs.plan.outputs.include) }}", self.text)

    def test_stable_bundle_check_runs_once_a_day(self):
        self.assertEqual(re.findall(r'(?m)^    - cron: "(.+)"$', self.text), ["23 18 * * *"])

    def test_python_and_pbs_defaults_match(self):
        self.assertIn(f'PYTHON_VERSION: "{build_local.PYTHON_VERSION}"', self.text)
        self.assertIn(f'PBS_RELEASE: "{build_local.PBS_RELEASE}"', self.text)

    def test_variant_ids_match_matrix(self):
        self.assertEqual(sorted(self.entries), sorted(build_local.VARIANTS))

    def test_vendor_requirements_match_matrix(self):
        for vid, block in self.entries.items():
            m = re.search(r"^\s+vendor_requirements: (\S+)$", block, re.M)
            self.assertIsNotNone(m, vid)
            self.assertEqual(m.group(1), build_local.VARIANTS[vid], vid)

    def test_python_platforms_match_matrix(self):
        for vid, block in self.entries.items():
            m = re.search(r"^\s+python_platform: (\S+)$", block, re.M)
            self.assertIsNotNone(m, vid)
            self.assertEqual(m.group(1), build_local.PYTHON_PLATFORMS[vid], vid)

    def test_python_version_overrides_match_matrix(self):
        overrides = {}
        for vid, block in self.entries.items():
            m = re.search(r'^\s+python_version: "([\d.]+)"$', block, re.M)
            if m:
                overrides[vid] = m.group(1)
        self.assertEqual(overrides, build_local.VARIANT_PYTHON_VERSIONS)

    def test_7z_parameters_match(self):
        self.assertIn(" ".join(build_local.SEVENZ_ARGS), self.text)



class VariantOs(unittest.TestCase):
    def test_beta_prefix_does_not_change_the_host_os(self):
        # beta- hides a vendor id from shipped desktops; the OS segment that
        # gates local builds and picks the archive format follows it.
        self.assertEqual(build_local.variant_os("beta-win-nvidia-arm64"), "win")
        self.assertEqual(build_local.variant_os("win-nvidia"), "win")
        self.assertEqual(build_local.variant_os("mac-mps"), "mac")


class ArchiveFilename(unittest.TestCase):
    def test_mac_uses_tar_gz_others_7z(self):
        self.assertEqual(build_local.archive_filename("mac-mps", "v1-local1"),
                         "comfyui-standalone-mac-mps-v1-local1.tar.gz")
        self.assertEqual(build_local.archive_filename("win-amd", "v1-local1"),
                         "comfyui-standalone-win-amd-v1-local1.7z")
        self.assertEqual(build_local.archive_filename("linux-nvidia", "v1-local1"),
                         "comfyui-standalone-linux-nvidia-v1-local1.7z")
        self.assertEqual(build_local.archive_filename("beta-win-nvidia-arm64", "v1-local1"),
                         "comfyui-standalone-beta-win-nvidia-arm64-v1-local1.7z")


class BuildManifest(unittest.TestCase):
    def test_shape_matches_ci_manifest(self):
        m = build_local.build_manifest(
            "win-amd", "v0.4.61-env2", "v0.4.61", "b" * 40,
            {"torch": "2.10.0+rocm7.14.0", "torchvision": "0.25.0+rocm7.14.0",
             "torchaudio": "2.10.0+rocm7.14.0", "uv": "0.9.5"},
            "requirements-amd-win.txt",
            {"vendor": "torch", "comfyui": "x", "manager": "y"},
        )
        # Field-for-field the CI 'Generate build manifest' step's output.
        self.assertEqual(m["id"], "win-amd")
        self.assertEqual(m["build"], 2)
        self.assertEqual(m["archive_base"], "comfyui-standalone-win-amd-v0.4.61-env2")
        # CI archives the manifest before populating the files list.
        self.assertEqual(m["files"], [])
        self.assertEqual(m["python_version"], build_local.PYTHON_VERSION)
        self.assertEqual(m["vendor_requirements_content"], "torch")
        # ISO-8601 Zulu, same format string as the workflow's `date -u`.
        self.assertRegex(m["build_date"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class ReleaseEntry(unittest.TestCase):
    def test_maps_manifest_to_r2_variant_shape(self):
        entry = serve_local.release_entry(manifest(), "archive.7z", 123)
        self.assertEqual(entry, {
            "tag": "v0.4.61-local1",
            "comfyui_version": "v0.4.61",
            "comfyui_commit": "a" * 40,
            "build": 0,
            "date": "2026-07-26T12:00:00Z",
            "file": "archive.7z",
            "size": 123,
            "python_version": "3.13.12",
            "torch_version": "2.10.0+rocm7.14.0",
            "torchvision_version": "0.25.0+rocm7.14.0",
            "torchaudio_version": "2.10.0+rocm7.14.0",
        })


class CheckEntryServable(unittest.TestCase):
    def entry(self, **overrides):
        e = serve_local.release_entry(manifest(), "ok-file.7z", 1)
        e.update(overrides)
        return e

    def test_valid_entry_has_no_problems(self):
        self.assertEqual(serve_local.check_entry_servable("win-amd", self.entry()), [])

    def test_rejects_what_the_app_validator_drops(self):
        # Mirrors SAFE_SEGMENT / isSafeFilename / size checks in r2Catalog.ts.
        self.assertTrue(serve_local.check_entry_servable("win-amd", self.entry(tag="../evil")))
        self.assertTrue(serve_local.check_entry_servable("win-amd", self.entry(file="a/b.7z")))
        self.assertTrue(serve_local.check_entry_servable("win-amd", self.entry(size=0)))
        self.assertTrue(serve_local.check_entry_servable("bad/variant", self.entry()))


class BuildMetadata(unittest.TestCase):
    def test_newest_per_vendor_wins_latest(self):
        older = serve_local.release_entry(
            manifest(version="v0.4.60-local1", build_date="2026-07-01T00:00:00Z"), "old.7z", 1)
        newer = serve_local.release_entry(manifest(), "new.7z", 2)
        latest, releases = serve_local.build_metadata(
            [("win-amd", older), ("win-amd", newer)])
        self.assertEqual(latest["win-amd"]["file"], "new.7z")
        self.assertEqual([e["file"] for e in releases["win-amd"]["releases"]],
                         ["new.7z", "old.7z"])


class GenerateEndToEnd(unittest.TestCase):
    def make_tree(self, root, m, archive_name=None):
        d = root / m["id"] / m["version"]
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        (d / (archive_name or m["archive_base"] + ".7z")).write_bytes(b"payload")

    def test_generates_r2_layout_from_built_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dist"
            self.make_tree(root, manifest())
            stacks = Path(tmp) / "torch-index-stacks.json"
            stacks.write_text("{}", encoding="utf-8")

            serve_local.generate(root, stacks)

            latest = json.loads((root / "latest.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["win-amd"]["tag"], "v0.4.61-local1")
            self.assertEqual(latest["win-amd"]["size"], len(b"payload"))
            releases = json.loads(
                (root / "win-amd" / "releases.json").read_text(encoding="utf-8"))
            self.assertEqual(len(releases["releases"]), 1)
            self.assertTrue((root / "torch-index-stacks.json").is_file())

    def test_rejects_layout_that_would_404(self):
        # Metadata points at <root>/<id>/<tag>/<file>; a tree whose dirs
        # disagree with the manifest would generate URLs that 404.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dist"
            m = manifest()
            d = root / "wrong-dir" / m["version"]
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            (d / (m["archive_base"] + ".7z")).write_bytes(b"x")
            with self.assertRaises(SystemExit):
                serve_local.generate(root, Path(tmp) / "missing.json")

    def test_empty_tree_fails_instead_of_serving_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dist"
            root.mkdir()
            with self.assertRaises(SystemExit):
                serve_local.generate(root, Path(tmp) / "missing.json")


if __name__ == "__main__":
    unittest.main()
