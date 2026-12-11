import contextlib
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_local
import bundle_release as bundles
import smoke_bundle

REF = "v0.48.0"
TAG = REF + "-env2"
VARIANT = "win-nvidia"
OLD = "v0.42.1-env1"
VARIANTS = [{"id": VARIANT}, {"id": "mac-mps"}, {"id": "beta-win-nvidia-arm64"}]


def entry(tag):
    return {"tag": tag, "file": build_local.archive_filename(VARIANT, tag), "size": 42,
            "comfyui_version": tag.split("-env")[0]}


class Store:
    def __init__(self):
        self.data = {
            "latest.json": {VARIANT: entry(OLD), "beta-win-nvidia-arm64": entry(REF + "-env1")},
            f"{VARIANT}/releases.json": {"releases": [entry(OLD), entry("v0.34.0-env1")]},
        }
        self.upload = Mock()
        self.verify = Mock()

    def keys(self, prefix):
        return [k for k in self.data if k.startswith(prefix)]

    def read(self, key):
        return copy.deepcopy(self.data[key])

    def write(self, key, value):
        self.data[key] = copy.deepcopy(value)


class Plan(unittest.TestCase):
    def test_only_published_stable_tags_qualify(self):
        release = {"tag_name": REF, "draft": False, "prerelease": False}
        self.assertEqual(bundles.stable_ref(release), REF)
        for change in [{"draft": True}, {"prerelease": True}, {"tag_name": REF + "-rc1"}]:
            with self.assertRaises(ValueError):
                bundles.stable_ref({**release, **change})

    def test_schedule_skips_current_and_waiting_for_review_but_retries_partial_upload(self):
        store = Store()
        store.write(f"{VARIANT}/{TAG}/candidate.json", {"previous": OLD, "entry": entry(TAG)})
        store.write(f"mac-mps/{TAG}/manifest.json", {})
        rows, tag = bundles.plan(store, VARIANTS, REF, scheduled=True)
        self.assertEqual(rows, [{"id": "mac-mps", "previous": ""}])
        self.assertEqual(tag, REF + "-env3")
        store.write(f"mac-mps/{tag}/candidate.json", {"previous": "", "entry": entry(tag)})
        self.assertEqual(bundles.plan(store, VARIANTS, REF, scheduled=True)[0], [])

    def test_superseded_candidate_can_be_rebuilt(self):
        store = Store()
        store.write(f"{VARIANT}/{TAG}/candidate.json", {"previous": "v0.34.0-env1"})
        rows, tag = bundles.plan(store, VARIANTS[:1], REF, scheduled=True)
        self.assertEqual(rows[0]["previous"], OLD)
        self.assertEqual(tag, REF + "-env3")

    def test_manual_force_and_variant_validation(self):
        store = Store()
        rows, tag = bundles.plan(store, VARIANTS, "hotfix/branch",
                                 "mac-mps, beta-win-nvidia-arm64", "fix-1")
        self.assertEqual([row["id"] for row in rows], ["mac-mps", "beta-win-nvidia-arm64"])
        self.assertEqual(tag, "fix-1")
        for args in [(REF, "unknown"), ("bad\\nref", ""), (REF, "", "../bad")]:
            with self.assertRaises(ValueError):
                bundles.plan(store, VARIANTS, *args)
        store.write(f"{VARIANT}/{OLD}/manifest.json", {})
        with self.assertRaisesRegex(ValueError, "replace"):
            bundles.plan(store, VARIANTS, REF, override=OLD)

    def test_no_fallback_to_an_empty_catalog_on_r2_failure(self):
        with self.assertRaises(ValueError):
            bundles.plan(None, VARIANTS, REF, scheduled=True)
        store = Store()
        del store.data["latest.json"]
        with self.assertRaises(KeyError):
            bundles.plan(store, VARIANTS, REF, scheduled=True)

    def test_vendor_pins_are_required_even_with_extras(self):
        versions = {"torch": "2.1+gpu", "torchaudio": "2.0", "torchvision": "1.0"}
        requirements = "torch[device-all]==2.1+gpu\ntorchaudio==2.0\ntorchvision==1.0\n"
        build_local.check_torch_pins(requirements, versions)
        with self.assertRaisesRegex(ValueError, "torchvision"):
            build_local.check_torch_pins(requirements, {**versions, "torchvision": "N/A"})


class Deployment(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.initial = self.store.read("latest.json")
        self.history = f"{VARIANT}/releases.json"
        self.prefix = f"{VARIANT}/{TAG}/"
        self.manifest = build_local.build_manifest(
            VARIANT, TAG, REF, "a" * 40,
            {"torch": "2.12.1+cu130", "torchvision": "0.27.1+cu130",
             "torchaudio": "2.11.0+cu130", "uv": "0.13.0"},
            "requirements-nvidia.txt", {"vendor": "", "comfyui": "", "manager": ""})
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        Path(build_local.archive_filename(VARIANT, TAG)).write_bytes(b"bundle")

    def stage(self):
        bundles.stage(self.store, self.manifest, OLD)

    def promote(self):
        change, *_ = bundles.prepare(self.store, VARIANT, "promote", TAG)
        bundles.publish(self.store, VARIANT, "promote", TAG, change)

    def test_stage_is_invisible_and_rollback_restores_both_catalogs_without_rebuilding(self):
        original = self.store.read(self.history)
        self.stage()
        self.assertEqual(self.initial, self.store.read("latest.json"))
        self.assertEqual(original, self.store.read(self.history))
        self.promote()
        latest = self.store.read("latest.json")
        head = self.store.read(self.history)["releases"][0]
        self.assertEqual(latest, {**self.initial, VARIANT: head})
        self.assertEqual(head["tag"], TAG)
        self.assertEqual(head["size"], 6)
        rollback, *_ = bundles.prepare(self.store, VARIANT, "rollback", "")
        self.assertEqual(rollback["tag"], OLD)
        bundles.publish(self.store, VARIANT, "rollback", "", rollback)
        self.assertEqual(self.initial, self.store.read("latest.json"))
        self.assertEqual(original, self.store.read(self.history))
        self.store.upload.assert_called_once()
        self.assertEqual(bundles.plan(self.store, VARIANTS[:1], REF, scheduled=True)[0], [])
        self.assertEqual(bundles.plan(self.store, VARIANTS[:1], REF)[1], REF + "-env3")

    def test_failed_upload_cannot_be_promoted(self):
        self.store.verify.side_effect = ValueError("short upload")
        with self.assertRaisesRegex(ValueError, "short upload"):
            self.stage()
        with self.assertRaises(KeyError):
            self.promote()
        self.assertEqual(self.initial, self.store.read("latest.json"))

    def test_staged_paths_are_immutable_and_manifest_is_checked(self):
        self.stage()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.stage()
        self.store.data[self.prefix + "manifest.json"]["id"] = "win-cpu"
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.promote()

    def test_stale_review_cannot_move_a_variant_twice(self):
        self.stage()
        change, *_ = bundles.prepare(self.store, VARIANT, "promote", TAG)
        self.store.data[self.prefix + "candidate.json"]["sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "since review"):
            bundles.publish(self.store, VARIANT, "promote", TAG, change)
        self.promote()
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.promote()

    def test_approval_preserves_concurrent_updates_to_other_variants(self):
        self.stage()
        change, *_ = bundles.prepare(self.store, VARIANT, "promote", TAG)
        self.store.data["latest.json"]["mac-mps"] = entry(TAG)
        bundles.publish(self.store, VARIANT, "promote", TAG, change)
        self.assertEqual(self.store.read("latest.json")["mac-mps"], entry(TAG))

    def test_retry_finishes_an_interrupted_promotion_or_rollback(self):
        self.stage()
        original = self.store.read(self.history)
        change, _, _, updated = bundles.prepare(self.store, VARIANT, "promote", TAG)
        self.store.write(self.history, {"releases": updated})
        bundles.publish(self.store, VARIANT, "promote", TAG, change)
        self.assertEqual(self.store.read(self.history)["releases"], updated)
        rollback, *_ = bundles.prepare(self.store, VARIANT, "rollback", "")
        self.store.write(self.history, original)
        bundles.publish(self.store, VARIANT, "rollback", "", rollback)
        self.assertEqual(self.initial, self.store.read("latest.json"))
        self.assertEqual(original, self.store.read(self.history))

    def test_catalog_write_failure_restores_installer_history(self):
        self.stage()
        history = self.store.read(self.history)
        write = self.store.write

        def fail_latest(key, value):
            if key == "latest.json":
                raise OSError("R2 unavailable")
            write(key, value)

        self.store.write = fail_latest
        with self.assertRaises(OSError):
            self.promote()
        self.assertEqual(self.initial, self.store.read("latest.json"))
        self.assertEqual(history, self.store.read(self.history))

    @patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo")
    @patch("bundle_release.subprocess.check_output")
    def test_empty_or_unprotected_environment_blocks_publication(self, gh):
        for rules in [[], [{"type": "wait_timer"}], [{"type": "required_reviewers", "reviewers": []}]]:
            gh.return_value = json.dumps({"protection_rules": rules})
            with self.assertRaises(ValueError):
                bundles.require_reviewers()
        gh.return_value = json.dumps({"protection_rules": [
            {"type": "required_reviewers", "reviewers": [{"type": "Team"}]}]})
        bundles.require_reviewers()


class Smoke(unittest.TestCase):
    def test_opt_in_gpu_generation_only_for_configured_promotions(self):
        config = '{"beta-win-nvidia-arm64":"proart"}'
        self.assertEqual(bundles.gpu_runner("beta-win-nvidia-arm64", "promote", config), "proart")
        self.assertEqual(bundles.gpu_runner("win-nvidia", "promote", config), "")
        self.assertEqual(bundles.gpu_runner("beta-win-nvidia-arm64", "rollback", config), "")
        self.assertIn("KSampler", {node["class_type"] for node in smoke_bundle.workflow("model").values()})
        self.assertEqual(smoke_bundle.workflow()["1"]["class_type"], "EmptyImage")

    @patch("smoke_bundle.request")
    def test_cpu_fallback_and_failed_prompts_block_gpu_approval(self, request):
        server = Mock()
        server.poll.return_value = None
        info = {"system": {"comfyui_version": REF}, "devices": [{"type": "cpu"}]}
        request.return_value = info
        with self.assertRaisesRegex(RuntimeError, "Unexpected primary device"):
            smoke_bundle.exercise(server, "url", None, "model")
        info["devices"][0]["type"] = "cuda"
        request.side_effect = [info, {"prompt_id": "abc"}, {"abc": {"status": {"status_str": "error"}}}]
        with self.assertRaisesRegex(RuntimeError, "Workflow failed"):
            smoke_bundle.exercise(server, "url", None, "model")

    def test_early_exit_and_timeout_are_errors(self):
        server = Mock()
        server.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            smoke_bundle.wait_for(server, "startup", Mock())
        with self.assertRaises(TimeoutError):
            smoke_bundle.wait_for(server, "startup", Mock(), timeout=0)
