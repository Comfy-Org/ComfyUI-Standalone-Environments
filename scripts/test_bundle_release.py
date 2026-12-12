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
import notify_bundle
import torch_versions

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
        self.assertEqual(rows, [{"id": "mac-mps", "previous": "", "live": {}}])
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


class ScheduledReminders(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(patch.dict(os.environ, {
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "org/repo",
            "GITHUB_EVENT_NAME": "schedule",
            "GITHUB_RUN_ID": "1",
            "GITHUB_STEP_SUMMARY": "summary.md",
            "SLACK_WEBHOOK_URL": "https://example.com/webhook",
            "VARIANTS": json.dumps([{"id": VARIANT, "live": {}}]),
            "RELEASE_TAG": TAG,
            "MESSAGE": "",
        }))
        self.clock = self.enterContext(patch("notify_bundle.time.time", return_value=1800000000))
        self.post = self.enterContext(patch("notify_bundle.post_slack"))

    def test_planning_and_build_failures_share_one_72_hour_interval(self):
        notify_bundle.main()
        self.post.assert_called_once()
        self.clock.return_value += 72 * 3600 - 1
        os.environ["MESSAGE"] = "Standalone bundle planning failed"
        notify_bundle.main()
        self.post.assert_called_once()
        self.assertIn(os.environ["MESSAGE"], Path("summary.md").read_text())
        self.clock.return_value += 1
        notify_bundle.main()
        self.assertEqual(self.post.call_count, 2)
        self.assertIn(os.environ["MESSAGE"], self.post.call_args.args[1])

    def test_quiet_check_delivers_deferred_qa_once_without_repeating_failures(self):
        notify_bundle.main()
        self.clock.return_value += 24 * 3600
        os.environ["GITHUB_RUN_ID"] = "2"
        manifest = Path(f"staged-{VARIANT}/manifest.json")
        manifest.parent.mkdir()
        manifest.write_text(json.dumps({"id": VARIANT, "version": TAG, "torch_version": "2.14.1"}))
        notify_bundle.main()
        self.post.assert_called_once()
        self.assertIn("1 of 1 variants staged", Path("summary.md").read_text())
        manifest.unlink()
        os.environ.update(GITHUB_RUN_ID="3", VARIANTS="[]")
        self.clock.return_value += 48 * 3600
        notify_bundle.main()
        self.assertEqual(self.post.call_count, 2)
        text = self.post.call_args.args[1]
        self.assertIn(f"/actions/runs/2|{TAG}", text)
        self.assertNotIn("No staging confirmation", text)
        self.clock.return_value += 72 * 3600
        notify_bundle.main()
        self.assertEqual(self.post.call_count, 2)

    def test_manual_reports_do_not_consume_or_extend_the_interval(self):
        notify_bundle.main()
        self.clock.return_value += 24 * 3600
        for event in ("workflow_dispatch", "push"):
            with patch.dict(os.environ, GITHUB_EVENT_NAME=event):
                notify_bundle.main()
        self.assertEqual(self.post.call_count, 3)
        self.clock.return_value += 48 * 3600
        notify_bundle.main()
        self.assertEqual(self.post.call_count, 4)

    def test_failed_delivery_does_not_start_the_interval(self):
        self.post.side_effect = RuntimeError("Slack rejected the bundle notification")
        with self.assertRaises(RuntimeError):
            notify_bundle.main()
        self.post.side_effect = None
        notify_bundle.main()
        self.assertEqual(self.post.call_count, 2)


class ReleaseInputs(unittest.TestCase):
    def test_only_public_versions_become_minimums(self):
        bounds = torch_versions.live_minimums({
            "torch": "2.13.0+rocm7.14.1", "torchaudio": "2.11.0.2+rocm7.14.1",
        })
        self.assertEqual(bounds, "torch>=2.13.0\nrocm>=7.14.1\ntorchaudio>=2.11.0.2\n")

    def test_windows_arm64_keeps_the_exact_nvidia_stack(self):
        name = "beta-win-nvidia-arm64"
        requirements = (build_local.REPO_ROOT / build_local.VARIANTS[name]).read_text()
        fixed = torch_versions.pins(requirements)
        self.assertEqual(set(fixed), set(torch_versions.PACKAGES))
        self.assertEqual(torch_versions.resolve_torch(None, name, requirements, "", {}, None, None), "")

    def test_a_gpu_bundle_cannot_select_a_different_wheel_family(self):
        versions = {name: "2.15.0+cu130" for name in torch_versions.PACKAGES}
        torch_versions.require_track(VARIANT, versions)
        for mismatch in ["2.15.0", "2.15.0+cu132", "2.15.0+cpu"]:
            with self.assertRaises(ValueError):
                torch_versions.require_track(VARIANT, {**versions, "torch": mismatch})

    def test_one_reminder_links_only_staged_variants_and_shows_the_torch_change(self):
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        directory = Path(f"staged-{VARIANT}")
        directory.mkdir()
        manifest = {"id": VARIANT, "version": TAG, "torch_version": "2.14.1+cu130"}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        variants = [{"id": VARIANT, "live": {"torch": "2.12.1+cu130"}}, {"id": "mac-mps"}]
        text = notify_bundle.qa_reminder(variants, TAG, "repo", lambda label, href: f"<{href}|{label}>")
        self.assertIn("1 of 2", text)
        self.assertIn(f"/{VARIANT}/{TAG}/{build_local.archive_filename(VARIANT, TAG)}", text)
        self.assertIn("2.12.1+cu130 → 2.14.1+cu130", text)
        self.assertIn("No staging confirmation for mac-mps", text)
        self.assertNotIn(".tar.gz", text)
        self.assertIn("/actions/workflows/promote-standalone-env.yml", text)
