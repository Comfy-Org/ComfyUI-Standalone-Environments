# ComfyUI-Launcher-Environments

Standalone environment definitions consumed by [ComfyUI Desktop 2.0](https://github.com/Comfy-Org/ComfyUI-Desktop-2.0-Beta) to provision Python environments for ComfyUI installations.

## Torch index stacks manifest

`torch-index-stacks.json` lists the index-served PyTorch stacks (pip-applied
tuples with no bundle artifact) that the desktop app offers in its PyTorch
picker, e.g. legacy CUDA builds for GPUs the current bundles dropped. The
desktop app fetches it from R2 on every update check, so new stacks ship by
editing this file - no app release needed.

- Edit via pull request; CI validates the file with
  `scripts/validate_torch_index_stacks.py` (the app silently drops invalid
  entries, so validation runs here where a mistake fails loudly).
- On merge to `main`, the `Publish Torch Index Stacks` workflow uploads it to
  `standalone-environments/torch-index-stacks.json` on R2. The desktop app
  also has a GCS fallback mirror that is synced outside this repository -
  until that sync is automated
  ([#10](https://github.com/Comfy-Org/ComfyUI-Standalone-Environments/issues/10)),
  fallback clients can serve a stale manifest after a withdrawal, so update
  the mirror alongside urgent changes.
- The desktop app validates entries default-deny at runtime; this file cannot
  point installs at arbitrary indexes.
- An explicit empty `"stacks": []` withdraws every index-served stack from
  all apps; deleting entries selectively withdraws just those.
- Stable entries never carry PEP 440 dev (nightly) versions - validation
  rejects them. Nightlies use `"kind": "pytorch-nightly-index"` and are
  managed exclusively by the scheduled `Refresh Nightly Torch Stacks`
  workflow (`scripts/refresh_nightly_stacks.py`), which re-resolves exact
  dated tuples from the live nightly indexes daily, validates, commits,
  and publishes. Do not hand-edit nightly entries: dated nightly wheels
  are purged from pytorch.org's index after roughly 60 days, so they are
  pins that decay - validation rejects any nightly entry older than 7
  days, and the desktop app stops offering entries ~45 days after their
  wheel date. The tag allowlist (`NIGHTLY_TAGS`, currently `cu132`) lives
  in the refresh script; old app versions ignore the nightly kind
  entirely.

## Stable standalone bundles

Once a day at 18:23 UTC, **Build Standalone Environment** checks the latest
published stable ComfyUI release against each variant’s `comfyui_version`
in R2’s `latest.json`. It skips variants already live or staged for that
release. A failed variant retries on the next check. Successful variants
can be promoted independently. Scheduled builds never create a GitHub
release or push a tag.

Each successful job stages the archive and manifest under
`standalone-environments/<variant>/<tag>/` in R2. It writes
`candidate.json` last, with the archive digest and the live tag it would
replace. The workflow leaves both Desktop catalogs unchanged. It does
not launch ComfyUI or run automated QA on the bundle.

### Manual QA and promotion

1. Open the QA reminder in Slack or the build summary in GitHub Actions.
   It lists the staged downloads, any missing variants and changes to torch.
2. Download your variant on the target machine and extract it into a fresh
   directory. Launch it from that directory with
   `.\standalone-env\python.exe -s .\ComfyUI\main.py` on Windows or
   `./standalone-env/bin/python3 -s ComfyUI/main.py` on macOS or Linux.
   Use `--cpu` for the CPU variant. Confirm the expected device and version
   and try a representative workflow. Leave the candidate staged if QA fails.
3. After QA, follow the Slack link to
   [Promote Standalone Environment](https://github.com/Comfy-Org/ComfyUI-Standalone-Environments/actions/workflows/promote-standalone-env.yml).
   Select **Run workflow** on `main`. Enter the variant id, choose
   `promote`, paste the exact bundle tag from the reminder and run it.
   Running the workflow signs off on QA and publishes that variant
   immediately. There is no second approval.
4. To roll back, run the same workflow with the variant id, choose
   `rollback` and leave the tag blank. The previous release goes live
   without a rebuild.

You can also promote or roll back a Windows NVIDIA bundle from the CLI.

```sh
gh workflow run promote-standalone-env.yml -f variant=win-nvidia -f operation=promote -f tag=v0.48.0-env2
gh workflow run promote-standalone-env.yml -f variant=win-nvidia -f operation=rollback
```

The workflow serializes catalog writes and rejects candidates whose
previous tag no longer matches the live one. It updates both `latest.json`
and the first entry of the variant’s `releases.json`, which Desktop uses
for installs. Rollback removes the withdrawn entry from the list. R2 keeps
the archives. Use a manual build for a replacement.

### Torch upgrades and holds

Each new build resolves stable torch, torchvision and torchaudio together
with ComfyUI and Manager. CI uses the versions in the variant’s current
live bundle as additional minimums. Local builds use the checked-in
minimums. The resolver prefers the vendor index and requires the wheels
to match CUDA 13.0, XPU, CPU, ROCm 7.14.x or macOS as applicable. It
passes the exact resolved versions to pip and records the installed
versions in the manifest. A conflict fails that variant and leaves the
live catalog alone. A torch release alone does not trigger a rebuild.

Use the package specifiers in the variant’s `requirements-*.txt` file.

- `torch>=2.12.1` allows compatible upgrades.
- `torch==2.14.1+cu130` holds a specific CUDA wheel. Use exact versions
  for all three packages to freeze the entire stack. Preserve any
  `[device-all]` extras on AMD. Change back to `>=` with the public
  version number to resume upgrades.
- Windows ARM64 keeps the three exact NVIDIA wheels in
  `requirements-nvidia-arm64.txt`, including `torch==2.15.0+cu135`.

### Slack reminders

Set the repository secret `SLACK_WEBHOOK_URL` to the incoming webhook for
the QA channel. Scheduled checks post at most once every 72 hours,
including planning failures and partial builds. GitHub Actions caches
the time of the last successful post and links to any builds staged
since then. The next eligible check includes those QA links, even if
there is nothing new to build. Other empty checks stay quiet. Each run
still reports its results in the Actions summary.

Successful promotions stay quiet in Slack. Check GitHub Actions for the
variant, tag and result. Manual builds, tag pushes, unsuccessful promotions
and all rollbacks report immediately without affecting scheduled reminders.

### Manual builds and hotfixes

Run **Build Standalone Environment** with an optional `comfyui_ref`
(branch or tag) and comma- or space-separated `variants` from
`.github/build-variants.yml`. Leave `variants` empty to build all.
Unknown ids fail before any build starts.

```sh
gh workflow run build-standalone-env.yml -f comfyui_ref=v0.48.0 -f variants=beta-win-nvidia-arm64
```

A manual dispatch forces a fresh build even if that version was staged
or promoted before. Leave `release_tag` empty for the next free
`vX.Y.Z-envN` tag. For a branch with a slash, supply a path-safe tag.
Existing variant/tag directories are never overwritten.

Manual builds and tag pushes also upload GitHub draft release assets.
Keep drafts unpublished. Publishing a draft pushes a tag and triggers
a full build. These builds use the same manual promotion process.

## Building and testing environments locally (no publishing)

`scripts/build_local.py` reproduces the `Build Standalone Environment`
workflow for one variant on your machine, and `scripts/serve_local.py`
serves the result with the same URL layout as R2 so a dev desktop can
ingest it. Nothing is uploaded anywhere.

Prerequisites: Python 3, `git`, 7-Zip (`7z` on PATH, or the default
Windows install location), network access, and tens of GB of free disk.
Only variants matching the host OS can be built (pip resolves wheels for
the running platform) - for other platforms, run the workflow via
`workflow_dispatch` on a fork without R2 secrets, which skips staging
and leaves the archives on the draft GitHub release.

```powershell
# 1. Build a variant (output lands in dist/<variant>/<tag>/)
python scripts/build_local.py win-nvidia --comfyui-ref v0.4.61

# 2. Generate R2-style metadata and serve dist/ on 127.0.0.1:8000.
#    Also serves the working-tree torch-index-stacks.json, so local
#    manifest edits are testable the same way.
python scripts/serve_local.py

# 3. Point an unpackaged desktop at it (packaged builds ignore this)
cd ..\ComfyUI-Launcher
$env:COMFY_STANDALONE_BASE_URL = 'http://127.0.0.1:8000'; pnpm dev
```

While the override is active the desktop's GCS mirror fallback is
disabled, so a failure against the local server fails loudly instead of
silently falling back to production metadata. Local builds default to a
`<ref>-local1` tag; keep a `-local` suffix so a local artifact can never
shadow a real release tag. Keep `build_local.py`'s constants in sync
with the workflow and `.github/build-variants.yml` when they change;
`scripts/test_local_tooling.py` covers the metadata generation
(`python -m unittest scripts.test_local_tooling`).
