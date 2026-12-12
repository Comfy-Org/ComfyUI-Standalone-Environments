import html
import json
import os
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

from build_local import archive_filename

ASSETS = "https://desktop-assets.comfy.org/standalone-environments"
REMINDER_INTERVAL = timedelta(days=3).total_seconds()


def qa_reminder(variants, tag, repo, link):
    ready = []
    missing = []
    for variant in variants:
        name = variant["id"]
        path = Path(f"staged-{name}/manifest.json")
        if not path.exists():
            missing.append(name)
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["id"] != name or manifest["version"] != tag:
            raise ValueError(f"Unexpected QA manifest for {name}/{tag}")
        url = f"{ASSETS}/{name}/{tag}/{archive_filename(name, tag)}"
        previous = variant["live"].get("torch")
        version = manifest["torch_version"]
        if previous and previous != version:
            version = f"{previous} → {version}"
        ready.append(f"• {link(name, url)} · torch `{version}`")

    lines = [f"Desktop bundle `{tag}` — {len(ready)} of {len(variants)} variants staged."]
    if ready:
        guide = link("manual QA", f"{repo}/blob/main/README.md#manual-qa-and-promotion")
        promote = link("Promote Standalone Environment", f"{repo}/actions/workflows/promote-standalone-env.yml")
        lines.append(f"Please download your variant for {guide}. Nothing is live yet.")
        lines.extend(ready)
        lines.append(f"After QA, open {promote} → Run workflow on `main` → "
                      f"enter the variant, choose `promote` and paste `{tag}`.")
    if missing:
        lines.append("No staging confirmation for " + ", ".join(missing) + ". Check the build logs.")
    return "\n".join(lines)


def post_slack(webhook, text):
    data = json.dumps({"text": text, "unfurl_links": False, "unfurl_media": False}).encode()
    req = urllib.request.Request(webhook, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as response:
        if response.read().strip() != b"ok":
            raise RuntimeError("Slack rejected the bundle notification")


def scheduled_reminder(webhook, text, url):
    path = Path("bundle-slack.json")
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    pending = state.setdefault("pending", {})
    if "last_sent" in state and time.time() - state["last_sent"] < REMINDER_INTERVAL:
        if any(Path.cwd().glob("staged-*/manifest.json")):
            pending[url] = os.environ["RELEASE_TAG"]
        print("Skipping Slack reminder within three days of the last post.")
    elif text or pending:
        if pending:
            links = "\n".join(f"• <{run}|{tag}>" for run, tag in pending.items())
            text = f"{text}\n\nEarlier builds staged for QA (downloads in run summaries)\n{links}".strip()
        post_slack(webhook, text)
        state = {"last_sent": time.time()}
    path.write_text(json.dumps(state), encoding="utf-8")


def main():
    repo = f'{os.environ["GITHUB_SERVER_URL"]}/{os.environ["GITHUB_REPOSITORY"]}'
    url = f'{repo}/actions/runs/{os.environ["GITHUB_RUN_ID"]}'

    message = html.escape(os.environ.get("MESSAGE", ""))
    variants = [] if message else json.loads(os.environ["VARIANTS"])

    def render(link):
        if not message and not variants:
            return ""
        body = message or qa_reminder(variants, os.environ["RELEASE_TAG"], repo, link)
        return body + "\n" + link("View workflow", url)

    summary = render(lambda label, href: f"[{label}]({href})") or "Nothing to build."
    print(summary)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as file:
        print(summary.replace("\n", "  \n"), file=file)
    webhook = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook:
        print("::warning::Set SLACK_WEBHOOK_URL to enable bundle notifications")
        return
    text = render(lambda label, href: f"<{href}|{label}>")
    if os.environ["GITHUB_EVENT_NAME"] == "schedule":
        scheduled_reminder(webhook, text, url)
    elif text:
        post_slack(webhook, text)


if __name__ == "__main__":
    main()
