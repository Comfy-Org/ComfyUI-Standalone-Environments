import html
import json
import os
import urllib.request


def main():
    message = os.environ["MESSAGE"]
    print(message)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        print(message, file=summary)
    webhook = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook:
        print("::warning::Set SLACK_WEBHOOK_URL to enable bundle notifications")
        return
    repo = f'{os.environ["GITHUB_SERVER_URL"]}/{os.environ["GITHUB_REPOSITORY"]}'
    url = f'{repo}/actions/runs/{os.environ["GITHUB_RUN_ID"]}'
    data = json.dumps({"text": f"{html.escape(message)} <{url}|View workflow>"}).encode()
    req = urllib.request.Request(webhook, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as response:
        if response.read().strip() != b"ok":
            raise RuntimeError("Slack rejected the bundle notification")


if __name__ == "__main__":
    main()
