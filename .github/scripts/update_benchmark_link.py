"""Update the README from the current run's paginated GitHub Actions jobs."""

import json
import os
import re
import sys
from pathlib import Path


def update(readme: str, repo_url: str, pages: list[dict]) -> str:
    # A retry of just this updater can have a later attempt than the report.
    reports = [
        job for page in pages for job in page["jobs"]
        if job["name"] == "Combine benchmark results" and job["conclusion"] == "success"
    ]
    if not reports:
        raise ValueError("No successful combined benchmark report found")
    report = max(reports, key=lambda job: job["run_attempt"])
    run, attempt = report["run_id"], report["run_attempt"]
    url = f"{repo_url}/actions/runs/{run}/attempts/{attempt}#summary-{report['id']}"

    label = "[latest CI benchmark report]: "
    links = list(re.finditer(r"^" + re.escape(label) + r"(\S+)$", readme, re.MULTILINE))
    if len(links) != 1:
        raise ValueError("Expected exactly one CI benchmark link in README.md")
    link = links[0]
    previous = re.fullmatch(
        re.escape(repo_url) + r"/actions/runs/(\d+)/attempts/(\d+)#summary-\d+", link[1]
    )
    if previous and tuple(map(int, previous.groups())) > (run, attempt):
        return readme  # An older run finished after a newer report was published.
    return readme[:link.start(1)] + url + readme[link.end(1):]


if __name__ == "__main__":
    path = Path("README.md")
    repo = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
    original = path.read_text(encoding="utf-8")
    updated = update(original, repo, json.load(sys.stdin))
    if updated != original:
        path.write_text(updated, encoding="utf-8")
