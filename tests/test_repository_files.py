"""The files around the code: links, licence, CI trigger, security policy."""

import re
from pathlib import Path

import pytest
import yaml

from lofop.version import __version__

ROOT = Path(__file__).resolve().parent.parent
DOCS = sorted([*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md"), *ROOT.glob("cpp/*.md"),
               *ROOT.glob("benchmarks/*.md"), *ROOT.glob(".github/*.md")])


def prose(path):
    """The text of a Markdown file without its code blocks."""
    return re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)


def anchors(path):
    """GitHub's link targets for the headings of a Markdown file."""
    titles = re.findall(r"^#+ (.+)$", prose(path), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-") for title in titles}


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_local_links_lead_somewhere(path):
    broken = []
    for link in re.findall(r"\]\(([^)\s]+)\)", prose(path)):
        if re.match(r"[a-z]+:", link):
            continue  # another site; not checked offline
        name, _, anchor = link.partition("#")
        target = path.parent / name if name else path
        if not target.exists() or (
                anchor and target.suffix == ".md" and anchor not in anchors(target)):
            broken.append(link)
    assert broken == []


def test_project_links_name_the_default_branch():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.findall(r"/blob/([^/]+)/(\S+)\"", text) == [("tedo", "MANUAL.md")]
    assert (ROOT / "MANUAL.md").is_file()


def test_ci_checks_every_pull_request():
    """Audit A34: the trigger named a branch that does not exist, so no request was tested."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    triggers = workflow[True]  # YAML reads the key ``on`` as true
    assert "pull_request" in triggers and triggers["pull_request"] is None
    assert "tedo" in triggers["push"]["branches"]


def test_the_licence_is_the_complete_standard_text():
    """GitHub and licence scanners recognise only the whole text."""
    lines = (ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 201 and lines[0].strip() == "Apache License"
    assert "   END OF TERMS AND CONDITIONS" in lines
    assert "   APPENDIX: How to apply the Apache License to your work." in lines
    assert "   Copyright 2026 LOFOP Contributors" in lines


def test_the_security_policy_covers_the_current_major_version():
    text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"`{__version__.split('.')[0]}.x`" in text and "pre-1.0" not in text


def test_workflows_run_only_pinned_actions():
    # A tag can be moved to other code; a commit cannot.
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        for job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].values():
            for step in job["steps"]:
                if "uses" in step:
                    assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]
                    if step["uses"].startswith("actions/checkout@"):
                        assert step["with"]["persist-credentials"] is False


def test_a_release_waits_for_the_tests():
    path = ROOT / ".github/workflows/release.yml"
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    assert set(jobs["publish"]["needs"]) == {"test", "build"}
    assert any("pytest" in step.get("run", "") for step in jobs["test"]["steps"])


def test_arch_package_files_agree_and_verify_their_source():
    build = (ROOT / "packaging/aur/PKGBUILD").read_text(encoding="utf-8")
    info = (ROOT / "packaging/aur/.SRCINFO").read_text(encoding="utf-8")
    version = re.search(r"(?m)^pkgver=(\S+)", build).group(1)
    checksum = re.search(r"sha256sums=\('([0-9a-f]{64})'\)", build).group(1)
    assert f"pkgver = {version}\n" in info and f"lofop-{version}.tar.gz" in info
    assert f"sha256sums = {checksum}\n" in info
