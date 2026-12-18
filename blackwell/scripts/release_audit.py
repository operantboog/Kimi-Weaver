#!/usr/bin/env python3
"""Pre-publish privacy and hygiene audit for a release-candidate git repository.

The audit reads a candidate repository and exits 1 if it finds anything that should not be published:

* commit-count  more than one commit (only with --require-single-commit)
* identity      a commit author or committer outside the allowed noreply identities
* worktree      tracked files that differ from HEAD, so the scan would not match what gets pushed
* email         a real email address (noreply, example, test and licence domains are allowed)
* path          a home-directory path: /home/<user>, /Users/<user> or C:\\Users\\<user>
* gpu-uuid      a GPU-<hex> or MIG-<hex> device UUID
* token         an API key or token (GitHub, OpenRouter, Google, Anthropic, OpenAI, Hugging Face,
                AWS, Slack) or a private key block
* network       a private, link-local or Tailscale (100.64.0.0/10, fd7a:115c:a1e0::/48, *.ts.net) address
* name          a personal name from the denylist
* benchmark     a private benchmark name from the denylist
* syntax        a tracked .sh file that fails `bash -n` or a tracked .py file that fails py_compile

Commit messages, author and committer headers, tracked file paths and tracked file contents are scanned.
With --require-single-commit the one commit's tree is the whole history. Without it, older commits are
not content-scanned, and a warning says so.

Personal names and benchmark names are never stored in the repository. They come from denylist files
outside the candidate (--deny-file, RELEASE_AUDIT_DENYLIST, or ${XDG_CONFIG_HOME:-~/.config}/release-audit/
denylist.txt) or from --deny-name / --deny-benchmark. A denylist file inside the candidate is refused.
Denylist format: one term per line, '#' starts a comment, an optional 'name:' or 'benchmark:' prefix sets
the reported category (default 'name'). Terms match case-insensitively on alphanumeric boundaries.

An explicit allowlist (--allow-file, or --allow) exempts single lines, for example a regex detector line
in a checker that names the pattern it looks for. Each entry is '<category> <path-glob> <line-regex>'.
The category may be '*'. Paths are repository-relative. Entries never exempt identity or syntax checks.

Findings print with the matched text masked so that a CI log does not republish what it found.
Exit status: 0 clean, 1 findings, 2 usage or environment error.
"""
from __future__ import annotations

import argparse
import fnmatch
import ipaddress
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

CATEGORIES = ("commit-count", "identity", "worktree", "email", "path", "gpu-uuid", "token", "network",
              "name", "benchmark", "syntax")
ALLOWABLE = ("email", "path", "gpu-uuid", "token", "network", "name", "benchmark")

# Identities that may author or commit. A GitHub noreply address must carry the account's own handle as
# the name; GitHub's web-flow committer must be named "GitHub".
NOREPLY_RE = re.compile(r"^(?:\d+\+)?([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))@users\.noreply\.github\.com$", re.I)
WEBFLOW_EMAIL = "noreply@github.com"
WEBFLOW_NAME = "GitHub"

EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9][A-Za-z0-9._%+-]*)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})"
    r"(?![A-Za-z0-9-])")
SAFE_EMAIL_DOMAINS = ("example.com", "example.org", "example.net", "example", "test", "invalid",
                      "localhost", "gnu.org", "fsf.org", "apache.org", "opensource.org", "mozilla.org",
                      "creativecommons.org", "spdx.org", "kernel.org")
SAFE_EMAIL_ADDRESSES = ("git@github.com", "git@gitlab.com", "git@bitbucket.org")
# An address counts only when its last label is a country code or a common generic TLD, so that code such as
# Python's matrix product (x@np.array, w@self.weight) is not read as mail.
MAIL_TLDS = frozenset("com org net edu gov mil int io dev ai app co me info biz xyz cloud tech email mail online site "
                      "page pro name us uk de fr jp cn in ca au eu".split())

HOME_RE = re.compile(r"(?<![A-Za-z0-9_.-])/(?:home|Users)/[A-Za-z0-9._-]+|\b[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9._-]+")
GPU_UUID_RE = re.compile(r"\b(?:GPU|MIG)-[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f-]*)?(?![0-9A-Za-z_])")
TOKEN_RES = (
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}")),
    ("GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("OpenRouter key", re.compile(r"\bsk-or-[A-Za-z0-9-]{20,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("private key block", re.compile(r"-{5}BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-{5}")),
)
IPV4_RE = re.compile(r"(?<![0-9.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?!\.?[0-9])")
PRIVATE_NETS = tuple(ipaddress.ip_network(n) for n in
                     ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16"))
TAILNET_RE = re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.ts\.net\b|\bfd7a:115c:a1e0(?::{1,2}[0-9A-Fa-f]{1,4})+", re.I)
CIDR_SUFFIX_RE = re.compile(r"/(\d{1,2})(?![0-9])")



def default_denylist() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "release-audit" / "denylist.txt"


class UsageError(Exception):
    pass


@dataclass(frozen=True)
class Finding:
    category: str
    where: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.category}] {self.where}: {self.detail}"


@dataclass(frozen=True)
class AllowEntry:
    category: str
    path_glob: str
    line_re: re.Pattern[str]

    def covers(self, category: str, path: str, line: str) -> bool:
        return ((self.category == "*" or self.category == category) and fnmatch.fnmatchcase(path, self.path_glob)
                and self.line_re.search(line) is not None)


def mask(text: str) -> str:
    """Show only enough of a match to find it again, never the whole value."""
    text = text.strip()
    if len(text) <= 4:
        return "*" * len(text)
    return f"{text[:3]}...({len(text)} chars)"


def git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", LC_ALL="C")
    result = subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=off", *args],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                            check=False)
    if result.returncode != 0:
        raise UsageError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


class Denylist:
    def __init__(self) -> None:
        self.terms: dict[str, str] = {}
        self._re: re.Pattern[str] | None = None

    def add(self, term: str, category: str) -> None:
        term = term.strip()
        if len(term) < 2:
            return
        self.terms.setdefault(term.lower(), category)
        self._re = None

    def load(self, path: Path) -> None:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            category = "name"
            head, sep, rest = line.partition(":")
            if sep and head.strip().lower() in ("name", "benchmark"):
                category, line = head.strip().lower(), rest.strip()
            self.add(line, category)

    def scan(self, text: str) -> list[tuple[str, str]]:
        if not self.terms:
            return []
        if self._re is None:
            alternation = "|".join(re.escape(t) for t in sorted(self.terms, key=len, reverse=True))
            self._re = re.compile(rf"(?<![A-Za-z0-9])(?:{alternation})(?![A-Za-z0-9])", re.I)
        return [(self.terms[m.group(0).lower()], m.group(0)) for m in self._re.finditer(text)]


def email_is_safe(local: str, domain: str, extra_domains: tuple[str, ...]) -> bool:
    local_l, domain_l = local.lower(), domain.lower()
    if "noreply" in local_l or "no-reply" in local_l or "noreply" in domain_l:
        return True
    if f"{local_l}@{domain_l}" in SAFE_EMAIL_ADDRESSES:
        return True
    return any(domain_l == d or domain_l.endswith("." + d) for d in SAFE_EMAIL_DOMAINS + extra_domains)


def is_network_base(address: ipaddress.IPv4Address, text: str, end: int) -> bool:
    """A range written in CIDR notation with zero host bits, such as a 10/8 base, names no host."""
    suffix = CIDR_SUFFIX_RE.match(text, end)
    if not suffix or int(suffix.group(1)) > 32:
        return False
    network = ipaddress.ip_network(f"{address}/{suffix.group(1)}", strict=False)
    return network.network_address == address


def scan_text(text: str, denylist: Denylist, extra_domains: tuple[str, ...], *, binary: bool = False
              ) -> list[tuple[str, str]]:
    """Return (category, masked detail) pairs for one line of text."""
    hits: list[tuple[str, str]] = []
    for m in HOME_RE.finditer(text):
        hits.append(("path", f"home-directory path {mask(m.group(0))}"))
    for m in GPU_UUID_RE.finditer(text):
        hits.append(("gpu-uuid", f"GPU UUID {mask(m.group(0))}"))
    for label, regex in TOKEN_RES:
        for m in regex.finditer(text):
            hits.append(("token", f"{label} {mask(m.group(0))}"))
    for category, term in denylist.scan(text):
        hits.append((category, f"denylisted {category} {mask(term)}"))
    if binary:
        return hits
    for m in EMAIL_RE.finditer(text):
        tld = m.group(2).rsplit(".", 1)[-1].lower()
        if not (len(tld) == 2 or tld in MAIL_TLDS) or text[m.end():m.end() + 1] in ("(", "["):
            continue
        if not email_is_safe(m.group(1), m.group(2), extra_domains):
            hits.append(("email", f"email address {mask(m.group(0))}"))
    for m in IPV4_RE.finditer(text):
        octets = [int(g) for g in m.groups()]
        if max(octets) > 255:
            continue
        address = ipaddress.ip_address(".".join(map(str, octets)))
        if is_network_base(address, text, m.end()):
            continue
        if any(address in net for net in PRIVATE_NETS):
            hits.append(("network", f"private address {mask(m.group(0))}"))
    for m in TAILNET_RE.finditer(text):
        hits.append(("network", f"Tailscale name or address {mask(m.group(0))}"))
    return hits


def check_commits(repo: Path, args: argparse.Namespace, denylist: Denylist, extra_domains: tuple[str, ...]
                  ) -> list[Finding]:
    findings: list[Finding] = []
    has_head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", "HEAD"],
                              capture_output=True, check=False).returncode == 0
    count = int(git(repo, "rev-list", "--all", "--count").strip() or 0) if has_head else 0
    if args.require_single_commit and count != 1:
        findings.append(Finding("commit-count", "history", f"expected exactly 1 commit on all refs, found {count}"))
    elif not args.require_single_commit and count > 1:
        print(f"release-audit: warning: {count} commits; only HEAD's tree and every commit's metadata are scanned",
              file=sys.stderr)
    if not has_head:
        return findings
    allowed_email = [re.compile(p) for p in args.allow_email]
    allowed_name = [re.compile(p) for p in args.allow_name]
    log = git(repo, "log", "--all", "--format=%H%x00%an%x00%ae%x00%cn%x00%ce%x00%B%x1e")
    for record in log.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, *fields = record.split("\x00")
        if len(fields) != 5:
            raise UsageError(f"unexpected git log record for {sha[:12]}")
        an, ae, cn, ce, body = fields
        short = sha[:12]
        for role, name, email in (("author", an, ae), ("committer", cn, ce)):
            problem = identity_problem(name, email, allowed_email, allowed_name)
            if problem:
                findings.append(Finding("identity", f"commit {short} {role}", f"{problem}: {mask(name)} <{mask(email)}>"))
            for category, detail in scan_text(f"{name} <{email}>", denylist, extra_domains):
                if category in ("name", "benchmark", "token", "path"):
                    findings.append(Finding(category, f"commit {short} {role}", detail))
        for lineno, line in enumerate(body.splitlines(), 1):
            for category, detail in scan_text(line, denylist, extra_domains):
                findings.append(Finding(category, f"commit {short} message line {lineno}", detail))
    return findings


def identity_problem(name: str, email: str, allowed_email: list[re.Pattern[str]],
                     allowed_name: list[re.Pattern[str]]) -> str | None:
    noreply = NOREPLY_RE.match(email)
    if noreply:
        if name.lower() == noreply.group(1).lower() or any(r.fullmatch(name) for r in allowed_name):
            return None
        return "name is not the noreply address's account handle"
    if email.lower() == WEBFLOW_EMAIL:
        return None if name == WEBFLOW_NAME else "GitHub web-flow address with a name other than 'GitHub'"
    if any(r.fullmatch(email) for r in allowed_email):
        return None if any(r.fullmatch(name) for r in allowed_name) else "name not matched by --allow-name"
    return "email is not an allowed noreply address"


def check_files(repo: Path, denylist: Denylist, allow: list[AllowEntry], extra_domains: tuple[str, ...]
                ) -> tuple[list[Finding], int]:
    findings: list[Finding] = []
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no").strip()
    if dirty:
        findings.append(Finding("worktree", "status", f"{len(dirty.splitlines())} tracked file(s) differ from HEAD"))
    files = [f for f in git(repo, "ls-files", "-z").split("\0") if f]
    for rel in files:
        for category, detail in scan_text(rel, denylist, extra_domains):
            if not any(a.covers(category, rel, rel) for a in allow):
                findings.append(Finding(category, f"{rel} (file name)", detail))
        path = repo / rel
        if path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        binary = b"\0" in data[:8192]
        text = data.decode("latin-1") if binary else data.decode("utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for category, detail in scan_text(line, denylist, extra_domains, binary=binary):
                if not any(a.covers(category, rel, line) for a in allow):
                    findings.append(Finding(category, f"{rel}:{lineno}", detail))
        if not binary:
            findings.extend(check_syntax(path, rel))
    return findings, len(files)


def check_syntax(path: Path, rel: str) -> list[Finding]:
    if rel.endswith(".sh"):
        try:
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, timeout=60,
                                    check=False)
        except subprocess.TimeoutExpired:
            return [Finding("syntax", rel, "bash -n timed out")]
        if result.returncode != 0:
            first = (result.stderr.strip().splitlines() or ["bash -n failed"])[0]
            return [Finding("syntax", rel, "bash -n: " + first.replace(str(path), rel))]
    elif rel.endswith(".py"):
        with tempfile.TemporaryDirectory(prefix="release-audit-") as tmp:
            try:
                py_compile.compile(str(path), cfile=str(Path(tmp) / "c.pyc"), dfile=rel, doraise=True)
            except py_compile.PyCompileError as exc:
                last = (str(exc.msg).strip().splitlines() or ["py_compile failed"])[-1]
                return [Finding("syntax", rel, "py_compile: " + last)]
    return []


def parse_allow(entry: str, source: str) -> AllowEntry:
    parts = entry.split(None, 2)
    if len(parts) != 3:
        raise UsageError(f"{source}: allowlist entry needs '<category> <path-glob> <line-regex>': {entry!r}")
    category, glob, regex = parts
    if category != "*" and category not in ALLOWABLE:
        raise UsageError(f"{source}: category {category!r} cannot be allowlisted (choose from {', '.join(ALLOWABLE)} or *)")
    try:
        return AllowEntry(category, glob, re.compile(regex))
    except re.error as exc:
        raise UsageError(f"{source}: bad line regex {regex!r}: {exc}") from exc


def outside_repo(path: Path, repo: Path) -> bool:
    try:
        path.resolve().relative_to(repo.resolve())
    except ValueError:
        return True
    return False


def build_denylist(args: argparse.Namespace, repo: Path) -> Denylist:
    denylist = Denylist()
    files = [Path(p) for p in args.deny_file]
    env = os.environ.get("RELEASE_AUDIT_DENYLIST", "")
    files += [Path(p) for p in env.split(os.pathsep) if p]
    if not files and default_denylist().is_file():
        files.append(default_denylist())
    for path in files:
        path = path.expanduser()
        if not path.is_file():
            raise UsageError(f"denylist file not found: {path}")
        if not outside_repo(path, repo):
            raise UsageError("a denylist file is inside the candidate repository; keep it outside every repository")
        denylist.load(path)
    for term in args.deny_name:
        denylist.add(term, "name")
    for term in args.deny_benchmark:
        denylist.add(term, "benchmark")
    return denylist


def build_allowlist(args: argparse.Namespace) -> list[AllowEntry]:
    entries = [parse_allow(e, "--allow") for e in args.allow]
    for name in args.allow_file:
        path = Path(name).expanduser()
        if not path.is_file():
            raise UsageError(f"allowlist file not found: {path}")
        for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if line and not line.startswith("#"):
                entries.append(parse_allow(line, f"{path.name}:{lineno}"))
    return entries


def audit(repo: Path, args: argparse.Namespace) -> tuple[list[Finding], dict[str, int]]:
    if not repo.is_dir():
        raise UsageError(f"not a directory: {repo}")
    top = Path(git(repo, "rev-parse", "--show-toplevel").strip())
    if top.resolve() != repo.resolve():
        raise UsageError("the path must be the top of a git working tree")
    denylist = build_denylist(args, repo)
    if not denylist.terms:
        if args.require_denylist:
            raise UsageError("no denylist terms loaded (--require-denylist)")
        print("release-audit: warning: no denylist loaded; personal and benchmark names are not checked",
              file=sys.stderr)
    allow = build_allowlist(args)
    extra_domains = tuple(d.lower().lstrip("@") for d in args.allow_email_domain)
    findings = check_commits(repo, args, denylist, extra_domains)
    file_findings, n_files = check_files(repo, denylist, allow, extra_domains)
    findings += file_findings
    stats = {"tracked_files": n_files, "denylist_terms": len(denylist.terms), "allow_entries": len(allow)}
    return findings, stats


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo", type=Path, help="top directory of the candidate git repository")
    p.add_argument("--require-single-commit", action="store_true", help="fail unless all refs hold exactly one commit")
    p.add_argument("--deny-file", action="append", default=[], help="denylist file outside the candidate (repeatable)")
    p.add_argument("--deny-name", action="append", default=[], help="personal name to refuse (repeatable)")
    p.add_argument("--deny-benchmark", action="append", default=[], help="private benchmark name to refuse (repeatable)")
    p.add_argument("--require-denylist", action="store_true", help="exit 2 when no denylist term is loaded")
    p.add_argument("--allow", action="append", default=[], help="'<category> <path-glob> <line-regex>' (repeatable)")
    p.add_argument("--allow-file", action="append", default=[], help="file of allowlist entries (repeatable)")
    p.add_argument("--allow-email", action="append", default=[], help="extra allowed commit email regex (repeatable)")
    p.add_argument("--allow-name", action="append", default=[], help="extra allowed commit name regex (repeatable)")
    p.add_argument("--allow-email-domain", action="append", default=[], help="extra safe email domain in content")
    p.add_argument("--json", action="store_true", help="print findings as JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        findings, stats = audit(args.repo, args)
    except (UsageError, OSError, re.error) as exc:
        print(f"release-audit: error: {exc}", file=sys.stderr)
        return 2
    counts = {c: sum(1 for f in findings if f.category == c) for c in CATEGORIES}
    if args.json:
        print(json.dumps({"ok": not findings, "stats": stats, "counts": {k: v for k, v in counts.items() if v},
                          "findings": [asdict(f) for f in findings]}, indent=2))
    else:
        for finding in findings:
            print(finding)
        summary = ", ".join(f"{c} {n}" for c, n in counts.items() if n)
        verdict = f"FAIL: {len(findings)} finding(s) ({summary})" if findings else "PASS"
        print(f"release-audit: {verdict}; {stats['tracked_files']} tracked files, "
              f"{stats['denylist_terms']} denylist terms, {stats['allow_entries']} allowlist entries")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
