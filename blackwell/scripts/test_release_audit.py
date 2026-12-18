#!/usr/bin/env python3
"""Offline unit tests for scripts/release_audit.py (no GPU, no network).

Every fixture that the auditor must catch is assembled from pieces at run time, so this file itself passes
the audit. test_own_sources_pass_the_audit holds that.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_audit as audit  # noqa: E402

HANDLE = "release-bot"
NOREPLY = "1000+" + HANDLE + "@users.noreply.github.com"
WEBFLOW = ("GitHub", "noreply" + "@github.com")

# Assembled fixtures: each would be a finding if it appeared literally in this file.
HOME_PATH = "/" + "home" + "/someone/models"
MAC_PATH = "/" + "Users" + "/someone/src"
WIN_PATH = "C:" + "\\" + "Users" + "\\" + "someone"
REAL_EMAIL = "someone" + "@" + "mailhost.com"
GPU_UUID = "GPU-" + "0123abcd-4567-89ab-cdef-0123456789ab"
TOKENS = {
    "GitHub token": "gh" + "p_" + "A1" * 18,
    "GitHub fine-grained token": "github" + "_pat_" + "x" * 30,
    "OpenRouter key": "sk-" + "or-v1-" + "0" * 64,
    "Google API key": "AI" + "za" + "B" * 35,
    "Hugging Face token": "hf" + "_" + "C" * 34,
    "AWS access key": "AK" + "IA" + "Z" * 16,
    "private key block": "-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5,
}
PRIVATE_IPS = [".".join(p) for p in (("10", "1", "2", "3"), ("172", "20", "0", "9"), ("192", "168", "1", "20"),
                                      ("100", "100", "7", "1"), ("169", "254", "3", "4"))]
TAILNET = ["rig" + ".tail0000" + ".ts.net", "fd7a:" + "115c:a1e0:ab12:4843:cd96:6258:b240"]


def git(repo: Path, *args: str, author: tuple[str, str] = (HANDLE, NOREPLY),
        committer: tuple[str, str] | None = None) -> None:
    committer = committer or author
    env = dict(os.environ, GIT_AUTHOR_NAME=author[0], GIT_AUTHOR_EMAIL=author[1], GIT_COMMITTER_NAME=committer[0],
               GIT_COMMITTER_EMAIL=committer[1], GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
                   env=env, check=True, capture_output=True)


class AuditCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="release-audit-test-"))
        self.repo = self.tmp / "candidate"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        config = self.tmp / "config"
        config.mkdir()
        patcher = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(config)})
        patcher.start()
        os.environ.pop("RELEASE_AUDIT_DENYLIST", None)
        self.addCleanup(patcher.stop)
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write(self, rel: str, text: str) -> None:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self, message: str = "release", **identity: tuple[str, str]) -> None:
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "--allow-empty", "-m", message, **identity)

    def run_audit(self, *extra: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = audit.main([str(self.repo), *extra])
        return code, out.getvalue(), err.getvalue()

    def findings(self, *extra: str) -> list[dict[str, str]]:
        code, out, _ = self.run_audit("--json", *extra)
        report = json.loads(out)
        self.assertEqual(code, 0 if report["ok"] else 1)
        return report["findings"]

    def categories(self, *extra: str) -> set[str]:
        return {f["category"] for f in self.findings(*extra)}

    def clean_tree(self) -> None:
        self.write("README.md", "# Release\n\nContact: maintainer@example.com, " + NOREPLY + "\n")
        self.write("run.sh", "#!/usr/bin/env bash\nset -euo pipefail\necho ok\n")
        self.write("tool.py", "x = 1\nprint(x)\n")


class CommitTests(AuditCase):
    def test_clean_single_commit_passes(self) -> None:
        self.clean_tree()
        self.commit()
        code, out, _ = self.run_audit("--require-single-commit", "--deny-name", "Nobody Here")
        self.assertEqual(code, 0, out)
        self.assertIn("PASS", out)

    def test_two_commits_fail_only_when_single_commit_required(self) -> None:
        self.clean_tree()
        self.commit()
        self.write("more.md", "more\n")
        self.commit("second")
        self.assertIn("commit-count", self.categories("--require-single-commit"))
        self.assertNotIn("commit-count", self.categories())

    def test_empty_repository_fails_single_commit(self) -> None:
        self.assertIn("commit-count", self.categories("--require-single-commit"))

    def test_real_author_email_fails(self) -> None:
        self.clean_tree()
        self.commit(author=(HANDLE, REAL_EMAIL))
        found = [f for f in self.findings() if f["category"] == "identity"]
        self.assertEqual([f["where"].split()[-1] for f in found], ["author", "committer"])

    def test_noreply_with_other_name_fails(self) -> None:
        self.clean_tree()
        self.commit(author=("Someone Else", NOREPLY))
        self.assertIn("identity", self.categories())

    def test_web_flow_committer_is_allowed_only_as_github(self) -> None:
        self.clean_tree()
        self.commit(author=(HANDLE, NOREPLY), committer=WEBFLOW)
        self.assertNotIn("identity", self.categories())
        self.write("b.md", "b\n")
        self.commit("b", author=(HANDLE, NOREPLY), committer=("Web Flow", WEBFLOW[1]))
        self.assertIn("identity", self.categories())

    def test_extra_identity_needs_both_email_and_name(self) -> None:
        self.clean_tree()
        bot = ("Release Bot", "bot" + "@" + "builds.mailhost.com")
        self.commit(author=bot)
        self.assertIn("identity", self.categories("--allow-email", r"bot@builds\.mailhost\.com"))
        self.assertNotIn("identity", self.categories("--allow-email", r"bot@builds\.mailhost\.com",
                                                     "--allow-name", "Release Bot"))

    def test_commit_message_is_scanned(self) -> None:
        self.clean_tree()
        self.commit("release\n\nReported-by: " + REAL_EMAIL)
        hits = [f for f in self.findings() if f["category"] == "email"]
        self.assertEqual(len(hits), 1)
        self.assertIn("message line 3", hits[0]["where"])

    def test_dirty_worktree_fails(self) -> None:
        self.clean_tree()
        self.commit()
        self.write("tool.py", "x = 2\n")
        self.assertIn("worktree", self.categories())


class ContentTests(AuditCase):
    def audit_text(self, text: str, *extra: str) -> list[dict[str, str]]:
        self.write("notes.md", text + "\n")
        self.commit()
        return self.findings(*extra)

    def test_home_paths(self) -> None:
        found = self.audit_text("\n".join([HOME_PATH, MAC_PATH, WIN_PATH]))
        self.assertEqual([f["category"] for f in found], ["path"] * 3)

    def test_regex_detector_lines_without_a_user_segment_pass(self) -> None:
        self.assertEqual(self.audit_text('PRIVATE = ("/home/", "/Users/", r"/home/[^/]+")'), [])

    def test_explicit_allowlist_exempts_one_line(self) -> None:
        self.write("checks/scan.py", "SAMPLE = " + repr(HOME_PATH) + "  # detector sample\nOTHER = " + repr(HOME_PATH) + "\n")
        self.commit()
        entry = r"path checks/*.py detector\ sample"
        found = self.findings("--allow", entry)
        self.assertEqual([f["where"] for f in found], ["checks/scan.py:2"])
        allow_file = self.tmp / "allow.txt"
        allow_file.write_text("# comment\n" + entry + "\n")
        self.assertEqual(len(self.findings("--allow-file", str(allow_file))), 1)

    def test_allowlist_cannot_exempt_identity_or_syntax(self) -> None:
        self.clean_tree()
        self.commit()
        for category in ("identity", "syntax", "commit-count"):
            code, _, err = self.run_audit("--allow", f"{category} * .")
            self.assertEqual(code, 2, category)
            self.assertIn("cannot be allowlisted", err)

    def test_real_email_fails_and_safe_addresses_pass(self) -> None:
        safe = ["dev@example.org", "x@sub.example.com", "gnu@gnu.org", "git" + "@github.com:org/repo.git",
                "Claude <noreply" + "@anthropic.com>", NOREPLY, "a@b.test", "y = bits@np.array([1, 2])",
                "w@self.weight", "user@localhost"]
        self.assertEqual(self.audit_text("\n".join(safe)), [])
        found = self.audit_text(REAL_EMAIL)
        self.assertEqual([f["category"] for f in found], ["email"])

    def test_extra_safe_email_domain(self) -> None:
        self.assertEqual(self.audit_text(REAL_EMAIL, "--allow-email-domain", "mailhost.com"), [])

    def test_gpu_uuid(self) -> None:
        found = self.audit_text("CUDA_VISIBLE_DEVICES=" + GPU_UUID + ",MIG-" + "deadbeef")
        self.assertEqual([f["category"] for f in found], ["gpu-uuid", "gpu-uuid"])
        self.assertEqual(self.audit_text("CUDA_VISIBLE_DEVICES=GPU-<uuid-of-the-96GB-card>"), [])

    def test_each_token_kind(self) -> None:
        for label, token in TOKENS.items():
            with self.subTest(label=label):
                found = self.audit_text("key = " + token)
                self.assertEqual([(f["category"], f["detail"].split(" ")[0]) for f in found],
                                 [("token", label.split(" ")[0])])
        self.assertEqual(self.audit_text("Tokens look like ghp_..., github_pat_..., sk-or-... and AIza..."), [])

    def test_findings_are_masked(self) -> None:
        self.write("k.txt", TOKENS["OpenRouter key"] + "\n" + REAL_EMAIL + "\n")
        self.commit()
        code, out, _ = self.run_audit()
        self.assertEqual(code, 1)
        self.assertNotIn(TOKENS["OpenRouter key"], out)
        self.assertNotIn(REAL_EMAIL, out)

    def test_private_and_tailscale_addresses(self) -> None:
        found = self.audit_text("\n".join(PRIVATE_IPS + TAILNET))
        self.assertEqual([f["category"] for f in found], ["network"] * (len(PRIVATE_IPS) + len(TAILNET)))

    def test_public_loopback_versions_and_cidr_bases_pass(self) -> None:
        text = "\n".join(["127.0.0.1:8084", "1.1.1.1", "version 12.4.0.1", "172.32.0.1",
                          "ranges " + "10.0" + ".0.0/8, " + "100.64" + ".0.0/10", "999.1.2.3"])
        self.assertEqual(self.audit_text(text), [])
        self.assertEqual([f["category"] for f in self.audit_text("host " + "192.168" + ".1.7/24")], ["network"])

    def test_binary_files_are_scanned_for_secrets(self) -> None:
        (self.repo / "blob.bin").write_bytes(b"\0\1\2" + TOKENS["GitHub token"].encode() + b"\0" + REAL_EMAIL.encode())
        self.commit()
        self.assertEqual([f["category"] for f in self.findings()], ["token"])


class DenylistTests(AuditCase):
    def denylist(self, inside: bool = False) -> Path:
        path = (self.repo if inside else self.tmp) / "deny.txt"
        path.write_text("# private\nname: Pat Example\nbenchmark: Secret Suite\nPlainTerm\n")
        return path

    def test_names_and_benchmarks_from_file_outside_repo(self) -> None:
        self.write("doc.md", "Thanks to pat example.\nScored on secret suite v4.\nplainterm\nPatExampleX\n")
        self.write("results/secret-suite.md", "x\n")
        self.commit()
        found = self.findings("--deny-file", str(self.denylist()))
        self.assertEqual(sorted((f["category"], f["where"]) for f in found), [
            ("benchmark", "doc.md:2"), ("name", "doc.md:1"), ("name", "doc.md:3")])
        self.assertEqual([(f["category"], f["where"]) for f in self.findings("--deny-benchmark", "secret-suite")],
                         [("benchmark", "results/secret-suite.md (file name)")])

    def test_environment_and_default_locations(self) -> None:
        self.write("doc.md", "Pat Example\n")
        self.commit()
        with mock.patch.dict(os.environ, {"RELEASE_AUDIT_DENYLIST": str(self.denylist())}):
            self.assertEqual(self.categories(), {"name"})
        default = Path(os.environ["XDG_CONFIG_HOME"]) / "release-audit" / "denylist.txt"
        default.parent.mkdir(parents=True)
        shutil.copy(self.denylist(), default)
        self.assertEqual(self.categories(), {"name"})

    def test_denylist_inside_candidate_is_refused(self) -> None:
        self.clean_tree()
        self.commit()
        code, _, err = self.run_audit("--deny-file", str(self.denylist(inside=True)))
        self.assertEqual(code, 2)
        self.assertIn("inside the candidate", err)

    def test_missing_denylist_warns_or_refuses(self) -> None:
        self.clean_tree()
        self.commit()
        code, _, err = self.run_audit()
        self.assertEqual(code, 0)
        self.assertIn("no denylist", err)
        code, _, _ = self.run_audit("--require-denylist")
        self.assertEqual(code, 2)

    def test_denylisted_name_in_commit_identity(self) -> None:
        self.clean_tree()
        self.commit(author=("pat-example", "1+pat-example@users.noreply.github.com"))
        self.assertEqual(self.categories("--deny-name", "pat-example"), {"name"})


class SyntaxTests(AuditCase):
    def test_bad_shell_and_python_fail(self) -> None:
        self.write("bad.sh", "if then fi\n")
        self.write("bad.py", "def broken(:\n    pass\n")
        self.write("good.sh", "echo fine\n")
        self.commit()
        found = sorted((f["category"], f["where"]) for f in self.findings())
        self.assertEqual(found, [("syntax", "bad.py"), ("syntax", "bad.sh")])
        self.assertFalse(any(self.repo.rglob("*.pyc")), "py_compile must not write into the candidate")

    def test_not_a_repository_is_a_usage_error(self) -> None:
        other = self.tmp / "plain"
        other.mkdir()
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(audit.main([str(other)]), 2)


class SelfAuditTest(AuditCase):
    def test_own_sources_pass_the_audit(self) -> None:
        for name in ("release_audit.py", "test_release_audit.py"):
            shutil.copy(HERE / name, self.repo / name)
        doc = HERE.parent / "docs" / "blackwell-v1.0.md"
        if doc.is_file():
            (self.repo / "docs").mkdir()
            shutil.copy(doc, self.repo / "docs" / doc.name)
        self.commit()
        code, out, _ = self.run_audit("--require-single-commit")
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
