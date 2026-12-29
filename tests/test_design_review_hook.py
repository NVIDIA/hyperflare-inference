# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise personal agent design-review attestation enforcement through Git commits."""

import hashlib
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = "docs/design-review.md"
ATTESTATION_SUFFIX = (
    ", the agent performing this commit, attest that all project design "
    "guidelines have been personally reviewed by me, and this commit audited "
    "for compliance at the most recent version just prior to committing."
)


def git(repo, *args, check=True, env=None):
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
        env=run_env,
    )


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "config", "user.name", "Hook Tester")
    git(tmp_path, "config", "user.email", "hook-test@example.com")
    git(tmp_path, "config", "commit.gpgsign", "false")
    git(tmp_path, "config", "core.hooksPath", str(ROOT / ".githooks"))
    path = tmp_path / DOCUMENT
    path.parent.mkdir()
    path.write_bytes((ROOT / DOCUMENT).read_bytes())
    git(tmp_path, "add", DOCUMENT)
    return tmp_path


def digests(repo):
    document = subprocess.check_output(["git", "-C", str(repo), "show", f":{DOCUMENT}"])
    checklist_digest = hashlib.sha256(document).hexdigest()[:4]
    tree_digest = git(repo, "write-tree").stdout.strip()[:4]
    return checklist_digest, tree_digest


def attestation_trailer(agent_name="Antigravity (Gemini 4 Neon)"):
    return f"Audit-Attestation: I, {agent_name}{ATTESTATION_SUFFIX}"


def acknowledgment(repo, identity="agent: Antigravity (Gemini 4 Neon)"):
    checklist_digest, tree_digest = digests(repo)
    return (
        f"Design-Signed-Off-By: {identity}; "
        f"design-review={checklist_digest}; tree={tree_digest}"
    )


def build_message(
    repo,
    *,
    subject="Enforce personal agent design-review attestation",
    why="Commit attestation must verify that the committing agent audited the diff.",
    what="Added staged-tree binding, agent-only identity checks, and Audit-Attestation trailer.",
    claimed="Expected result: pre-filled trailers and spoofed identities are rejected at commit time.",
    evidence="Verified with pytest tests/test_design_review_hook.py on isolated Git repositories.",
    attestation=None,
    omit_attestation=False,
    trailer=None,
    reverse_trailer_order=False,
    extra_trailers=(),
):
    att = attestation_trailer() if attestation is None else attestation
    sign = acknowledgment(repo) if trailer is None else trailer

    trailer_lines = []
    if reverse_trailer_order:
        trailer_lines.append(sign)
        if not omit_attestation:
            trailer_lines.append(att)
    else:
        if not omit_attestation:
            trailer_lines.append(att)
        trailer_lines.append(sign)
    trailer_lines.extend(extra_trailers)

    sections = [
        subject,
        "",
        "Why:",
        why,
        "",
        "What changed:",
        what,
        "",
        "Claimed benefit:",
        claimed,
        "",
        "Evidence and limitations:",
        evidence,
        "",
        "\n".join(trailer_lines),
    ]
    return "\n".join(sections)


def assert_rejected(repo, message, expected_fragment=None):
    checklist_digest, tree_digest = digests(repo)
    result = git(repo, "commit", "--quiet", "-m", message, check=False)
    assert result.returncode != 0
    assert "Design review:" in result.stderr
    assert f"Read {DOCUMENT}" in result.stderr
    assert "fraud" in result.stderr.lower()
    assert f"design-review={checklist_digest}" not in result.stderr
    assert f"tree={tree_digest}" not in result.stderr
    if expected_fragment:
        assert expected_fragment in result.stderr
    assert git(repo, "rev-parse", "--verify", "HEAD", check=False).returncode != 0


def test_valid_commit_preserves_message_and_dco_trailer(repo):
    message = build_message(
        repo,
        extra_trailers=("Signed-off-by: Hook Tester <hook-test@example.com>",),
    )
    git(repo, "commit", "--quiet", "-m", message)
    assert git(repo, "log", "-1", "--format=%B").stdout.rstrip() == message


@pytest.mark.parametrize(
    "trailer_value",
    [
        "",
        "Antigravity (Gemini 4 Neon)",
        "Antigravity (Gemini 4 Neon); design-review=1234",
        "Antigravity (Gemini 4 Neon); design-review=1234; tree=abcd",
        "human: Hook Tester; design-review=1234; tree=abcd",
        "Hook Tester <hook-test@example.com>; design-review=1234; tree=abcd",
        "Alice Example <alice>; design-review=1234; tree=abcd",
        "Alice Example (Antigravity); design-review=1234; tree=abcd",
        "agent: Antigravity; design-review=1234; tree=abcd",
        "agent: Antigravity (Gemini 4 Neon); design-review=1234",
        "agent: Antigravity (Gemini 4 Neon); design-review=xyz!; tree=abcd",
        "agent: Antigravity (Gemini 4 Neon); design-review=1234; tree=ABCD",
        "agent: Antigravity (Gemini 4 Neon); design-review=12345; tree=abcd",
        "agent: Antigravity (Gemini 4 Neon); core-design=1234; tree=abcd",
    ],
)
def test_malformed_or_non_agent_trailer_is_rejected(repo, trailer_value):
    message = build_message(repo, trailer=f"Design-Signed-Off-By: {trailer_value}")
    assert_rejected(repo, message)


@pytest.mark.parametrize(
    "bad_identity",
    [
        "Alice Example (Antigravity)",
        "Antigravity (Gemini)",
        "Claude Code (Claude)",
        "Codex (GPT)",
        "Antigravity (Claude Code)",
        "Claude Code (Claude Opus 4.6 for Alice Example)",
        "Antigravity for Hook Tester (Gemini 4 Neon)",
        "Antigravity (Gemini 4 Neon approved by human)",
        "Hook Tester (Gemini 4 Neon)",
        "Antigravity (Gemini 4 Neon Hook Tester)",
        "hook-test (Gemini 4 Neon)",
        "Antigravity <alice> (Gemini 4 Neon)",
    ],
)
def test_spoofed_vague_or_human_identity_is_rejected(repo, bad_identity):
    message = build_message(
        repo,
        attestation=attestation_trailer(bad_identity),
        trailer=acknowledgment(repo, identity=f"agent: {bad_identity}"),
    )
    assert_rejected(repo, message)


def test_mismatched_or_reordered_attestation_trailer_is_rejected(repo):
    mismatched = build_message(
        repo,
        attestation=attestation_trailer("Claude Code (Claude Opus 4.6)"),
    )
    assert_rejected(repo, mismatched, "Audit-Attestation")

    reordered = build_message(repo, reverse_trailer_order=True)
    assert_rejected(repo, reordered, "must precede")

    omitted = build_message(repo, omit_attestation=True)
    assert_rejected(repo, omitted, "Audit-Attestation")

    altered = build_message(
        repo,
        attestation="Audit-Attestation: parent agent reviewed this commit.",
    )
    assert_rejected(repo, altered, "Audit-Attestation")


def test_absent_sign_off_trailer_is_rejected(repo):
    message = build_message(
        repo,
        trailer="Signed-off-by: Hook Tester <hook-test@example.com>",
    )
    assert_rejected(repo, message)


def test_editor_comments_and_verbose_diff_after_trailers_are_ignored(repo):
    git(repo, "config", "core.commentChar", "#")
    message = build_message(repo)
    path = repo / "message.txt"
    path.write_text(message + "\n\n# Editor status comments.\n# On branch main\n")
    git(repo, "commit", "--quiet", "--cleanup=strip", "-F", str(path))
    assert git(repo, "log", "-1", "--format=%B").stdout.rstrip() == message

    (repo / "notes.md").write_text("Verbose diff check.\n")
    git(repo, "add", "notes.md")
    message_v = build_message(repo)
    path.write_text(
        message_v
        + "\n# ------------------------ >8 ------------------------\n"
        + "# Do not modify or remove the line above.\n"
        + "diff --git a/notes.md b/notes.md\n"
    )
    git(
        repo,
        "commit",
        "--quiet",
        "--cleanup=scissors",
        "--edit",
        "-F",
        str(path),
        env={"GIT_EDITOR": "true"},
    )
    assert git(repo, "log", "-1", "--format=%B").stdout.rstrip() == message_v


def test_body_occurrence_is_not_an_acknowledgment(repo):
    message = build_message(repo) + "\n\nAdditional trailing body text."
    assert_rejected(repo, message)


def test_duplicate_trailers_are_rejected(repo):
    message = build_message(repo, extra_trailers=(acknowledgment(repo),))
    assert_rejected(repo, message)

    dup_att = build_message(repo, extra_trailers=(attestation_trailer(),))
    assert_rejected(repo, dup_att, "Audit-Attestation")


def test_changed_staged_checklist_rejects_prior_acknowledgment(repo):
    prior = acknowledgment(repo)
    path = repo / DOCUMENT
    path.write_bytes(path.read_bytes() + b"\nReview cache boundary transitions.\n")
    git(repo, "add", DOCUMENT)
    assert acknowledgment(repo) != prior
    assert_rejected(repo, build_message(repo, trailer=prior), "staged checklist")
    git(repo, "commit", "--quiet", "-m", build_message(repo))


def test_changed_staged_files_reject_prior_tree_digest(repo):
    prior = acknowledgment(repo)
    (repo / "notes.md").write_text("Documentation note.\n")
    git(repo, "add", "notes.md")
    assert acknowledgment(repo) != prior
    assert_rejected(repo, build_message(repo, trailer=prior), "staged tree digest")
    git(repo, "commit", "--quiet", "-m", build_message(repo))


def test_unstaged_checklist_changes_do_not_change_required_digest(repo):
    staged = (repo / DOCUMENT).read_bytes()
    message = build_message(repo)
    (repo / DOCUMENT).write_bytes(staged + b"\nUnstaged checklist changes.\n")
    git(repo, "commit", "--quiet", "-m", message)
    committed = subprocess.check_output(["git", "-C", str(repo), "show", f"HEAD:{DOCUMENT}"])
    assert committed == staged
    assert git(repo, "status", "--porcelain").stdout == f" M {DOCUMENT}\n"


def test_missing_staged_document_is_rejected(repo):
    trailer = acknowledgment(repo)
    git(repo, "rm", "--cached", DOCUMENT)
    (repo / "change.txt").write_text("A staged change.\n")
    git(repo, "add", "change.txt")
    result = git(repo, "commit", "--quiet", "-m", build_message(repo, trailer=trailer), check=False)
    assert result.returncode != 0
    assert f"cannot read the staged {DOCUMENT}" in result.stderr
    assert git(repo, "rev-parse", "--verify", "HEAD", check=False).returncode != 0


def test_missing_or_out_of_order_four_part_sections_are_rejected(repo):
    missing_why = build_message(repo).replace("Why:\n", "Background:\n", 1)
    assert_rejected(repo, missing_why, "ordered four-part sections")

    empty_why = build_message(repo, why="")
    assert_rejected(repo, empty_why, "must not be empty")

    swapped = (
        "Swap sections\n\n"
        "What changed:\nEdited docs.\n\n"
        "Why:\nNeeded change.\n\n"
        "Claimed benefit:\nClearer rules.\n\n"
        "Evidence and limitations:\nVerified via pytest.\n\n"
        f"{attestation_trailer()}\n{acknowledgment(repo)}"
    )
    assert_rejected(repo, swapped, "ordered four-part sections")


def test_linked_worktree_uses_shared_hook_configuration(repo, tmp_path):
    git(repo, "commit", "--quiet", "-m", build_message(repo))
    worktree = tmp_path / "linked"
    git(repo, "worktree", "add", "--quiet", "-b", "linked", str(worktree))
    (worktree / "change.md").write_text("A staged worktree documentation change.\n")
    git(worktree, "add", "change.md")
    previous = git(worktree, "rev-parse", "HEAD").stdout
    result = git(worktree, "commit", "--quiet", "-m", "Change in a linked worktree", check=False)
    assert result.returncode != 0
    assert "Design review:" in result.stderr
    assert git(worktree, "rev-parse", "HEAD").stdout == previous
    git(worktree, "commit", "--quiet", "-m", build_message(worktree))
