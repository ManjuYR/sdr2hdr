"""Local-only delivery tests. GitHub is simulated. Git may only use local files."""
from __future__ import annotations

from copy import deepcopy
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import delivery as d

REPO = "example/project"
BRANCH = "codex/case"
WORKFLOW = {"path": ".github/workflows/ci.yml", "state": "active", "id": 42}
SETTINGS = {"id": 123, "default_branch": "main", "archived": False, "permissions": {"push": True},
            "allow_squash_merge": True, "delete_branch_on_merge": False}


def page(*items):
    return {"nodes": list(items), "pageInfo": {"hasNextPage": False}}


def success():
    return {"__typename": "CheckRun", "name": "ci-required", "status": "COMPLETED", "conclusion": "SUCCESS",
            "checkSuite": {"app": {"slug": "github-actions"},
                           "matchingPullRequests": {"totalCount": 1, "nodes": [{"number": 7}]},
                           "workflowRun": {"event": "pull_request", "workflow": {"databaseId": 42}}}}


def ready(head="head", base="base"):
    commit = {"oid": head, "statusCheckRollup": {"contexts": page(success())}}
    return {
        "number": 7, "state": "OPEN", "viewerDidAuthor": True, "isDraft": False, "isCrossRepository": False,
        "autoMergeRequest": None, "baseRefName": "main", "baseRefOid": base,
        "headRefName": BRANCH, "headRefOid": head, "reviewDecision": None,
        "latestReviews": page(), "reviewThreads": page(), "reviewRequests": {"totalCount": 0},
        "mergeable": "MERGEABLE", "mergeStateStatus": "CLEAN",
        "commits": {"nodes": [{"commit": commit}]},
    }


def protection():
    return {"required_status_checks": {"strict": True, "contexts": ["ci-required"],
                                       "checks": [{"context": "ci-required", "app_id": 15368}]},
            "enforce_admins": {"enabled": True}, "required_conversation_resolution": {"enabled": True},
            "allow_deletions": {"enabled": False}, "allow_force_pushes": {"enabled": False},
            "required_pull_request_reviews": {"required_approving_review_count": 0}}


@pytest.mark.parametrize("change", [
    {"state": "CLOSED"}, {"viewerDidAuthor": False}, {"isDraft": True}, {"isCrossRepository": True},
    {"autoMergeRequest": {"enabledAt": "today"}}, {"baseRefName": "other"}, {"baseRefOid": "moved"},
    {"headRefName": "other"}, {"headRefOid": "moved"},
])
def test_wrong_pr_or_revision_is_never_accepted(change):
    with pytest.raises(d.Stop):
        d.check_identity(ready() | change, BRANCH, "head", "base")


@pytest.mark.parametrize("change", [
    {"reviewDecision": "REVIEW_REQUIRED"}, {"reviewDecision": "CHANGES_REQUESTED"},
    {"reviewThreads": page({"isResolved": False})}, {"latestReviews": page({"state": "CHANGES_REQUESTED"})},
    {"reviewRequests": {"totalCount": 1}}, {"mergeable": "UNKNOWN"}, {"mergeStateStatus": "BEHIND"},
    {"reviewThreads": {"pageInfo": {"hasNextPage": True}}},
])
def test_review_or_merge_blocker(change):
    with pytest.raises(d.Stop):
        d.check_reviews(ready() | change, 0)


def test_local_review_does_not_replace_required_github_approval():
    with pytest.raises(d.Stop):
        d.check_reviews(ready(), 1)
    d.check_reviews(ready() | {"reviewDecision": "APPROVED"}, 1)


@pytest.mark.parametrize("change", [
    {"required_status_checks": {"strict": False}}, {"required_status_checks": {"strict": True, "contexts": []}},
    {"enforce_admins": {"enabled": False}}, {"required_conversation_resolution": {"enabled": False}},
    {"allow_deletions": {"enabled": True}}, {"allow_force_pushes": {"enabled": True}},
    {"required_pull_request_reviews": None},
    {"required_pull_request_reviews": {"bypass_pull_request_allowances": {"users": ["exception"]}}},
])
def test_inadequate_protection_stops_merge(monkeypatch, change):
    monkeypatch.setattr(d, "api", lambda path: protection() | change)
    with pytest.raises(d.Stop):
        d.check_protection(REPO)


@pytest.mark.parametrize("rules", [[{"type": "merge_queue"}], [{"type": "deletion"}] * 100])
def test_queue_or_incomplete_rules_need_manual_review(monkeypatch, rules):
    monkeypatch.setattr(d, "api", Mock(side_effect=[protection(), rules]))
    with pytest.raises(d.Stop, match="rules"):
        d.check_protection(REPO)


@pytest.mark.parametrize("app", [-1, None, 1001])
def test_required_check_is_bound_to_github_actions(monkeypatch, app):
    rules = protection()
    rules["required_status_checks"]["checks"][0]["app_id"] = app
    monkeypatch.setattr(d, "api", Mock(return_value=rules))
    with pytest.raises(d.Stop, match="Pin"):
        d.check_protection(REPO)


@pytest.mark.parametrize("change", [{"allow_squash_merge": False}, {"delete_branch_on_merge": True},
                                    {"archived": True}, {"permissions": {"push": False}}])
def test_unsafe_repository_settings_block_merge(monkeypatch, change):
    monkeypatch.setattr(d, "api", Mock(return_value=SETTINGS | change))
    with pytest.raises(d.Stop):
        d.check_merge_settings(REPO)


def with_contexts(*checks):
    pr = ready()
    pr["commits"]["nodes"][0]["commit"]["statusCheckRollup"] = {"contexts": page(*checks)}
    return pr


@pytest.mark.parametrize("conclusion", ["FAILURE", "CANCELLED", "SKIPPED", "NEUTRAL", "TIMED_OUT", None])
def test_even_optional_checks_must_succeed(conclusion):
    other = success() | {"name": "another-check", "conclusion": conclusion}
    with pytest.raises(d.Stop):
        d.ci_passed(with_contexts(success(), other), 42)


def test_ci_must_be_complete_and_from_the_expected_workflow():
    assert d.ci_passed(ready(), 42)
    assert not d.ci_passed(with_contexts(), 42)
    assert not d.ci_passed(with_contexts(success() | {"name": "test"}), 42)
    assert not d.ci_passed(with_contexts(success(), success() | {"status": "IN_PROGRESS"}), 42)
    status = {"__typename": "StatusContext", "context": "extra", "state": "PENDING"}
    assert not d.ci_passed(with_contexts(success(), status), 42)
    wrong_event = success()
    wrong_event["checkSuite"]["workflowRun"]["event"] = "push"
    for pr in [with_contexts(wrong_event), with_contexts(success(), success()),
               ready() | {"headRefOid": "stale"}, with_contexts(status | {"state": "ERROR"}),
               with_contexts(success(), status | {"context": "ci-required", "state": "SUCCESS"}),
               with_contexts(success() | {"status": "FUTURE_STATE"})]:
        with pytest.raises(d.Stop):
            d.ci_passed(pr, 42)
    with pytest.raises(d.Stop):
        d.ci_passed(ready(), 99)


@pytest.mark.parametrize("change", [
    {"app": {"slug": "other"}}, {"matchingPullRequests": {"totalCount": 1, "nodes": [{"number": 8}]}},
    {"matchingPullRequests": {"totalCount": 2, "nodes": [{"number": 7}, {"number": 8}]}},
])
def test_ci_is_for_the_correct_app_and_open_pr(change):
    check = success()
    check["checkSuite"].update(change)
    with pytest.raises(d.Stop):
        d.ci_passed(with_contexts(check), 42)


@pytest.fixture
def waiting(monkeypatch):
    args = SimpleNamespace(pr=7, tested_tree="tree", reviewed_tree="tree", merge=True)
    monkeypatch.setattr(d, "candidate", lambda *a: (BRANCH, "head", "base", ["src/example.py"]))
    monkeypatch.setattr(d, "remote_head", lambda branch: "base")
    monkeypatch.setattr(d, "load", Mock(return_value={"project": 123}))
    monkeypatch.setattr(d, "api", Mock(side_effect=[SETTINGS, WORKFLOW, SETTINGS, protection(), [], WORKFLOW]))
    monkeypatch.setattr(d, "pull_request", Mock(return_value=ready()))
    return args


def test_no_merge_by_default(waiting):
    waiting.merge = False
    d.finish(REPO, waiting)
    assert d.api.call_count == 2
    d.api.assert_called_with(f"repos/{REPO}/actions/workflows/ci.yml")


def test_ci_timeout_does_not_merge(waiting, monkeypatch):
    monkeypatch.setattr(d, "WAIT_SECONDS", 0)
    d.pull_request.return_value = with_contexts()
    with pytest.raises(d.Stop, match="timed out"):
        d.finish(REPO, waiting)
    assert d.api.call_count == 2


@pytest.mark.parametrize("change", [
    {"headRefOid": "other"}, {"baseRefOid": "other"}, {"reviewDecision": "CHANGES_REQUESTED"},
    {"commits": with_contexts()["commits"]},
])
def test_state_is_rechecked_immediately_before_merge(waiting, change):
    d.pull_request.side_effect = [ready(), ready() | change]
    with pytest.raises(d.Stop):
        d.finish(REPO, waiting)
    assert d.api.call_count == 6


def test_automation_cannot_merge_its_own_changes(waiting, monkeypatch):
    monkeypatch.setattr(d, "candidate", lambda *a: (BRANCH, "head", "base", [".github/workflows/ci.yml"]))
    with pytest.raises(d.Stop, match="manual"):
        d.finish(REPO, waiting)


@pytest.fixture
def local(tmp_path, monkeypatch):
    # Never touch the caller's repo, global config, credentials or network.
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(key, raising=False)
    for key, value in {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_ALLOW_PROTOCOL": "file",
                       "GIT_AUTHOR_NAME": "Test", "GIT_COMMITTER_NAME": "Test",
                       "GIT_AUTHOR_EMAIL": "test@example.invalid", "GIT_COMMITTER_EMAIL": "test@example.invalid"}.items():
        monkeypatch.setenv(key, value)
    root = tmp_path / "work"
    root.mkdir()
    monkeypatch.setattr(d, "ROOT", root)
    real_run = d.run
    gh = Mock(return_value="simulated")

    def local_run(tool, *args):
        if tool == "git":
            return real_run(tool, *args)
        assert tool == "gh" and args[0] == "pr"
        return gh(*args)

    monkeypatch.setattr(d, "run", local_run)
    d.git("init", "-b", "main")
    (root / ".gitignore").write_bytes(b"build/\n.codex-state/\n")
    d.git("add", ".gitignore")
    d.git("commit", "-m", "baseline")
    remote = str(tmp_path / "origin.git")
    d.git("clone", "--bare", str(root), remote)
    d.git("remote", "add", "origin", remote)
    monkeypatch.setattr(d, "api", Mock(return_value=SETTINGS))
    d.start(REPO, "case")
    assert d.git("branch", "--show-current") == BRANCH
    (root / "build").mkdir()
    body = root / "build" / "pr-case.md"
    body.write_text("Test PR", encoding="utf-8")
    (root / "video").mkdir()
    (root / "video" / "local.txt").write_bytes(b"keep")
    (root / "example.py").write_bytes(b"value = 1\n")
    d.git("add", "--", "example.py")
    tree = d.git("write-tree")
    args = SimpleNamespace(pr=None, tested_tree=tree, reviewed_tree=tree, title="test", body_file=body,
                           message="implementation", merge=True)
    d.commit(args)
    return args, gh, remote


def test_local_publish_fix_squash_and_sync(local, monkeypatch):
    args, gh, remote = local
    base = d.remote_head("main")
    first = d.git("rev-parse", "HEAD")
    d.publish(REPO, args)
    assert gh.call_args.args[:2] == ("pr", "create")
    assert d.remote_head(BRANCH) == first
    args.pr = 7
    args.title = args.body_file = None
    d.fix("output")
    (d.ROOT / "example.py").write_bytes(b"value = 2\n")
    d.git("add", "--", "example.py")
    args.tested_tree = args.reviewed_tree = d.git("write-tree")
    args.message = "fix"
    d.commit(args)
    head = d.git("rev-parse", "HEAD")
    monkeypatch.setattr(d, "pull_request", lambda *a: ready(first, base))
    d.publish(REPO, args)
    gh.assert_called_once()  # A follow-up push preserves other people's PR edits.
    assert d.remote_head(BRANCH) == head
    monkeypatch.setattr(d, "pull_request", lambda *a: ready(head, base))
    merged = []

    def fake_api(path, *fields):
        if path == f"repos/{REPO}":
            return SETTINGS
        if path.endswith("/ci.yml"):
            return WORKFLOW
        if path.endswith("/protection"):
            return protection()
        if path.endswith("/rules/branches/main?per_page=100"):
            return []
        if path.endswith("/pulls/7/merge"):
            assert fields == ("--method", "PUT", "-f", f"sha={head}", "-f", "merge_method=squash")
            sandbox = f"--git-dir={remote}"
            sha = d.git(sandbox, "commit-tree", args.tested_tree, "-p", base, "-m", "squash")
            d.git(sandbox, "update-ref", "refs/heads/main", sha, base)
            merged.append(sha)
            return {"merged": True, "sha": sha}
        assert path.endswith("/pulls/7")
        return {"merged": True, "merge_commit_sha": merged[0], "base": {"ref": "main"},
                "head": {"repo": {"full_name": REPO}, "ref": BRANCH, "sha": head}}

    monkeypatch.setattr(d, "api", fake_api)
    d.finish(REPO, args)
    assert merged == [d.remote_head("main")] == [d.git("rev-parse", "main")]
    assert d.git("branch", "--show-current") == "main"
    assert d.git("rev-parse", BRANCH) == head
    assert (d.ROOT / "video" / "local.txt").read_bytes() == b"keep"
    (d.ROOT / "example.py").write_bytes(b"local edit")
    with pytest.raises(d.Stop, match="changes"):
        d.sync(REPO, args.pr, head)
    assert (d.ROOT / "example.py").read_bytes() == b"local edit"


@pytest.mark.parametrize("race", ["later-merge", "different-contents", "different-parent", "different-response"])
def test_unconfirmed_main_never_changes_checkout(local, monkeypatch, race):
    args, _, remote = local
    d.publish(REPO, args)
    head, base = d.git("rev-parse", "HEAD"), d.git("rev-parse", "main")
    sandbox = f"--git-dir={remote}"
    tree = d.git("rev-parse", "main^{tree}") if race == "different-contents" else args.tested_tree
    parent = head if race == "different-parent" else base
    merged = d.git(sandbox, "commit-tree", tree, "-p", parent, "-m", "squash")
    target = merged
    if race == "later-merge":
        target = d.git(sandbox, "commit-tree", tree, "-p", merged, "-m", "another PR")
    d.git(sandbox, "update-ref", "refs/heads/main", target, base)
    pr = {"merged": True, "merge_commit_sha": merged, "base": {"ref": "main"},
          "head": {"repo": {"full_name": REPO}, "ref": BRANCH, "sha": head}}
    monkeypatch.setattr(d, "api", Mock(side_effect=[pr, SETTINGS]))
    response = head if race == "different-response" else merged
    with pytest.raises(d.Stop, match="confirmed merge|squash parent|inconsistent"):
        d.sync(REPO, 7, head, expected_merge=response)
    assert d.git("branch", "--show-current") == BRANCH
    assert d.git("rev-parse", "main") == base
    assert d.git("rev-parse", "HEAD") == head
    assert (d.ROOT / "example.py").read_bytes() == b"value = 1\n"


def test_rejects_stale_evidence_leaks_and_excess_commits(local):
    args, gh, _ = local
    private = deepcopy(args)
    private.body_file = d.ROOT / "build" / "other.md"
    private.body_file.write_text("not for publication", encoding="utf-8")
    with pytest.raises(d.Stop, match="description"):
        d.publish(REPO, private)
    for field in ("tested_tree", "reviewed_tree"):
        stale = deepcopy(args)
        setattr(stale, field, "other")
        with pytest.raises(d.Stop, match="tree"):
            d.publish(REPO, stale)
    (d.ROOT / ".env").write_bytes(b"fixture\n")
    d.git("add", "--", ".env")
    d.fix("configuration")
    args.tested_tree = args.reviewed_tree = d.git("write-tree")
    with pytest.raises(d.Stop, match="sensitive"):
        d.commit(args)
    d.git("commit", "-m", "unwanted")
    d.git("mv", ".env", "plain.txt")
    d.git("commit", "-m", "rename")
    tree = d.git("rev-parse", "HEAD^{tree}")
    with pytest.raises(d.Stop, match="Unexpected local commit"):
        d.candidate(tree, tree)
    for _ in range(2):
        d.git("commit", "--allow-empty", "-m", "another fix")
    with pytest.raises(d.Stop, match="Unexpected local commit"):
        d.candidate(tree, tree)
    gh.assert_not_called()


@pytest.mark.parametrize("path", [
    "data/.env.local", "samples/clip.yuv", "models/weights.bin", "nested/.codex-state/history.md",
    "build/output.txt", "video/readme.txt", "training_runs/sample.json", "input.m2ts",
])
def test_local_data_never_published(path):
    with pytest.raises(d.Stop, match="sensitive"):
        d.check_paths([path])


@pytest.mark.parametrize("causes", [["wheel", "wheel"], ["io", "gui", "ci", "wheel"]])
def test_local_failures_are_limited_across_processes(local, causes):
    args, gh, _ = local
    for cause in causes[:-1]:
        d.fix(cause)
    with pytest.raises(d.Stop, match="Unfinished"):
        d.publish(REPO, args)
    with pytest.raises(d.Stop, match="limit"):
        d.fix(causes[-1])
    for operation in (lambda: d.fix("different"), lambda: d.commit(args), lambda: d.publish(REPO, args)):
        with pytest.raises(d.Stop, match="limit"):
            operation()
    gh.assert_not_called()


def test_commit_requires_review_of_the_staged_files(local):
    args, gh, _ = local
    head = d.git("rev-parse", "HEAD")
    (d.ROOT / "example.py").write_bytes(b"value = 2\n")
    d.git("add", "--", "example.py")
    with pytest.raises(d.Stop, match="Record a fix"):
        d.commit(args)
    d.fix("ui")
    args.tested_tree = d.git("write-tree")
    with pytest.raises(d.Stop, match="both results"):
        d.commit(args)
    args.reviewed_tree = args.tested_tree
    (d.ROOT / "example.py").write_bytes(b"value = 3\n")
    with pytest.raises(d.Stop, match="Unstaged"):
        d.commit(args)
    assert d.git("rev-parse", "HEAD") == head
    gh.assert_not_called()


def test_origin_switch_blocks_push_and_merge(local, monkeypatch):
    args, gh, _ = local
    monkeypatch.setattr(d, "api", Mock(return_value=SETTINGS | {"id": 456}))
    for step in (d.publish, d.finish):
        with pytest.raises(d.Stop, match="Origin changed"):
            step(REPO, args)
    assert d.remote_head(BRANCH) is None
    gh.assert_not_called()


def test_doctor_checks_every_gate_without_writes_or_credentials(monkeypatch, capsys):
    monkeypatch.setattr(d, "run", Mock(return_value="private"))
    monkeypatch.setattr(d, "git", Mock(side_effect=["secret", "secret", "main", "same"]))
    monkeypatch.setattr(d, "clean", Mock(side_effect=d.Stop("Dirty checkout")))
    monkeypatch.setattr(d, "remote_head", Mock(return_value="same"))
    monkeypatch.setattr(d, "api", Mock(side_effect=[SETTINGS, WORKFLOW, SETTINGS, protection(), []]))
    with pytest.raises(d.Stop, match="prerequisites"):
        d.doctor(REPO)
    output = capsys.readouterr().out
    assert output.count("OK:") == 5 and "BLOCKED: Clean checkout" in output
    assert "secret" not in output and "private" not in output
    assert all(len(call.args) == 1 for call in d.api.call_args_list)
    d.run.assert_called_once_with("gh", "auth", "status", "--hostname", "github.com")
