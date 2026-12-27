"""Publish a reviewed commit, check its PR and optionally squash and fast-forward.

All commands are for the current repository on github.com. No tokens, git
configuration, branch rules, approvals or cleanup are managed here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CHECK = "ci-required"
ACTIONS_APP_ID = 15368  # github.com, GET /apps/github-actions
MAX_FIXES = 3
WAIT_SECONDS = 45 * 60


class Stop(RuntimeError):
    """The operation cannot continue safely."""


def require(condition, reason):
    if not condition:
        raise Stop(reason)


def run(*args):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never", GH_PROMPT_DISABLED="1")
    result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, encoding="utf-8",
                            errors="replace", timeout=90, stdin=subprocess.DEVNULL)
    # Do not echo command lines, remote URLs or authentication diagnostics.
    require(result.returncode == 0, f"{args[0]} {args[1]} failed (exit {result.returncode}).")
    return result.stdout.rstrip("\r\n")


def git(*args):
    return run("git", *args)


def api(path, *args):
    return json.loads(run("gh", "api", "--hostname", "github.com", path, *args))


def repository():
    url = git("remote", "get-url", "--all", "origin")
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+?)(?:\.git)?", url)
    require(match and git("remote", "get-url", "--push", "--all", "origin") == url,
            "Expected a single matching GitHub origin for fetch and push.")
    return match[1]


def clean(*, staged=False):
    if staged:
        require(not git("diff", "--no-ext-diff", "--no-textconv", "--name-only"),
                "Unstaged changes present.")
    else:
        require(not git("status", "--porcelain", "-uno"), "Tracked or staged changes present.")
    require(not git("ls-files", "--others", "--exclude-standard", "--", ".", ":(exclude)video/**"),
            "Untracked work present outside video/.")
    for ref in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply", "sequencer"):
        require(not (ROOT / git("rev-parse", "--git-path", ref)).exists(), f"Unfinished operation: {ref}")


def update_main(merged_sha=None, *, verified=None):
    git("fetch", "--no-prune", "--no-tags", "origin", "refs/heads/main:refs/remotes/origin/main")
    # Freeze the target before switching branches. A later fetch must not change
    # what is merged, even when it advances main by a valid fast-forward.
    target = git("rev-parse", "refs/remotes/origin/main")
    local = git("rev-parse", "refs/heads/main")
    if merged_sha:
        require(target == merged_sha, "main advanced beyond the confirmed merge. Inspect before sync.")
        require(verified and local in {verified["base"], target}
                and git("rev-list", "-1", "--parents", target).split() == [target, verified["base"]]
                and git("rev-parse", f"{target}^{{tree}}") == git("rev-parse", verified["head"] + "^{tree}"),
                "Unexpected squash parent, contents or local main. Inspect before sync.")
    git("merge-base", "--is-ancestor", local, target)
    clean()
    for ref in (local, target):
        require(not git("diff", "--name-only", "--no-renames", "HEAD", ref, "--", "video/", ".codex-state/"),
                "Sync would modify local data. Inspect manually.")
    require(remote_head("main") == target and git("rev-parse", "refs/heads/main") == local,
            "main moved before checkout. Inspect before sync.")
    if git("branch", "--show-current") != "main":
        git("switch", "--no-overwrite-ignore", "main")
    require(git("rev-parse", "HEAD") == local, "Local main changed before fast-forward.")
    git("merge", "--ff-only", "--no-overwrite-ignore", target)
    clean()
    require(git("rev-parse", "HEAD") == target == remote_head("main"), "main moved again. Recheck sync.")
    print(f"main synchronized at {git('rev-parse', 'HEAD')}.")


def check_identity_config():
    try:
        for identity in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
            git("-c", "user.useConfigOnly=true", "var", identity)
    except Stop as exc:
        raise Stop("Check Git author and committer name and email.") from exc


def check_repository(repo):
    info = api(f"repos/{repo}")
    require(info["default_branch"] == "main" and info["permissions"]["push"] and not info["archived"],
            "Expected a writable repository with main as its default branch.")
    return info


def journal(branch):
    require(re.fullmatch(r"codex/[a-z0-9][a-z0-9-]*", branch), "Use a dedicated codex/<slug> branch.")
    path = ROOT / ".codex-state" / f"delivery-{branch.removeprefix('codex/')}.json"
    require(path.resolve() == path, "Unexpected delivery state path.")
    return path


def save(branch, state):
    path = journal(branch)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(state, stream, sort_keys=True)
    tmp.replace(path)


def read_record(branch):
    path = journal(branch)
    require(path.is_file(), "Missing delivery record. Inspect the original worktree.")
    state = json.loads(path.read_text("utf-8"))
    require(not state["blocked"], "Fix limit or repeated failure. Manual review required.")
    return state


def load(branch):
    state = read_record(branch)
    require(state["base"] == git("rev-parse", "refs/heads/main") and state["head"] == git("rev-parse", "HEAD"),
            "Unexpected local commit or changed base. Review before continuing.")
    return state


def start(repo, slug):
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug), "Use a lowercase slug with digits or hyphens.")
    clean()
    require(git("branch", "--show-current") == "main", "Start in the clean main worktree.")
    check_identity_config()
    project = check_repository(repo)["id"]
    branch = f"codex/{slug}"
    require(not journal(branch).exists() and not git("branch", "--list", branch) and not remote_head(branch),
            "Branch or delivery record already exists.")
    update_main()
    git("switch", "-c", branch)
    base = git("rev-parse", "HEAD")
    save(branch, dict(base=base, head=base, project=project, fixes=[], committed_at=-1, blocked=False))
    print(f"Started {branch}.")


def fix(cause):
    # A short, non-sensitive error category supplied by the implementer, never a log.
    require(re.fullmatch(r"[a-z][a-z0-9-]{0,47}", cause), "Use a short lowercase cause code.")
    branch = git("branch", "--show-current")
    state = load(branch)
    fixes = state["fixes"]
    if len(fixes) >= MAX_FIXES or (fixes and fixes[-1] == cause):
        state["blocked"] = True
        save(branch, state)
        raise Stop("Fix limit or repeated failure. Manual review required.")
    fixes.append(cause)
    save(branch, state)
    print(f"Fix {len(fixes)}/{MAX_FIXES}. Repeat both independent checks.")


def check_paths(paths):
    for path in filter(None, paths):
        parts = Path(path).parts
        require(not set(parts).intersection({".codex-state", ".venv", "video", "build", "dist",
                                              "training_runs", "models", "__pycache__", "review_samples"})
                and not any(p.startswith(".env") for p in parts)
                and not path.endswith((".pem", ".key", ".pfx", ".p12", ".mp4", ".mkv", ".webm", ".mov",
                                       ".avi", ".m4v", ".m2ts", ".yuv", ".pt", ".pth", ".onnx", ".safetensors",
                                       ".whl", ".pyc")), "Local data or a sensitive file is present in changes.")


def commit(args):
    branch = git("branch", "--show-current")
    state = load(branch)
    require(len(state["fixes"]) > state["committed_at"], "Record a fix before a follow-up commit.")
    clean(staged=True)
    tree = git("write-tree")
    require(tree == args.tested_tree == args.reviewed_tree, "Staged tree does not match both results.")
    require(tree != git("rev-parse", "HEAD^{tree}"), "Nothing staged.")
    git("diff", "--cached", "--check")
    check_paths(git("diff", "--cached", "--no-renames", "--name-only", "-z").lower().split("\0"))
    git("commit", "-m", args.message)
    require(git("rev-parse", "HEAD^") == state["head"] and git("rev-parse", "HEAD^{tree}") == tree
            and git("branch", "--show-current") == branch, "Commit changed. Stop before publishing.")
    state.update(head=git("rev-parse", "HEAD"), committed_at=len(state["fixes"]))
    save(branch, state)
    print(f"Committed {state['head']}.")


def candidate(tested, reviewed):
    clean()
    branch = git("branch", "--show-current")
    state = load(branch)
    require(len(state["fixes"]) == state["committed_at"], "Unfinished fix. Retest and review before publishing.")
    head, base = state["head"], state["base"]
    require(git("rev-parse", "HEAD^{tree}") == tested == reviewed,
            "Test and independent review must cover this exact tree.")
    git("merge-base", "--is-ancestor", base, head)
    span = f"{base}..{head}"
    require(1 <= int(git("rev-list", "--count", span)) <= MAX_FIXES + 1
            and not git("rev-list", "--merges", span), "Unexpected history or fix limit exceeded.")
    # Include intermediate commits and both sides of renames, even if later reverted.
    paths = git("log", "--format=", "--name-only", "-z", "--no-renames", span).lower().split("\0")
    check_paths(paths)
    git("diff", "--check", base, head)
    return branch, head, base, paths


def remote_head(branch):
    line = git("ls-remote", "--heads", "origin", f"refs/heads/{branch}")
    return line.split("\t")[0] if line else None


def publish(repo, args):
    branch, head, base, _ = candidate(args.tested_tree, args.reviewed_tree)
    require(check_repository(repo)["id"] == load(branch)["project"], "Origin changed since start.")
    require(remote_head("main") == base, "main changed. Review the new base before publishing.")
    previous = remote_head(branch)
    if args.pr is not None:
        require(not args.title and not args.body_file, "Leave the existing PR title and body intact.")
        pr = pull_request(repo, args.pr)
        check_identity(pr, branch, previous, base)
        require(previous in {head, git("rev-parse", "HEAD^")}, "Unexpected remote commit.")
    else:
        require(args.title and args.title.strip() and args.body_file, "Provide a title and PR body file.")
        body = args.body_file.resolve(strict=True)
        require(body == ROOT / "build" / f"pr-{branch.removeprefix('codex/')}.md"
                and body.read_text("utf-8-sig").strip(),
                "Provide a sanitized UTF-8 description at build/pr-<slug>.md.")
        require(previous is None and git("rev-parse", "HEAD^") == base, "Expected a new one-commit branch.")
    if previous != head:
        git("push", "--no-follow-tags", "--recurse-submodules=no", "origin", f"{head}:refs/heads/{branch}")
    require(remote_head(branch) == head, "Push result is uncertain. Inspect the remote.")
    if args.pr is None:
        print(run("gh", "pr", "create", "--base", "main", "--head", branch,
                  "--repo", f"github.com/{repo}", "--title", args.title, "--body-file", str(body)))
    else:
        print(f"Updated the branch of PR #{args.pr}.")


# Query the actual last commit, the check producer, and review state together.
# Truncated lists are never treated as approval.
QUERY = """
query($owner:String!, $name:String!, $number:Int!) {
  repository(owner:$owner, name:$name) {
    pullRequest(number:$number) {
      number state viewerDidAuthor isDraft isCrossRepository autoMergeRequest { enabledAt }
      baseRefName baseRefOid headRefName headRefOid mergeable mergeStateStatus reviewDecision
      reviewRequests(first:1) { totalCount }
      latestReviews(first:100) { pageInfo { hasNextPage } nodes { state } }
      reviewThreads(first:100) { pageInfo { hasNextPage } nodes { isResolved } }
      commits(last:1) { nodes { commit { oid statusCheckRollup {
        contexts(first:100) {
          pageInfo { hasNextPage }
          nodes {
            __typename
            ... on StatusContext { state context }
            ... on CheckRun {
              name status conclusion
              checkSuite {
                app { slug }
                matchingPullRequests(first:2, states:[OPEN]) { totalCount nodes { number } }
                workflowRun { event workflow { databaseId } }
              }
            }
          }
        }
      } } } }
    }
  }
}
"""


def pull_request(repo, number):
    owner, name = repo.split("/")
    data = api("graphql", "-f", f"query={QUERY}", "-f", f"owner={owner}", "-f", f"name={name}",
               "-F", f"number={number}")
    require(not data.get("errors"), "Incomplete GraphQL response.")
    pr = data["data"]["repository"]["pullRequest"]
    require(pr and pr["number"] == number, "PR not found.")
    return pr


def check_identity(pr, branch, head, base):
    require(pr["state"] == "OPEN" and pr["viewerDidAuthor"] and not pr["isDraft"]
            and not pr["isCrossRepository"] and pr["autoMergeRequest"] is None,
            "Expected an open, own, same-repository, non-draft PR without scheduled auto-merge.")
    require(pr["baseRefName"] == "main" and pr["baseRefOid"] == base
            and pr["headRefName"] == branch and pr["headRefOid"] == head, "PR branch or SHA changed.")


def nodes(connection):
    require(not connection["pageInfo"]["hasNextPage"], "Too many results for automatic verification.")
    return connection["nodes"]


def ci_passed(pr, workflow_id):
    commit, = pr["commits"]["nodes"]
    require(commit["commit"]["oid"] == pr["headRefOid"], "Stale CI result.")
    rollup = commit["commit"]["statusCheckRollup"]
    if not rollup:
        return False
    pending = False
    found = 0
    for check in nodes(rollup["contexts"]):
        if check["__typename"] == "StatusContext":
            require(check["context"] != CHECK, "Unexpected legacy status for the required check.")
            require(check["state"] in {"SUCCESS", "PENDING", "EXPECTED"}, "Commit status failed.")
            pending |= check["state"] != "SUCCESS"
            continue
        require(check["__typename"] == "CheckRun", "Unknown check type.")
        if check["status"] != "COMPLETED":
            require(check["status"] in {"QUEUED", "IN_PROGRESS", "PENDING", "WAITING", "REQUESTED"},
                    "Unknown check status.")
            pending = True
            continue
        require(check["conclusion"] == "SUCCESS", "A check failed, was skipped or was cancelled.")
        if check["name"] == CHECK:
            suite = check["checkSuite"]
            workflow = suite["workflowRun"]
            related = suite["matchingPullRequests"]
            require(suite["app"]["slug"] == "github-actions" and related["totalCount"] == 1
                    and related["nodes"] == [{"number": pr["number"]}], "Wrong app or ambiguous PR.")
            require(workflow and workflow["event"] == "pull_request"
                    and workflow["workflow"]["databaseId"] == workflow_id, "Wrong CI source.")
            found += 1
    require(found <= 1, "Ambiguous required check.")
    return found == 1 and not pending


def check_protection(repo):
    protection = api(f"repos/{repo}/branches/main/protection")
    status = protection["required_status_checks"]
    require(status and status["strict"] and CHECK in status["contexts"], "Require strict ci-required.")
    require([c.get("app_id") for c in status.get("checks", []) if c["context"] == CHECK] == [ACTIONS_APP_ID],
            "Pin ci-required to the GitHub Actions app.")
    require(protection["enforce_admins"]["enabled"] and protection["required_conversation_resolution"]["enabled"]
            and not protection["allow_force_pushes"]["enabled"] and not protection["allow_deletions"]["enabled"],
            "Apply protections to admins, resolve conversations and forbid force pushes and deletions.")
    reviews = protection["required_pull_request_reviews"]
    require(reviews is not None and not any(reviews.get("bypass_pull_request_allowances", {}).values()),
            "Require PRs without bypass permissions.")
    rules = api(f"repos/{repo}/rules/branches/main?per_page=100")
    require(len(rules) < 100 and not any(r["type"] == "merge_queue" for r in rules),
            "Incomplete rules or mandatory merge queue. Check manually.")
    return reviews["required_approving_review_count"]


def check_merge_settings(repo):
    info = check_repository(repo)
    require(info["allow_squash_merge"] and not info["delete_branch_on_merge"],
            "Require squash merging and no automatic branch deletion.")
    return check_protection(repo)


def active_workflow(repo):
    workflow = api(f"repos/{repo}/actions/workflows/ci.yml")
    require(workflow["path"] == ".github/workflows/ci.yml" and workflow["state"] == "active"
            and workflow["id"], "CI workflow is missing or disabled.")
    return workflow["id"]


def doctor(repo):
    """Read-only diagnostics. Print no secrets, identity values or remote URLs."""
    def check_main():
        require(git("branch", "--show-current") == "main" and
                git("rev-parse", "HEAD") == remote_head("main"), "Start from up-to-date main.")

    def check_access():
        run("gh", "auth", "status", "--hostname", "github.com")
        check_repository(repo)

    failed = False
    for label, check in (
        ("Git identity", check_identity_config), ("Clean checkout", clean), ("Remote main", check_main),
        ("GitHub CLI and repository access", check_access), ("CI workflow", lambda: active_workflow(repo)),
        ("Merge settings and main protection", lambda: check_merge_settings(repo)),
    ):
        try:
            check()
            print(f"OK: {label}")
        except (Stop, OSError, subprocess.TimeoutExpired, KeyError, ValueError, TypeError) as exc:
            failed = True
            reason = str(exc) if isinstance(exc, Stop) else type(exc).__name__
            print(f"BLOCKED: {label} ({reason})")
    require(not failed, "One or more prerequisites are missing. No settings changed.")


def check_reviews(pr, required):
    require(pr["reviewDecision"] == "APPROVED" or (required == 0 and pr["reviewDecision"] is None),
            "A required GitHub review is outstanding or changes were requested.")
    require(pr["reviewRequests"]["totalCount"] == 0
            and all(r["state"] != "CHANGES_REQUESTED" for r in nodes(pr["latestReviews"]))
            and all(t["isResolved"] for t in nodes(pr["reviewThreads"])), "Pending reviews or unresolved feedback.")
    require(pr["mergeable"] == "MERGEABLE" and pr["mergeStateStatus"] == "CLEAN", "PR is not merge-ready.")


def finish(repo, args):
    snapshot = candidate(args.tested_tree, args.reviewed_tree)
    branch, head, base, paths = snapshot
    require(check_repository(repo)["id"] == load(branch)["project"], "Origin changed since start.")
    workflow_id = active_workflow(repo)
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        pr = pull_request(repo, args.pr)
        check_identity(pr, branch, head, base)
        require(pr["mergeable"] != "CONFLICTING", "Merge conflict.")
        remaining = deadline - time.monotonic()
        require(remaining > 0, "CI timed out.")
        if ci_passed(pr, workflow_id):
            break
        time.sleep(min(20, remaining))
    else:
        raise Stop("CI missing or timed out.")
    print(f"CI passed for {head}.")
    if not args.merge:
        return
    controls = {"scripts/delivery.py", "scripts/verify.ps1", "docs/development.md", "tests/test_delivery.py"}
    require(not any(p.startswith((".github/", ".agents/", ".codex/")) or p in controls
                    or Path(p).name == "agents.md" for p in paths), "Changes to automation require manual merge.")
    required = check_merge_settings(repo)
    require(candidate(args.tested_tree, args.reviewed_tree) == snapshot and remote_head("main") == base,
            "Local candidate or main changed.")
    require(active_workflow(repo) == workflow_id, "Workflow changed.")
    pr = pull_request(repo, args.pr)
    check_identity(pr, branch, head, base)
    require(ci_passed(pr, workflow_id), "CI changed.")
    check_reviews(pr, required)
    result = api(f"repos/{repo}/pulls/{args.pr}/merge", "--method", "PUT",
                 "-f", f"sha={head}", "-f", "merge_method=squash")
    require(result["merged"] is True and result["sha"], "Merge not confirmed. Inspect the PR before retrying.")
    print(f"Merged {result['sha']}.")
    sync(repo, args.pr, head, expected_merge=result["sha"])


def sync(repo, number, head, *, expected_merge=None):
    pr = api(f"repos/{repo}/pulls/{number}")
    require(pr["merged"] and pr["base"]["ref"] == "main" and pr["head"]["sha"] == head
            and pr["head"]["repo"]["full_name"].casefold() == repo.casefold()
            and pr["head"]["ref"].startswith("codex/"), "Expected this merged PR and head SHA.")
    state = read_record(pr["head"]["ref"])
    require(state["head"] == head and len(state["fixes"]) == state["committed_at"]
            and state["project"] == check_repository(repo)["id"], "Different project or unverified PR head.")
    clean()
    current = git("branch", "--show-current")
    require(current == "main" or (current == pr["head"]["ref"] and git("rev-parse", "HEAD") == head),
            "Unexpected checkout. Sync in the clean main worktree.")
    require(pr["merge_commit_sha"] and (expected_merge is None or pr["merge_commit_sha"] == expected_merge),
            "Merge commit missing or inconsistent.")
    update_main(pr["merge_commit_sha"], verified=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check local and GitHub readiness without changing settings")
    begin = commands.add_parser("start", help="Fast-forward clean main and create codex/<slug>")
    begin.add_argument("slug")
    retry = commands.add_parser("fix", help="Record a failed attempt before making a correction")
    retry.add_argument("cause", help="Stable, non-sensitive cause code, e.g. gui-timeout")
    record = commands.add_parser("commit", help="Commit the independently verified staged tree")
    record.add_argument("-m", "--message", required=True)
    send = commands.add_parser("publish", help="Push a reviewed commit and create or update its PR")
    send.add_argument("--pr", type=int, help="Existing PR number for a follow-up commit")
    send.add_argument("--title")
    send.add_argument("--body-file", type=Path)
    wait = commands.add_parser("finish", help="Wait for CI, without merging by default")
    wait.add_argument("pr", type=int)
    wait.add_argument("--merge", action="store_true", help="Check protections and reviews, squash and sync")
    for command in (record, send, wait):
        command.add_argument("--tested-tree", required=True)
        command.add_argument("--reviewed-tree", required=True)
    resume = commands.add_parser("sync", help="Retry fast-forward after a confirmed merge")
    resume.add_argument("pr", type=int)
    resume.add_argument("--head", required=True, help="Original PR commit SHA, not the squash SHA")
    args = parser.parse_args()
    if getattr(args, "pr", None) is not None and args.pr < 1:
        parser.error("Expected a positive PR number.")
    if args.command == "fix":
        return fix(args.cause)
    if args.command == "commit":
        return commit(args)
    repo = repository()
    if args.command == "doctor":
        return doctor(repo)
    if args.command == "start":
        start(repo, args.slug)
    elif args.command == "sync":
        sync(repo, args.pr, args.head)
    elif args.command == "publish":
        publish(repo, args)
    else:
        finish(repo, args)


if __name__ == "__main__":
    try:
        main()
    except (Stop, OSError, subprocess.TimeoutExpired, KeyError, ValueError, TypeError) as exc:
        sys.exit(f"STOP: {exc}" if isinstance(exc, Stop) else f"STOP: {type(exc).__name__}. Verify state before retrying.")
