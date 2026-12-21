# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues. Use the `gh` CLI for all operations.

## Conventions

- **Create an issue**: `gh issue create --title "..." --body "..."`. Use a heredoc for multi-line bodies.
- **Read an issue**: `gh issue view <number> --json number,title,body,labels,comments`.
- **Read a long issue**: output over about 30 KB is cut off. Save it with `gh issue view <number> --json title,body,comments --jq '.title, .body, (.comments[] | .createdAt, .body)' > <scratch file>`, then read the file in parts to the end.
- **Record a changed decision**: once the maintainer agrees, edit the title, body and criteria of every ticket it affects, then comment with the reason. A comment alone leaves the ticket asking for the old plan.
- **List issues**: `gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'` with appropriate `--label` and `--state` filters.
- **Make an issue a sub-issue of a parent**: `gh issue create --parent <parent> ...`, or `gh issue edit <parent> --add-sub-issue <child>` afterwards (`gh` 2.94+). Older `gh`: `gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>` (database id, as in **Blocking** below). Without sub-issues, put `Part of #<parent>` at the top of the child body.
- **Comment on an issue**: `gh issue comment <number> --body "..."`
- **Apply / remove labels**: `gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **Close**: `gh issue close <number> --comment "..."`

Infer the repo from `git remote -v`; `gh` does this automatically when run inside a clone.

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues, using the `gh pr` equivalents:

- **Read a PR**: `gh pr view <number> --comments` and `gh pr diff <number>` for the diff.
- **List external PRs for triage**: `gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`.
- **Comment / label / close**: `gh pr comment`, `gh pr edit --add-label`/`--remove-label`, `gh pr close`.

GitHub shares one number space across issues and PRs, so a bare `#42` may be either: resolve with `gh pr view 42` and fall back to `gh issue view 42`.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the relevant ticket"

Read it as in **Read an issue** above.

## Before starting a ticket

1. Read the ticket with the command in **Read an issue**: `gh issue view <number> --comments` prints the comments without the body.
2. Search the open issues that mention it: `gh issue list --state open --search '"#<number>"'`. If a newer one changes the ticket's outcome, ask the maintainer which plan to follow before writing anything.
3. Run `gh pr list`: a Dependabot PR may already carry the change. If one does, ask the maintainer whether to build on it or close it.
4. On `main`, create a branch first: `<type>/<number>-<slug>`, for example `fix/70-canary-pool`. This applies even when a skill says to commit to the current branch.

## Close out a ticket

"Close out" means all of these, in order:

1. Review every commit made after the last review, review fixes included.
2. Wait until `gh pr checks <number>` lists the required checks, all passing, for the PR's head commit. Right after a push, `--watch` can exit 0 with "no checks reported", which is not a pass. Then merge with `gh pr merge <number> --merge --match-head-commit <sha>`. If a check fails, stop and report it. Merge earlier only when the maintainer says so, and record that in the closing comment.
3. Do the ticket's post-merge steps.
4. Comment on the ticket with the PR, the merge commit, and any acceptance criterion that was not met. `Closes #<number>` in the PR body closes the ticket itself.
5. Name the open issues whose plan this changes, and ask before editing them.
6. Close any PR this one supersedes, with a comment naming the PR that replaced it.
7. Fast-forward local `main`, then delete the ticket's branch locally (`git branch -d`, which refuses unmerged work) and on GitHub.
8. Remove what the work left behind: temporary files, containers, and downloaded models nothing uses.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body. `gh issue create --label wayfinder:map`.
- **Child ticket**: an issue linked to the map as a GitHub sub-issue (see **Make an issue a sub-issue of a parent**). Where sub-issues aren't enabled, add the child to a task list in the map body and put `Part of #<map>` at the top of the child body. Labels: `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, the ticket is assigned to the driving dev.
- **Blocking**: GitHub's **native issue dependencies**, the canonical, UI-visible representation. Add an edge with `gh api --method POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`, where `<blocker-db-id>` is the blocker's numeric **database id** (`gh api repos/<owner>/<repo>/issues/<n> --jq .id`, _not_ the `#number` or `node_id`). GitHub reports `issue_dependencies_summary.blocked_by` (open blockers only, the live gate). Where dependencies aren't available, fall back to a `Blocked by: #<n>, #<n>` line at the top of the child body. A ticket is unblocked when every blocker is closed.
- **Frontier query**: list the map's open children (`gh issue list --state open`, scoped to the map's sub-issues / task list), drop any with an open blocker (`issue_dependencies_summary.blocked_by > 0`, or an open issue in the `Blocked by` line) or an assignee; first in map order wins.
- **Claim**: `gh issue edit <n> --add-assignee @me`, the session's first write.
- **Resolve**: `gh issue comment <n> --body "<answer>"`, then `gh issue close <n>`, then append a context pointer (gist + link) to the map's Decisions-so-far.
