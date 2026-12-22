# Coding Standards

Judgement rules for reviewers. Ruff, mypy, the unit tests and CI cover what a tool can check; conventions for writing code are in `CLAUDE.md`.

## Behaviour

- **Changed defaults.** When a change alters what a command does by default, run every documented workflow that uses the command, start to finish. A result that is now wrong without an error needs a check in the code; a doc note is not enough.

## Docs and ADRs

- **Measured numbers.** Recompute every measurement the change quotes, in comments, docs or the PR body, from its source data. Report a number whose source is not given.
- **Decided means decided.** A doc calls something decided only when its source does: a maintainer's statement, an accepted ADR or a ticket's criteria. Anything the source lists as a proposal, default or open question is written as "proposed", with a link.
- **Cited tickets agree.** For every ticket a doc cites, open it and compare its title, body, criteria and comments with the doc's claim. Report each mismatch, and say which side is newer.
- **Unbuilt behaviour reads as planned.** It names the ticket that will build it.
