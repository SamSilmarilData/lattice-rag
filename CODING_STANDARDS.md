# Coding Standards

Judgement rules for reviewers. Ruff, mypy, the unit tests and CI cover what a tool can check; conventions for writing code are in `CLAUDE.md`.

## Docs and ADRs

- **Decided means decided.** A doc calls something decided only when its source does: a maintainer's statement, an accepted ADR or a ticket's criteria. Anything the source lists as a proposal, default or open question is written as "proposed", with a link.
- **Cited tickets agree.** For every ticket a doc cites, open it and compare its title, body, criteria and comments with the doc's claim. Report each mismatch, and say which side is newer.
- **Unbuilt behaviour reads as planned.** It names the ticket that will build it.
