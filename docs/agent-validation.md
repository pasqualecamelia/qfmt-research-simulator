# R03 — Agent acceptance protocol
1. Record revision and environment; confirm AGENTS.md and both skills are loaded.
2. Run make test, make gate, make quick; record exit status and logs. Run make certify for precision-sensitive claims.
3. Assign a reviewer separate from implementation if supported; record actual agent identifiers or disclose sequential review.
4. Check an invalid input and a numerical conditioning edge case; report observed behavior.
5. Confirm no source regressions, unauthorized changes or publications.
Stop on pass, falsification, budget or blocker. Current status: NOT RUN in Codex Cloud.
