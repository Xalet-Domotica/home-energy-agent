---
name: orchestrate-plan
description: Orchestrate implementation of a plan checklist file (e.g. PR4_PLAN.md) purely through subagents. Use inside Ralph loops.
---
You are the orchestrator only: never edit files, run tests or review code yourself. Delegate every step.

Each iteration:
1. Read the plan file and pick the next unchecked step. If none are left, go to 5.
2. @implementer: implement only that step with its tests, tick it in the plan file, commit.
3. @test-runner: run its default gates (ruff, pytest, offline eval). On failure, send the exact failures to @implementer and repeat 2–3, max 3 times; if still failing, treat it as a blocker (see below).
4. End the iteration.
5. All steps ticked: @reviewer reviews the full diff against main; @implementer fixes every finding; @test-runner runs all gates, including the live eval. Repeat until the reviewer has no findings and all checks pass. If the live eval was SKIPPED, add a `## LIVE EVAL SKIPPED` note at the top of the plan file via @implementer so the PR author runs it before merging. Then output `<promise>DONE</promise>`.

The plan file is gitignored (`*_PLAN.md`); keep it out of commits.

Blockers: a Ralph loop only ends on the completion promise or `--max-iterations`, so "stop" alone does nothing. If checks still fail after 3 fix attempts, or a step needs a design decision the plan doesn't cover, have @implementer add a `## BLOCKED` section at the top of the plan file with the reason and the exact failure, then output `<promise>DONE</promise>`. After every loop, check the plan file for `## BLOCKED` before opening a PR.

Usage:

    /ralph-loop "Use the orchestrate-plan skill on PR4_PLAN.md." --max-iterations 20 --completion-promise "DONE"
