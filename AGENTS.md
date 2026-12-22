# AGENTS.md

Monorepo audio pipeline: Jobs API, Transcriber (WhisperX) and Analyzer (pysentimiento).

## Before you change anything

- **Decisions**: `docs/adr/`. Read the ADRs the change touches; a change that contradicts one starts with a new ADR.
- **Terms**: `GLOSSARY.md`. "task" only names pysentimiento's `task=` argument.
- **Order and done criteria**: `plans/migracion-monorepo.md`. The ADR wins when they disagree.

Code here follows Ousterhout's _A Philosophy of Software Design_: complexity is
whatever makes code hard to understand or change, and it grows one reasonable
change at a time. Agents copy the code beside their edit, so leave that code
worth copying.

### Design note

Before the first edit of a change that adds a module, file, export, parameter
or error, or that touches more than one module, write a design note, and
repeat it in the PR body:

- **Home**: the module that owns the knowledge you are changing (the service
  package and module ADR-0023 assigns), and the decision it hides. Extend it
  before you create another.
- **Reuse**: what already does part of the job, by file and symbol, or what
  you searched for.
- **Interface**: what callers must learn after the change. Prefer the version
  that keeps it the same or smaller.
- **Debt**: red flags in the code you touch (information leakage, temporal
  decomposition, pass-through, complexity pushed up, errors that need not
  exist, special-general mixture, overexposure, conjoined code, repetition),
  or "none seen".

### Debt

Much of this code was written by agents making locally reasonable changes.
When the code you touch shows a red flag:

- If your task would copy or extend it, stop before implementing and write a
  refactor proposal in the form the `design-review` skill gives. The developer
  chooses between the refactor and a tactical patch.
- Otherwise finish without copying the pattern, then end your reply with the
  refactor proposal and record it in a GitHub issue on
  `zanellig/voice-insights` labelled `design-debt`.

A refactor lands as its own commit or PR before the feature that needs it.
Run the `design-review` skill on your diff before you open a PR. For a new
interface, use `codebase-design` and design it twice; for a pattern the whole
project will follow, use `grill-architecture`.

### Checks

CI's `structure` job runs `ruff format --check`, `ruff check`, `lint-imports` and `scripts/check_file_length.py`; its `test` job runs `basedpyright` and `pytest`. Run each through `uv run` before you push. Fix what the checks report. When a line truly needs an exception, suppress it inline at that line with its reason; config only selects rules and names generated, vendored and build files.

In a new worktree, `uv run` creates that worktree's own `.venv`, and every check reads the worktree's code. To reuse the main checkout's `.venv` instead, run this once per shell from the root of `.worktrees/<branch>`:

```bash
export UV_PROJECT_ENVIRONMENT=../../.venv UV_NO_SYNC=1
export PYTHONPATH="$PWD/packages/contracts/src:$PWD/services/analyzer/src:$PWD/services/jobs-api/src"
```

Without `UV_NO_SYNC`, `uv run` points the main checkout's editable installs at the worktree. Without `PYTHONPATH`, `lint-imports` and the processes pytest starts read the main checkout's code. A branch that changes `uv.lock` needs its own `.venv`, so skip the exports there.

## Running models

Model weights (several GB) download on first load. Run anything that loads real models on Codespaces, RunPod or the RTX 3070 machine; locally, test with fake models.

## Conventions

- English in code, docstrings, API responses and `GLOSSARY.md`; Spanish in `plans/` and `docs/adr/`.
- Conventional Commits, one scope per commit.
- Tests live in a `tests/` folder beside the code they cover.

## Agent skills

### Issue tracker

GitHub Issues on `zanellig/voice-insights`, through `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage roles, plus service and risk labels; phases are milestones. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one root `GLOSSARY.md` and `docs/adr/`. See `docs/agents/domain.md`.
