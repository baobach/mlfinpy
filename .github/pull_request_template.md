Closes #

## What changes

## Test-first evidence
<!-- Which tests were added or enabled first, and how they failed before the change (paste the failing summary line). Write "n/a" for docs/CI-only changes. -->

## Checklist
- [ ] Linked issue; branch named `<type>/<issue>-<slug>`
- [ ] Conventional commit messages (`feat:`, `fix:`, `test:`, `docs:`, `ci:`, `build:`, `refactor:`, `chore:`)
- [ ] `pytest` green locally (`OPENBLAS_NUM_THREADS=1`) and in CI
- [ ] `pre-commit run --all-files` clean
- [ ] Public API exported, docstrings in NumPy style with the literature reference
- [ ] Docs and `docs/Roadmap.rst` changelog updated if user-facing
- [ ] API mapping updated if a reference (mlfinlab) name was ported or renamed
