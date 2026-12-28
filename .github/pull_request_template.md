## Summary

<!-- What problem does this solve for users? State the expected behavior and scope. -->

## Before and after

<!-- Compare the previous behavior with this change. Distinguish the main branch from any intermediate build. -->

| Area | Previous behavior | New behavior |
| --- | --- | --- |
| | | |

## Signal quality and performance

<!-- Omit irrelevant rows. For non-media changes, a sentence on impact is enough. -->
<!-- Use matching inputs and settings. Describe any speed, memory, size or quality trade-offs. -->

- **Setup** — Input format, resolution and frame rate, tone, model, precision, backend and encoder.
- **Signal** — Reference or test pattern, decoded pixels, HDR10 metadata, frame timing and audio sync.
- **Performance** — Hardware, warm-up, repetitions, end-to-end time or fps, peak RAM and GPU memory.

## Validation

<!-- List reproducible checks and results. Identify skipped tests, simulated paths and untested hardware. -->

| Check | Environment and result |
| --- | --- |
| Regression tests, lint and wheel | |
| CLI, GUI or end-to-end conversion | |
| GitHub Actions | See the checks for the latest commit. |

## Review and rollout

<!-- Include the base commit, tested and reviewed tree IDs when available, and how findings were resolved. -->
<!-- Describe compatibility, remaining risks and how to revert or disable the change. -->

- [ ] I checked the diff for unrelated changes, private media, credentials, local paths and generated artifacts.
- [ ] I recorded independent test and review results for the final changes.
- [ ] I documented any remaining limitations and manual checks.
