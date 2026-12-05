# Proposed boundary recovery checkpoint — disabled in segment-001

Keep the hard 1,800-second supervisor limit. At the first completed optimizer boundary after 1,500 seconds, request one full recovery checkpoint and a clean stop. Leave five minutes for the current step, serialization, integrity verification and shutdown. The hard safety monitor remains authoritative if that reserve proves insufficient.

This is a recovery save, not a validation event: do not call validation, change its 50-step schedule, update best-validation selection, or reset the learning-rate horizon. Store adapter, optimizer, scheduler, RNG, Trainer state and a continuation sidecar with the plan cursor, exposure counts, validation history, best loss and early-stop counter. Capture/restore RNG around the whole save and verification path. Only completed optimizer boundaries qualify; partial gradients are not silently discarded as a completed step.

Retain at most three recovery checkpoints and one protected best-validation checkpoint, with one extra directory for the temporary write/copy. Existing checkpoint budgets allow this five-copy peak; a sidecar adds only a few KiB. Never rotate a protected source checkpoint from a prior namespace. Hash and validate the temporary checkpoint before promoting it.

The original checkpoint-50 plus best-copy writes occupied roughly 3.30 seconds of sampled checkpoint growth; that observation includes the existing reload/evaluation work and is not an isolated disk-throughput benchmark. A future boundary save should measure its own duration and bytes. A five-minute reserve is conservative against that observation, but is not a guarantee under storage stalls or an unusually long optimizer step.

This avoids frequent writes: at most one additional end-of-segment checkpoint, rather than every N updates. The pure eligibility function is CPU-tested in `config/resume_contract.py`; it is not connected to the active callbacks. Segment-001 retains only the authorized scheduled save/validation at global step100. Enabling the proposal later requires approval of that execution-policy change.
