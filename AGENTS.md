# Local experiment rules

- Read README.md and reports/results.md before changing training or routing.
- Dataset rows are AI-authored synthetic scenarios, not customer records or real company facts.
- Keep complete scenario families and conversations in a single partition.
- Train reads train/validation/calibration only. Never select checkpoints or thresholds using test/challenge.
- Preserve fixed schema and option order retrieve/skip/clarify for exported checkpoints.
- Use the project .venv and PYTHONPATH=src. MPS availability must be checked in the host context.
- Run relevant unittest checks and a real checkpoint smoke test after changing runtime/API code.
- Report actual device, precision, data scope and warm/cold timing separately.
- Do not publish, deploy remotely, call paid APIs or alter parent project services without authorization.
