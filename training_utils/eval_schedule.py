"""Evaluate and save on an explicit step schedule instead of a fixed interval.

Example: first_steps=[300], every=900 evaluates at 300, 900, 1800, ... and at the last step
(step 0 is scored by BandWERCallback.on_train_begin). Checkpoints follow the same steps so each
eval has a matching checkpoint. Runs after Trainer's DefaultFlowCallback, so it overrides the
eval_steps / save_steps decisions.
"""

from collections.abc import Iterable
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


class EvalScheduleCallback(TrainerCallback):
    def __init__(self, first_steps: Iterable[int], every: int) -> None:
        if every <= 0:
            raise ValueError(f"every must be positive, got {every}")
        self._first_steps = frozenset(int(step) for step in first_steps)
        self._every = every

    def is_scheduled(self, step: int, max_steps: int) -> bool:
        return step > 0 and (
            step in self._first_steps or step % self._every == 0 or step == max_steps
        )

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        scheduled = self.is_scheduled(state.global_step, state.max_steps)
        control.should_evaluate = scheduled
        control.should_save = scheduled
        return control
