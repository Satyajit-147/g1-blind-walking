"""Run mjlab's `train` command, but stop cleanly at a wall-clock deadline.

Kaggle kills a session at 12 hours and a killed session may lose its outputs.
This wrapper lets training end on its own before that: after each PPO
iteration it checks the clock, and once TRAIN_DEADLINE (unix time) has passed
it saves a final checkpoint (which also exports the ONNX policy) and returns
normally, so the notebook can go on to zip the results.

If TASKS_PATH is set, the folder it names is put on the Python path and the
`humanoid_task` package inside it is imported, which registers our own tasks
(for example Humanoid-Blind-Flat-G1) next to mjlab's.

Usage (same arguments as mjlab's `train`):
  TRAIN_DEADLINE=<unix time> [TASKS_PATH=<repo folder>] python train_with_deadline.py <task> [--flags ...]
"""

import os
import sys
import time

from mjlab.rl.runner import MjlabOnPolicyRunner

DEADLINE = float(os.environ.get("TRAIN_DEADLINE", "inf"))


class _DeadlineReached(Exception):
  pass


_original_learn = MjlabOnPolicyRunner.learn


def _learn_with_deadline(self, *args, **kwargs):
  original_log = self.logger.log

  def log_then_check_clock(*log_args, **log_kwargs):
    original_log(*log_args, **log_kwargs)
    if time.time() > DEADLINE:
      it = log_kwargs["it"]
      if self.logger.writer is not None:
        self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
        self.logger.writer.flush()
      print(f"[deadline] Time limit reached at iteration {it}. "
            f"Saved model_{it}.pt and stopped.", flush=True)
      raise _DeadlineReached

  self.logger.log = log_then_check_clock
  try:
    _original_learn(self, *args, **kwargs)
  except _DeadlineReached:
    pass


MjlabOnPolicyRunner.learn = _learn_with_deadline

if __name__ == "__main__":
  if os.environ.get("TASKS_PATH"):
    sys.path.insert(0, os.environ["TASKS_PATH"])
    import humanoid_task  # noqa: F401

  from mjlab.scripts.train import main

  sys.exit(main())
