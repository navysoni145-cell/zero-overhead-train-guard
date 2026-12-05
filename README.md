# Zero-Overhead Training Resilience Guard (`zero-overhead-train-guard`)

A lightweight, NumPy-based resilience wrapper for neural network training loops. It prevents silent model divergence (`NaN`/`Inf` or sudden loss spikes) and checkpoint corruption while keeping per-step overhead low.

---

## Why This Exists

During training, two silent failure modes waste compute:
1. **Sudden Loss / Gradient Spikes (`NaN`, `Inf`, or bad batches):** A single unstable step can corrupt model weights and ruin convergence.
2. **Blocking or Corrupted Checkpoints:** Synchronous disk writes stall training loops, while mid-write crashes leave half-written, unreadable checkpoint files.

This guard handles both using **O(1) online statistics** and **two-stage asynchronous atomic I/O**—without heavy per-step string/token scanning or blocking the main training loop.

---

## Key Features

- **Strict Model Attachment Guard:** Refuses to run standalone; activates only when explicitly attached to valid NumPy model parameters and optimizer states (`guard.attach(params, opt_state)`).
- **O(1) EMA + Z-Score Anomaly Detection:** Tracks Exponential Moving Average ($\mu$) and running variance ($\sigma^2$) of loss/gradient norms in microseconds, triggering instant rollback when $z > \text{threshold}$ or `NaN`/`Inf` occurs.
- **Instant State Rollback:** Reverts parameters and optimizer states to the last verified healthy step before bad updates propagate.
- **Two-Stage Asynchronous Atomic Checkpointing:**
  - *Stage 1:* Clones state into a bounded queue without blocking the main loop.
  - *Stage 2:* Background worker thread writes to a temporary file (`.tmp`), calls `os.fsync()`, and executes an atomic `os.replace()` to `ckpt_latest.pkl`.

---

## Quickstart

```python
import numpy as np
from train_guard import ZeroOverheadNumPyGuard

# 1. Initialize model weights and optimizer state
params = {"W": np.random.randn(16, 4).astype(np.float32), "b": np.zeros(4, dtype=np.float32)}
opt_state = {"vW": np.zeros_like(params["W"]), "vb": np.zeros_like(params["b"])}

# 2. Attach guard to the model
guard = ZeroOverheadNumPyGuard(
    ckpt_dir="./numpy_checkpoints",
    z_threshold=3.5,
    warmup_steps=10,
    save_every=20,
)
guard.attach(params, opt_state)

# 3. Wrap each training step
for step in range(1, 51):
    # ... forward, loss, backward, candidate update ...
    params, opt_state, rolled_back = guard.step_guard(
        step=step,
        loss=loss,
        grad_norm=grad_norm,
        new_params=cand_params,
        new_opt_state=cand_opt_state,
    )

# 4. Flush pending checkpoints and detach cleanly
guard.close()ng checkpoints and detach cleanly
guard.close()
