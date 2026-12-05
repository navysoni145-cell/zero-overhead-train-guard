import os
import math
import queue
import pickle
import threading
import numpy as np


class ZeroOverheadNumPyGuard:
    """
    Zero-Overhead Training Resilience Guard using Pure NumPy.
    Features:
      1. Strict Model Attachment Guard (bina model attach kiye nahi chalega)
      2. O(1) EMA + Z-Score Loss/Grad Anomaly Detection & Rollback
      3. Two-Stage Asynchronous Atomic Checkpointing (RAM -> Background Thread -> Disk)
    """

    def __init__(
        self,
        ckpt_dir: str = "./numpy_checkpoints",
        z_threshold: float = 4.0,
        ema_alpha: float = 0.05,
        warmup_steps: int = 20,
        save_every: int = 100,
    ):
        self.ckpt_dir = ckpt_dir
        self.z_threshold = z_threshold
        self.ema_alpha = ema_alpha
        self.warmup_steps = warmup_steps
        self.save_every = save_every

        self._attached = False
        self.last_good_params = None
        self.last_good_opt_state = None

        self.ema_mean = None
        self.ema_var = 0.0
        self.valid_steps = 0

        self._ckpt_queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker_thread = None

    def _extract_arrays(self, tree):
        arrays = []
        if isinstance(tree, np.ndarray):
            arrays.append(tree)
        elif isinstance(tree, dict):
            for v in tree.values():
                arrays.extend(self._extract_arrays(v))
        elif isinstance(tree, (list, tuple)):
            for item in tree:
                arrays.extend(self._extract_arrays(item))
        return arrays

    def _clone_tree(self, tree):
        if isinstance(tree, np.ndarray):
            return tree.copy()
        if isinstance(tree, dict):
            return {k: self._clone_tree(v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [self._clone_tree(x) for x in tree]
        if isinstance(tree, tuple):
            return tuple(self._clone_tree(x) for x in tree)
        return tree

    def attach(self, params, opt_state):
        """Model ke initial NumPy params aur opt_state ko guard se attach karta hai."""
        arrays = self._extract_arrays(params)
        if not arrays:
            raise ValueError(
                "[NumPyGuard] Valid NumPy array params nahi mile! "
                "Please pass actual np.ndarray weights."
            )

        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.last_good_params = self._clone_tree(params)
        self.last_good_opt_state = self._clone_tree(opt_state)
        self._attached = True

        self._worker_thread = threading.Thread(
            target=self._checkpoint_worker, daemon=True
        )
        self._worker_thread.start()
        print("[NumPyGuard] Model attached. Zero-overhead resilience ACTIVE.")

    def _require_attached(self):
        if not self._attached:
            raise RuntimeError(
                "[NumPyGuard] Error: Guard kisi model se attach nahi hai! "
                "Pehle `guard.attach(params, opt_state)` call karein."
            )

    def _is_anomaly(self, loss_val: float, grad_norm_val: float) -> bool:
        if math.isnan(loss_val) or math.isinf(loss_val):
            return True
        if math.isnan(grad_norm_val) or math.isinf(grad_norm_val):
            return True

        if self.valid_steps >= self.warmup_steps and self.ema_mean is not None:
            std = math.sqrt(max(self.ema_var, 1e-8))
            z_score = (loss_val - self.ema_mean) / std
            if z_score > self.z_threshold:
                return True
        return False

    def _update_ema(self, loss_val: float):
        if self.ema_mean is None:
            self.ema_mean = loss_val
            self.ema_var = 0.0
        else:
            diff = loss_val - self.ema_mean
            self.ema_mean += self.ema_alpha * diff
            self.ema_var = (1.0 - self.ema_alpha) * (
                self.ema_var + self.ema_alpha * (diff ** 2)
            )
        self.valid_steps += 1

    def step_guard(self, step: int, loss, grad_norm, new_params, new_opt_state):
        """
        Har step ke baad call karein.
        Returns: (safe_params, safe_opt_state, rolled_back_bool)
        """
        self._require_attached()

        loss_val = float(loss)
        grad_val = float(grad_norm)

        if self._is_anomaly(loss_val, grad_val):
            print(
                f"[NumPyGuard] Step {step}: Anomaly detected "
                f"(loss={loss_val:.4f}, grad={grad_val:.4f}). Rolling back!"
            )
            return (
                self._clone_tree(self.last_good_params),
                self._clone_tree(self.last_good_opt_state),
                True,
            )

        self._update_ema(loss_val)
        self.last_good_params = self._clone_tree(new_params)
        self.last_good_opt_state = self._clone_tree(new_opt_state)

        if step > 0 and step % self.save_every == 0:
            self._trigger_async_checkpoint(step, new_params, new_opt_state)

        return new_params, new_opt_state, False

    def _trigger_async_checkpoint(self, step: int, params, opt_state):
        if self._ckpt_queue.full():
            return
        payload = (
            step,
            self._clone_tree(params),
            self._clone_tree(opt_state),
        )
        self._ckpt_queue.put_nowait(payload)

    def _checkpoint_worker(self):
        while not self._stop_event.is_set() or not self._ckpt_queue.empty():
            try:
                step, snap_params, snap_opt_state = self._ckpt_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            tmp_path = os.path.join(self.ckpt_dir, f"ckpt_step_{step}.tmp")
            final_path = os.path.join(self.ckpt_dir, "ckpt_latest.pkl")

            try:
                with open(tmp_path, "wb") as f:
                    pickle.dump(
                        {"step": step, "params": snap_params, "opt_state": snap_opt_state},
                        f,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, final_path)
            except Exception as e:
                print(f"[NumPyGuard] Async checkpoint failed at step {step}: {e}")
            finally:
                self._ckpt_queue.task_done()

    def close(self):
        if not self._attached:
            return
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join()
        self._attached = False
        print("[NumPyGuard] Detached cleanly.")


if __name__ == "__main__":
    print(
        "[NumPyGuard] Yeh standalone script nahi hai. "
        "Isko apne model training code mein import karein aur `guard.attach(params, opt_state)` call karein."
    )
