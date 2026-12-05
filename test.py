import numpy as np
from solver import ZeroOverheadNumPyGuard

# 1. Dummy data aur chhota NumPy model (CPU friendly size)
rng = np.random.default_rng(42)
X = rng.normal(size=(64, 16)).astype(np.float32)
true_w = rng.normal(size=(16, 4)).astype(np.float32)
Y = X @ true_w

params = {
    "W": rng.normal(scale=0.1, size=(16, 4)).astype(np.float32),
    "b": np.zeros((4,), dtype=np.float32),
}
opt_state = {
    "vW": np.zeros_like(params["W"]),
    "vb": np.zeros_like(params["b"]),
}

# 2. Guard ko initialize aur model se ATTACH karein
guard = ZeroOverheadNumPyGuard(
    ckpt_dir="./ckpts",
    z_threshold=3.5,
    warmup_steps=10,
    save_every=20,
)
guard.attach(params, opt_state)

lr = 0.02

# 3. Training loop
for step in range(1, 51):
    # Forward pass & MSE loss
    pred = X @ params["W"] + params["b"]
    diff = pred - Y
    loss = float(np.mean(diff ** 2))

    # Step 25 par sudden spike simulate kar rahe hain (test ke liye)
    if step == 25:
        loss = 9999.0

    # Gradients aur candidate new params
    grad_W = (2.0 / X.shape[0]) * (X.T @ diff)
    grad_b = (2.0 / X.shape[0]) * np.sum(diff, axis=0)
    grad_norm = float(np.sqrt(np.sum(grad_W ** 2) + np.sum(grad_b ** 2)))

    cand_params = {
        "W": params["W"] - lr * grad_W,
        "b": params["b"] - lr * grad_b,
    }
    cand_opt_state = {
        "vW": 0.9 * opt_state["vW"] + 0.1 * grad_W,
        "vb": 0.9 * opt_state["vb"] + 0.1 * grad_b,
    }

    # 4. Guard check: anomaly aaye toh purane safe params/opt_state wapas milenge
    params, opt_state, rolled_back = guard.step_guard(
        step=step,
        loss=loss,
        grad_norm=grad_norm,
        new_params=cand_params,
        new_opt_state=cand_opt_state,
    )

    if step in (1, 20, 25, 26, 40, 50):
        print(f"Step {step:02d} | loss={loss:.4f} | rolled_back={rolled_back}")

# 5. Clean shutdown
guard.close()
