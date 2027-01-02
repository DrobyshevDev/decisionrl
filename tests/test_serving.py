"""Tests for policy export (ONNX / TorchScript) and the FastAPI server."""

import numpy as np
import pytest

from decisionrl.algorithms import PPO, SAC, QLearning
from decisionrl.envs import CartPole, GridWorld, PointMass
from decisionrl.serving import (
    OnnxPolicy,
    build_policy_module,
    export_json,
    export_onnx,
    export_torchscript,
)


def _json_forward(meta, obs):
    """Reproduce the browser demo's pure-matmul forward from an export_json file."""
    x = np.asarray(obs, dtype=np.float64)
    layers = meta["layers"]
    for i, layer in enumerate(layers):
        x = np.asarray(layer["w"]) @ x + np.asarray(layer["b"])
        if i < len(layers) - 1:
            x = np.tanh(x) if meta["activation"] == "tanh" else np.maximum(x, 0.0)
    return int(np.argmax(x))


def test_onnx_export_matches_discrete_agent(tmp_path, quiet_logger):
    agent = PPO(CartPole(), n_steps=64, n_epochs=1, seed=0, logger=quiet_logger)
    agent.learn(128)
    policy = OnnxPolicy(export_onnx(agent, str(tmp_path / "ppo.onnx")))
    assert policy.discrete
    for s in range(20):
        obs, _ = CartPole().reset(seed=s)
        assert policy.predict(obs) == agent.predict(obs, deterministic=True)


def test_onnx_export_matches_continuous_agent(tmp_path, quiet_logger):
    agent = SAC(PointMass(), learning_starts=50, batch_size=16, seed=0, logger=quiet_logger)
    agent.learn(150)
    policy = OnnxPolicy(export_onnx(agent, str(tmp_path / "sac.onnx")))
    assert not policy.discrete
    for s in range(10):
        obs, _ = PointMass().reset(seed=s)
        np.testing.assert_allclose(
            policy.predict(obs), np.asarray(agent.predict(obs, deterministic=True)), atol=1e-4
        )


def test_torchscript_export_loads_and_runs(tmp_path, quiet_logger):
    """The TorchScript path, where this PyTorch still has one.

    Skipped rather than removed: the export works unchanged on every torch
    before 2.16, and silently dropping the test would leave that half of the
    users uncovered. `test_torchscript_export_says_what_to_use_instead` covers
    the other half.
    """
    import torch

    from decisionrl.serving.export import HAS_TORCHSCRIPT

    if not HAS_TORCHSCRIPT:
        pytest.skip(f"torch {torch.__version__} removed torch.jit.trace (2.16)")

    agent = SAC(PointMass(), learning_starts=50, batch_size=16, seed=0, logger=quiet_logger)
    agent.learn(120)
    path = export_torchscript(agent, str(tmp_path / "sac.ts"))
    module = torch.jit.load(path)
    action = module(torch.zeros(1, 2)).detach().numpy()
    assert action.shape == (1, 2) and np.all(np.isfinite(action))


def test_torchscript_export_says_what_to_use_instead(tmp_path, quiet_logger, monkeypatch):
    """Where TorchScript is gone, say so and name the way out.

    `torch>=1.13` has no upper bound, so CI installs whatever is current and
    this is the half of that range users are on now. What it used to do was
    raise `AttributeError: module 'torch.jit' has no attribute 'trace'` from
    inside torch, which says nothing about what to do and which nobody saw for
    six weeks, because CI last ran on the default branch on 17 November.

    The flag is patched rather than the torch version, so this runs the same on
    both sides of 2.16.
    """
    from decisionrl.serving import export as export_module

    monkeypatch.setattr(export_module, "HAS_TORCHSCRIPT", False)

    agent = SAC(PointMass(), learning_starts=50, batch_size=16, seed=0, logger=quiet_logger)
    with pytest.raises(RuntimeError, match="export_onnx"):
        export_module.export_torchscript(agent, str(tmp_path / "sac.ts"))


def test_export_json_matches_agent(tmp_path, quiet_logger):
    import json

    agent = PPO(CartPole(), n_steps=64, n_epochs=1, seed=0, logger=quiet_logger)
    agent.learn(128)
    path = export_json(agent, str(tmp_path / "policy.json"))
    with open(path) as f:
        meta = json.load(f)
    assert meta["obs_dim"] == 4 and len(meta["layers"]) == 3
    # the JSON-matmul forward (what the browser demo runs) matches the agent
    for s in range(20):
        obs, _ = CartPole().reset(seed=s)
        assert _json_forward(meta, obs) == agent.predict(obs, deterministic=True)


def test_export_rejects_unsupported_agent():
    agent = QLearning(GridWorld(rows=3, cols=3), seed=0)
    with pytest.raises(TypeError):
        build_policy_module(agent)


def test_fastapi_server_serves_predictions(tmp_path, quiet_logger):
    from fastapi.testclient import TestClient

    from decisionrl.serving import create_app

    agent = PPO(CartPole(), n_steps=64, n_epochs=1, seed=0, logger=quiet_logger)
    agent.learn(128)
    model_path = export_onnx(agent, str(tmp_path / "ppo.onnx"))
    client = TestClient(create_app(model_path))

    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/info").json()
    assert info["obs_dim"] == 4 and info["action_type"] == "discrete"

    obs, _ = CartPole().reset(seed=0)
    resp = client.post("/predict", json={"observation": obs.tolist()})
    assert resp.status_code == 200
    assert resp.json()["action"] in (0, 1)

    bad = client.post("/predict", json={"observation": [0.0, 0.0]})  # wrong length
    assert bad.status_code == 422
