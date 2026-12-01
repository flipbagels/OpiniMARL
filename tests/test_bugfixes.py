"""Regression tests for numerical-stability and shape bugs.

Run from the repository root with:

    python -m pytest tests/test_bugfixes.py

Each test reproduces a bug on the unpatched code and passes once fixed.
"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from opinimarl.environments import NetworkBinary
from opinimarl.eval import make_evaluate, make_evaluate_nash_test
from opinimarl.graphs import make_graph
from opinimarl.graphs.generate import barabasi_albert
from opinimarl.models import ActorCriticRNNAttention, ScannedRNN
from opinimarl.utils import batchify_dict
from opinimarl.wrappers import NetworkBinaryLogWrapper

KEY = jax.random.PRNGKey(0)


def _env_kwargs(max_steps):
    return {
        "max_steps": max_steps,
        "null_action": True,
        "sigma": 1.7,
        "p_signal": 1.0,
        "expert_agents": [],
        "extra_info": False,
    }


def _dense_obs(num_agents, batch):
    return {
        "agent_id": jnp.tile(jnp.arange(num_agents), batch // num_agents)[None, :],
        "private_signal": jnp.zeros((1, batch)),
        "neighbourhood_outputs": jnp.full((1, batch, num_agents), 3, dtype=jnp.int32),
    }


def test_entropy_is_finite_and_normalised_over_expressed_opinions():
    """Waiting agents (action 2) must not enter the opinion distribution.

    Averaging actions over {0, 1, 2} makes p1 > 1 and p0 = 1 - p1 negative,
    so Categorical(probs=[p0, p1]).entropy() is NaN whenever an agent waits.
    """
    adj, _ = make_graph("fixed_edge", 4, seed=0, num_edges=4)
    env = NetworkBinary(graph_adj=adj, null_action=True, max_steps=2)
    _, state = env.reset(KEY, (1.0, 1.0))

    # Every agent waits: no expressed opinion, entropy must still be finite.
    actions = {a: jnp.array(2) for a in env.agents}
    _, _, _, _, info = env.step(KEY, state, actions)
    assert np.isfinite(np.asarray(info["entropy"]))

    # Two expressed opinions (one 0, one 1) and two waiting agents: the
    # distribution over expressed opinions is uniform -> entropy log(2).
    actions = {a: jnp.array(v) for a, v in zip(env.agents, [0, 1, 2, 2])}
    _, _, _, _, info = env.step(KEY, state, actions)
    assert np.isfinite(np.asarray(info["entropy"]))
    np.testing.assert_allclose(np.asarray(info["entropy"]), np.log(2.0), atol=1e-6)

    # Without the null action the behaviour is unchanged: mean over {0, 1}.
    env2 = NetworkBinary(graph_adj=adj, null_action=False, max_steps=2)
    _, state2 = env2.reset(KEY, (1.0, 1.0))
    actions = {a: jnp.array(v) for a, v in zip(env2.agents, [0, 1, 1, 0])}
    _, _, _, _, info2 = env2.step(KEY, state2, actions)
    np.testing.assert_allclose(np.asarray(info2["entropy"]), np.log(2.0), atol=1e-6)


def _layer_norm_ref(x, bias):
    """flax LayerNorm(use_scale=False) with the default epsilon=1e-5."""
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + 1e-5) + bias


def test_layer_norm_normalises_each_heads_hidden_activation():
    """The actor/critic/belief heads must normalise their own hidden layer.

    With fc_dim_size != gru_hidden_size the actor head's LayerNorm is
    observable: it must act on the actor hidden activation (gru_hidden_size),
    not on the shared embedding (fc_dim_size). The same holds for the critic
    and belief heads, checked numerically against their Dense outputs.
    """
    num_agents, fc_dim, gru_dim = 4, 8, 6
    network = ActorCriticRNNAttention(
        action_dim=3, num_agents=num_agents, agent_id_num_bits=2,
        fc_dim_size=fc_dim, gru_hidden_size=gru_dim, use_layer_norm=True,
        use_rnn=False, use_centralised_logic=False, attention_d=4,
    )
    obs = _dense_obs(num_agents, num_agents)
    dones = jnp.zeros((1, num_agents), dtype=bool)
    hidden = ScannedRNN.initialize_carry(num_agents, gru_dim)
    with contextlib.redirect_stdout(io.StringIO()):
        params = network.init(KEY, hidden, (obs, dones))
        filt = lambda mdl, name: isinstance(mdl, (nn.Dense, nn.LayerNorm)) and name == "__call__"
        _, captured = network.apply(params, hidden, (obs, dones), capture_intermediates=filt)
    inter = captured["intermediates"]

    def out(name):
        value = inter[name]["__call__"]
        return value[0] if isinstance(value, (list, tuple)) else value

    # (LayerNorm module, the Dense whose output it must normalise)
    heads = [
        ("LayerNorm_2", "Dense_2"),            # actor hidden
        ("LayerNorm_3", "Dense_4"),            # critic hidden
        ("BeliefHead_LayerNorm", "BeliefHead_0"),  # belief hidden
    ]
    for ln_name, dense_name in heads:
        ln_out, dense_out = out(ln_name), out(dense_name)
        assert ln_out.shape == dense_out.shape, (
            f"{ln_name} normalises a tensor of shape {ln_out.shape}, "
            f"expected the hidden activation {dense_name} of shape {dense_out.shape}"
        )
        bias = params["params"][ln_name]["bias"]
        np.testing.assert_allclose(
            np.asarray(ln_out), np.asarray(_layer_norm_ref(dense_out, bias)),
            atol=1e-5, err_msg=f"{ln_name} does not normalise {dense_name}",
        )


def _nash_cfg(with_nn_section):
    cfg = {
        "env": {
            "NUM_AGENTS": 4, "AGENT_ID_NUM_BITS": 2, "MAX_STEPS": 2,
            "GRAPH": "fixed_edge", "GRAPH_KWARGS": {"seed": 0, "num_edges": 4},
            "ENV_KWARGS": _env_kwargs(2),
        },
        "train": {"NUM_ENVS": 3, "local_nash": {"SELECTED_AGENTS": [0]}},
        "eval": {"NUM_ENVS": 2, "NUM_EPISODES": 2, "OTHER_PLAY": True},
        "NN_KWARGS": {
            "fc_dim_size": 8, "gru_hidden_size": 8, "use_layer_norm": True,
            "attention_d": 4, "use_centralised_logic": False,
            "use_rnn": True, "use_agent_ids": True,
        },
    }
    if with_nn_section:
        cfg["nn"] = {"GRU_HIDDEN_SIZE": 8}
    return OmegaConf.create(cfg)


def _nash_params(cfg):
    num_agents = cfg.env.NUM_AGENTS
    network = ActorCriticRNNAttention(
        action_dim=3, num_agents=num_agents,
        agent_id_num_bits=cfg.env.AGENT_ID_NUM_BITS, **cfg.NN_KWARGS,
    )
    batch = cfg.eval.NUM_ENVS  # one selected agent
    obs = _dense_obs(num_agents, batch)
    obs["agent_id"] = jnp.zeros((1, batch), dtype=jnp.int32)
    dones = jnp.zeros((1, batch), dtype=bool)
    hidden = ScannedRNN.initialize_carry(batch, cfg.NN_KWARGS.gru_hidden_size)
    with contextlib.redirect_stdout(io.StringIO()):
        return network.init(KEY, hidden, (obs, dones))


def test_nash_evaluate_with_distinct_train_and_eval_num_envs():
    """The Nash-test evaluation batches by eval.NUM_ENVS, not train.NUM_ENVS.

    With the shipped defaults (train.NUM_ENVS=20, eval.NUM_ENVS=10) the
    observation reshapes crash because they use train.NUM_ENVS.
    """
    cfg = _nash_cfg(with_nn_section=True)
    params = _nash_params(cfg)
    evaluate = make_evaluate_nash_test(cfg)

    _, metrics = evaluate(KEY, params, params, 1.0)
    assert metrics.rewards.shape == (2, 2, 4)
    assert metrics.rewards_0.shape == (2, 2, 1)

    _, metrics_jit = jax.jit(evaluate)(KEY, params, params, 1.0)
    assert metrics_jit.rewards.shape == (2, 2, 4)


def test_nash_evaluate_reads_gru_hidden_size_from_nn_kwargs():
    """The carry size comes from NN_KWARGS, like every other train/eval path.

    The shipped config.yaml has no `nn` section, so reading
    cfg.nn.GRU_HIDDEN_SIZE raises before the evaluation even starts.
    """
    cfg = _nash_cfg(with_nn_section=False)
    params = _nash_params(cfg)
    evaluate = make_evaluate_nash_test(cfg)
    _, metrics = evaluate(KEY, params, params, 1.0)
    assert metrics.rewards.shape == (2, 2, 4)


def _eval_cfg(use_centralised_logic):
    return OmegaConf.create({
        "env": {
            "NUM_AGENTS": 4, "AGENT_ID_NUM_BITS": 2, "MAX_STEPS": 1,
            "GRAPH": "fixed_edge", "GRAPH_KWARGS": {"seed": 0, "num_edges": 3},
            "ENV_KWARGS": _env_kwargs(1),
        },
        "eval": {"NUM_ENVS": 2, "NUM_EPISODES": 2, "OTHER_PLAY": False},
        "NN_KWARGS": {
            "fc_dim_size": 8, "gru_hidden_size": 8, "use_layer_norm": True,
            "attention_d": 4, "use_centralised_logic": use_centralised_logic,
            "use_rnn": True, "use_agent_ids": True,
        },
    })


def _eval_params(cfg, senders, receivers):
    num_agents = cfg.env.NUM_AGENTS
    batch = num_agents * cfg.eval.NUM_ENVS
    network = ActorCriticRNNAttention(
        action_dim=3, num_agents=num_agents,
        agent_id_num_bits=cfg.env.AGENT_ID_NUM_BITS,
        senders=senders, receivers=receivers, **cfg.NN_KWARGS,
    )
    obs = _dense_obs(num_agents, batch)
    dones = jnp.zeros((1, batch), dtype=bool)
    hidden = ScannedRNN.initialize_carry(batch, cfg.NN_KWARGS.gru_hidden_size)
    flips = jnp.zeros((1, batch), dtype=jnp.int32)
    with contextlib.redirect_stdout(io.StringIO()):
        return network.init(KEY, hidden, (obs, dones), flips, sow_attention=True)


def test_edge_list_attention_weights_scatter_to_dense_grid():
    """Edge-list attention weights must be scattered, not reshaped.

    With use_centralised_logic=True the attention tensor is (t, num_envs, L)
    over the edge list (here L = 2*3 + 4 self-loops = 10), so reshaping it to
    (num_agents, num_envs, -1) crashes whenever L is not a multiple of
    num_agents. The averaged weights must land on the (receiver, sender)
    entries of the dense grid instead. The dense path is checked unchanged.
    """
    cfg = _eval_cfg(use_centralised_logic=True)
    adj, _ = make_graph(cfg.env.GRAPH, cfg.env.NUM_AGENTS, **cfg.env.GRAPH_KWARGS)
    graph_with_self_loops = adj + jnp.eye(cfg.env.NUM_AGENTS, dtype=jnp.int32)
    receivers, senders = jnp.nonzero(graph_with_self_loops)
    receivers = receivers.astype(jnp.int32)
    senders = senders.astype(jnp.int32)
    params = _eval_params(cfg, senders, receivers)

    _, metrics = make_evaluate(cfg)(KEY, params, 1.0)
    attn = np.asarray(metrics.attn_weights)
    assert attn.shape == (4, 4)
    assert np.isfinite(attn).all()

    # Recompute the first step's attention independently and scatter it.
    env = NetworkBinaryLogWrapper(NetworkBinary(
        graph_adj=adj, alpha=1.0, q=None, r=None, **cfg.env.ENV_KWARGS))
    rng, _rng = jax.random.split(KEY)
    reset_rng = jax.random.split(_rng, cfg.eval.NUM_ENVS)
    obs, _ = jax.vmap(env.reset, in_axes=(0, None))(reset_rng, (1.0, 1.0))
    obs_batch = batchify_dict(obs, env.agents)
    batch = cfg.env.NUM_AGENTS * cfg.eval.NUM_ENVS
    ac_in = (
        jax.tree.map(lambda x: x[np.newaxis, :], obs_batch),
        jnp.zeros((1, batch), dtype=bool),
    )
    network = ActorCriticRNNAttention(
        action_dim=3, num_agents=cfg.env.NUM_AGENTS,
        agent_id_num_bits=cfg.env.AGENT_ID_NUM_BITS,
        senders=senders, receivers=receivers, **cfg.NN_KWARGS,
    )
    hidden = ScannedRNN.initialize_carry(batch, cfg.NN_KWARGS.gru_hidden_size)
    flips = jnp.zeros((1, batch), dtype=jnp.int32)
    with contextlib.redirect_stdout(io.StringIO()):
        _, attn_weights = network.apply(params, hidden, ac_in, flips, sow_attention=True)
    expected = np.zeros((4, 4))
    mean_edges = np.asarray(attn_weights.squeeze(0).mean(axis=0))
    expected[np.asarray(receivers), np.asarray(senders)] = mean_edges
    # MAX_STEPS=1 and NUM_LOOPS=1: the running average is exactly this step.
    np.testing.assert_allclose(attn, expected, atol=1e-6)

    # Dense attention path is unchanged: rows are softmax-normalised.
    cfg_dense = _eval_cfg(use_centralised_logic=False)
    params_dense = _eval_params(cfg_dense, senders, receivers)
    _, metrics_dense = make_evaluate(cfg_dense)(KEY, params_dense, 1.0)
    attn_dense = np.asarray(metrics_dense.attn_weights)
    assert attn_dense.shape == (4, 4)
    np.testing.assert_allclose(attn_dense.sum(axis=1), np.ones(4), atol=1e-5)


def _is_connected(adj):
    n = adj.shape[0]
    reach = np.linalg.matrix_power(np.eye(n, dtype=int) + adj, n)
    return bool((reach > 0).all())


def test_barabasi_albert_m1_attachment_probabilities_are_defined():
    """The default m=1 must not divide by a zero degree sum.

    A one-node initial clique has no edges, so the first preferential
    attachment step computes 0/0. JAX's NaN debugger (eager mode, so the
    scan body is checked) flags the division; the resulting graph must be
    a valid tree. The m >= 2 path is checked unchanged.
    """
    jax.config.update("jax_debug_nans", True)
    try:
        with jax.disable_jit():
            adj = np.asarray(barabasi_albert(8))
    finally:
        jax.config.update("jax_debug_nans", False)

    assert np.isfinite(adj).all()
    np.testing.assert_array_equal(adj, adj.T)
    np.testing.assert_array_equal(np.diag(adj), np.zeros(8))
    assert adj.sum() // 2 == 7  # a tree on 8 nodes
    assert _is_connected(adj)

    # m >= 2 keeps the fully connected initial clique: m*(n-m) + m*(m-1)/2 edges.
    adj3 = np.asarray(barabasi_albert(10, m=3))
    assert np.isfinite(adj3).all()
    np.testing.assert_array_equal(adj3, adj3.T)
    np.testing.assert_array_equal(np.diag(adj3), np.zeros(10))
    assert adj3.sum() // 2 == 3 * 7 + 3
    assert _is_connected(adj3)
