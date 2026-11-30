"""Exercise the masking boundary, PPO collection/replay and frozen evaluation."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from business_graph_summary_v1 import admission, learner
from business_graph_summary_v1.c_features import FEATURE_NAMES
from business_graph_summary_v1.features_cache import SummaryFeatureCache
from business_graph_summary_v1.models import Actor, MaterialCostCritic, digest
from business_graph_summary_v1.test_learner import synthetic_batch
from business_graph_summary_v1.test_support import business_state, graph_state, tensor
from grade_commitment_ppo_v1.test_features import fifo_state
from single_critic_task_query_v1.features_cache import immutable
from business_graph_summary_campaign_v1.plan_io import sha

from . import models
from .runtime import runtime_scope, source_files


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _model_config():
    return dict(candidate_id='s01_BG128', seed=373, ablation_variant=models.VARIANT,
                ablation_contract=models.architecture_contract(models.VARIANT),
                feature_config=models.feature_config_for(models.VARIANT),
                network=models.ACTOR_SPECS[models.VARIANT], memory_critic=models.CRITIC_SPECS[models.VARIANT])


def _inputs():
    state = business_state()
    state[0:2] = [7056 / 28800, 1 - 7056 / 28800]
    state[3] = 144 / 7200
    state[19] = 0
    rows = np.stack([fifo_state(state, [(200, .30), (300, .15)]),
                     fifo_state(state, [(300, .15), (200, .30)])])
    cache = SummaryFeatureCache(rows, feature_config=models.feature_config_for(models.VARIANT))
    return tensor(rows), cache.prefix()


@pytest.mark.parametrize('factory,full_type,branch,count', [
    (models.actor_from_config, Actor, 'summary_task_encoder', 260481),
    (models.critic_from_config, MaterialCostCritic, 'summary_encoder', 185297),
])
def test_only_the_forty_projection_columns_change_after_certification(factory, full_type, branch, count):
    config = _model_config()
    model = factory(config)
    full = full_type(pair_seed=config['seed'])
    all_parameters = dict(full.named_parameters())
    assert sum(value.numel() for value in model.parameters()) == count
    assert set(all_parameters) == dict(model.named_parameters()).keys()
    assert all(torch.equal(value, all_parameters[name]) for name, value in model.named_parameters())

    states, prefix = _inputs()
    inputs = []
    hook = getattr(model, branch)[0].register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    try:
        result, details = model(states, prefix, diagnostic=True)
    finally:
        hook.remove()
    full_result, original = full(states, prefix, diagnostic=True)
    # Feature-name oracle is independent of the numerical slices used by the model.
    removed = [i for i, name in enumerate(FEATURE_NAMES) if name.startswith(('current.', 'next.'))
               and name not in ('next.active', 'current.duration', 'current.capacity',
                                'next.duration', 'next.capacity')]
    assert len(removed) == 40
    consumed, = inputs
    expected = torch.tensor(prefix.features.copy())[:, :consumed.shape[1]]
    assert not torch.equal(expected[0, removed], expected[1, removed])
    expected[:, removed] = 0
    assert torch.equal(consumed, expected)
    assert torch.equal(consumed[0], consumed[1])
    for key in ('z0', 'h1', 'h2', 'raw_context', 'quantity_pools', 'candidate_dump_ids', 'current_summary'):
        assert torch.equal(details[key], original[key]), key
    assert not torch.equal(details['z0'][0, 13], details['z0'][1, 13])  # raw ordered FIFO at Dump0
    if branch == 'summary_task_encoder':
        assert torch.equal(details['action_summary'], original['action_summary'])
        assert torch.equal(torch.isneginf(result), ~states[:, 19:23].bool())
    else:
        assert torch.equal(model(tensor(graph_state(terminal=True))), torch.zeros(1))

    # Intervening manually in Full at the same physical boundary reproduces
    # every score/value. The unmodified Full distinguishes these inputs.
    def oracle(_, args):
        values = args[0].clone()
        values[:, removed] = 0
        return (values,)

    hook = getattr(full, branch)[0].register_forward_pre_hook(oracle)
    try:
        assert torch.equal(result, full(states, prefix))
    finally:
        hook.remove()
    assert not torch.equal(result, full_result)
    result[torch.isfinite(result)].sum().backward()
    grad = getattr(model, branch)[0].weight.grad
    assert torch.count_nonzero(grad[:, removed]) == 0 and torch.count_nonzero(grad) > 0

    # A changed masked field must still fail the byte certificate.
    changed = prefix.features.copy()
    changed[:, removed[0]] += 1
    with pytest.raises(ValueError, match='byte certificate'):
        model(states, replace(prefix, features=immutable(changed)))
    with pytest.raises(ValueError, match='current raw observation'):
        model(states.flip(0), prefix)
    with pytest.raises(ValueError, match='incompatible checkpoint'):
        model.load_state_dict(full.state_dict())
    with pytest.raises(ValueError, match='incompatible checkpoint'):
        full.load_state_dict(model.state_dict())


def test_runtime_ppo_update_restore_and_frozen_evaluation(tmp_path, monkeypatch):
    root = Path(models.__file__).resolve().parents[1]
    mixed = root / ('change_plans/token_attention_001/business_graph_summary_009/generalization_001/'
                    'grade_assignment_generalization_001/continuous_training_001')
    monkeypatch.syspath_prepend(str(mixed))
    config = learner.default_config(source_kind='synthetic', execution_profile='synthetic_test_v1', seed=373)
    suite = dict(ablation_variant=models.VARIANT, ablation=models.architecture_contract(models.VARIANT),
                 source_pins={str(path): sha(path) for path in source_files()},
                 arms=[dict(learner_config=config)])
    states, prefix = _inputs()
    original_loader = admission.frozen_actor
    with runtime_scope(suite) as runtime:
        cls = runtime._learner_class()
        model = cls(config)
        assert model.update_index == 0
        report = model.update(synthetic_batch(model), batch_id='test-masked-full')
        assert report['actor_optimizer_steps'] == report['critic_optimizer_steps'] == 4
        actor_ref = model.save_actor(tmp_path / 'actor.pt')
        checkpoint = model.save_checkpoint(tmp_path / 'u1.pt')
        restored = cls.from_checkpoint(checkpoint['path'], expected_config=config, expected_sha256=checkpoint['sha256'])
        actor, version = runtime.frozen_actor(actor_ref['path'], allow_small_synthetic=True)
        assert restored.update_index == 1 and version == model.policy_version
        assert digest(restored.critic) == digest(model.critic)
        assert torch.equal(restored.critic(states, prefix), model.critic(states, prefix))
        assert torch.equal(actor.distribution(states, prefix).probs, model.actor.distribution(states, prefix).probs)
        assert not any(p.requires_grad for p in actor.parameters())
    assert admission.frozen_actor is original_loader
    with pytest.raises(ValueError, match='implementation differs'):
        original_loader(actor_ref['path'], allow_small_synthetic=True)
