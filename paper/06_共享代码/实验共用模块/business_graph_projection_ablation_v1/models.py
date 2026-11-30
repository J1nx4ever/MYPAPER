"""Keep the Full BG128 network and mask the two window forecasts at readout."""
from copy import deepcopy

from torch import nn

from business_graph_summary_v1 import models as full
from business_graph_summary_v1.c_features import FEATURE_NAMES
from business_graph_summary_v1.contract import ablation_contract, feature_config_for as full_features, require


VARIANT = 'full_no_window_projection'
ACTOR_SPECS = {VARIANT: dict(full.ACTOR_SPEC, summary_intervention=VARIANT)}
CRITIC_SPECS = {VARIANT: dict(full.CRITIC_SPEC, summary_intervention=VARIANT)}

# The frozen 88 task fields precede the four unchanged 10-field candidate blocks.
WINDOW_RANGES = ((46, 66), (68, 88))
MASKED_INDICES = tuple(i for start, end in WINDOW_RANGES for i in range(start, end))
_window_fields = tuple(i for i, name in enumerate(FEATURE_NAMES)
                       if name.startswith(('current.', 'next.'))
                       and name.split('.')[1] not in ('active', 'duration', 'capacity'))
require(_window_fields == MASKED_INDICES and len(FEATURE_NAMES) == 128,
        'certified window projection field layout changed')


def feature_config_for(variant):
    require(variant == VARIANT, 'unknown projection ablation')
    return full_features()


def architecture_contract(variant):
    require(variant == VARIANT, 'unknown projection ablation')
    return dict(version='business-graph-projection-ablation-v1', variant=variant,
                baseline_graph_design_sha256=ablation_contract()['design_sha256'],
                raw_dimension=1519, certified_summary_dimension=128, consumed_summary_dimension=88,
                network_summary_width=128,
                intervention=dict(stage='after_certification_before_summary_linear',
                                  zero_based_half_open_ranges=[list(pair) for pair in WINDOW_RANGES],
                                  names=[FEATURE_NAMES[i] for i in MASKED_INDICES], value=0.0,
                                  applies_to=['actor', 'critic']),
                actor=deepcopy(ACTOR_SPECS[variant]), critic=deepcopy(CRITIC_SPECS[variant]))


class _WindowMaskedEncoder(nn.Sequential):
    """Keep the original Linear/ReLU modules, names and initialization."""

    def forward(self, summary):
        # On the Actor this is the 88-field task slice. On the Critic it is
        # the whole C128. The raw certificate and the Actor's candidate block
        # are never overwritten, even when summary is a view into C128.
        masked = summary.clone()
        for start, end in WINDOW_RANGES:
            masked[:, start:end] = 0
        return super().forward(masked)


def _model_from_config(config, role):
    variant = config['ablation_variant']
    contract = architecture_contract(variant)
    require(config['ablation_contract'] == contract, 'window projection ablation contract differs')
    key = 'network' if role == 'actor' else 'memory_critic'
    require(config[key] == contract[role], 'window projection readout specification differs')
    require(config['feature_config'] == feature_config_for(variant), 'certified Full C128 is required')
    kwargs = dict(candidate_id=config['candidate_id'], feature_config=config['feature_config'],
                  pair_seed=config['seed'])
    if role == 'actor':
        model = full.Actor(**kwargs)
        model.summary_task_encoder = _WindowMaskedEncoder(*model.summary_task_encoder.children())
    else:
        model = full.MaterialCostCritic(**kwargs)
        model.summary_encoder = _WindowMaskedEncoder(*model.summary_encoder.children())
    model.spec = contract[role]
    model._architecture_contract.copy_(full._stamp(dict(
        ablation=contract, candidate_id=config['candidate_id'], role=role)))
    return model


def actor_from_config(config):
    return _model_from_config(config, 'actor')


def critic_from_config(config):
    return _model_from_config(config, 'critic')
