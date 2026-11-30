"""Run the projection ablation through the original mixed PPO campaign."""
from contextlib import contextmanager
from pathlib import Path

from business_graph_summary_campaign_v1.plan_io import sha
from business_graph_summary_v1.contract import require
from change_plans.token_attention_001.business_graph_summary_009.structural_ablation_001 import ablation_runtime
from . import models


require(sha(ablation_runtime.__file__) == 'fb6e5f51cb42f897270b06df80b18f8b55b16e8e1ab34f1e847761ed4cf6d063',
        'original structural ablation runtime source differs')


def source_files():
    package = Path(__file__).resolve().parent
    return (*ablation_runtime.source_files(),
            *(package / name for name in ('__init__.py', 'models.py', 'runtime.py')))


# Reuse the sealed learner, artifact admission, frozen Actor factory and
# controller cleanup with private factory bindings for this one variant.
_learner = ablation_runtime._with_globals(ablation_runtime._learner, models=models, source_files=source_files)
runtime_scope = contextmanager(ablation_runtime._with_globals(
    ablation_runtime.runtime_scope.__wrapped__, _learner=_learner))
