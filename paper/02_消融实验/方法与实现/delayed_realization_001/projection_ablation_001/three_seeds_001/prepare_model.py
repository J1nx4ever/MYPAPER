"""Build an isolated nine-truck model with the frozen three-unit Java launcher."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

PLAN = Path(__file__).resolve().parent
ROOT = next(folder for folder in PLAN.parents if folder.name == 'lagrangian_ppo_v1')
REPORT = ROOT / 'reports' / PLAN.relative_to(ROOT / 'change_plans')
BASELINE = ROOT / 'reports/token_attention_001/business_graph_summary_009/reinforce_comparison_001/model_copy_s02.json'
ORIGINAL_SEAL = '44e50ab7ad8a122f5eb5c6cc0365599329f4c775d2d5ee416c8feaf6421005b5'
MODEL_NAME = 'BG128-Full-NoWindow-S01-S03'
TITLE = 'BG128 Full NoWindow S01-S03 - RL_Training'


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def replace_once(data, old, new):
    if data.count(old) != 1:
        raise ValueError('Expected one matching AnyLogic field')
    return data.replace(old, new, 1)


def build():
    if reference(BASELINE)['sha256'] != ORIGINAL_SEAL:
        raise ValueError('Archived nine-truck model provenance differs')
    prior = json.loads(BASELINE.read_bytes())
    source = Path(prior['source']['path'])
    if reference(source) != prior['source']:
        raise ValueError('Nine-truck source changed')
    model_dir = source.parent.with_name(MODEL_NAME)
    model_path = model_dir / (MODEL_NAME + '.alp')
    pack = PLAN / 'prepared_001'
    helper_path = pack / 'Baseline1CampaignPlan.java'
    launch_path = pack / 'launch_identity.json'
    launch = json.loads(launch_path.read_bytes())
    if launch['java_helper'] != reference(helper_path) or launch['physical_shifts'] != 5172:
        raise ValueError('Unexpected Java launch package')
    src = source.read_bytes()
    model = ET.fromstring(src).find('Model')
    old_class, = (node for node in model.findall('JavaClasses/JavaClass') if node.findtext('Name') == 'Baseline1CampaignPlan')
    edits = [(f'<Name><![CDATA[{source.stem}]]></Name>'.encode(), f'<Name><![CDATA[{MODEL_NAME}]]></Name>'.encode()),
             (b'<NumberOfRuns>3642</NumberOfRuns>', b'<NumberOfRuns>5172</NumberOfRuns>'),
             (b'<Title><![CDATA[DRL : RL_Training]]></Title>', f'<Title><![CDATA[{TITLE}]]></Title>'.encode()),
             (old_class.findtext('Text').encode(), helper_path.read_bytes())]
    data = src
    for old, new in edits:
        data = replace_once(data, old, new)
    restored = data
    for old, new in reversed(edits):
        restored = replace_once(restored, new, old)
    if restored != src:
        raise ValueError('Model does not reconstruct original bytes')
    model = ET.fromstring(data).find('Model')
    xp, = (node for node in model.findall('Experiments/ParamVariationExperiment') if node.findtext('Name') == 'RL_Training')
    helper, = (node for node in model.findall('JavaClasses/JavaClass') if node.findtext('Name') == 'Baseline1CampaignPlan')
    expected = {'NumberOfRuns':'5172', 'PresentationProperties/Title':TITLE, 'UseFreeformParameters':'true',
                'AllowParallelEvaluations':'false','ReplicationsProperties/UseReplication':'false',
                'ModelTimeProperties/FinalTime':'28800.0'}
    if (any(xp.findtext(k) != v for k, v in expected.items()) or model.findtext('Name') != MODEL_NAME
            or model.findtext('JavaPackageName') != 'fusion' or helper.findtext('Text').encode() != helper_path.read_bytes()):
        raise ValueError('Physical run controls or helper mismatch')
    resources = prior['relative_resources']
    if set(resources) != {r.text for r in model.findall('ModelResources/Resource/Path')}:
        raise ValueError('Model resource inventory differs')
    if not model_dir.exists():
        with TemporaryDirectory(dir=model_dir.parent, prefix='.projection-model-') as stage:
            output = Path(stage) / MODEL_NAME
            output.mkdir()
            for name, digest in resources.items():
                origin, target = source.parent / name, output / name
                if Path(name).is_absolute() or '..' in Path(name).parts or reference(origin)['sha256'] != digest:
                    raise ValueError('Source resource mismatch: ' + name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origin, target)
            (output / model_path.name).write_bytes(data)
            output.rename(model_dir)
    if model_path.read_bytes() != data or any(reference(model_dir / k)['sha256'] != v for k, v in resources.items()):
        raise ValueError('Independent model or resources differ')
    evidence = dict(model=reference(model_path), original=reference(source), launch=reference(launch_path),
                    java_helper=reference(helper_path), original_reconstructed_byte_equal=True,
                    changes=['Model.Name', 'RL_Training.NumberOfRuns', 'RL_Training.PresentationProperties.Title',
                             'Baseline1CampaignPlan.Text'], experiment_settings=expected, resources=resources)
    REPORT.mkdir(parents=True, exist_ok=True)
    audit = REPORT / 'physical_model_verification.json'
    if audit.exists():
        if json.loads(audit.read_bytes()) != evidence:
            raise ValueError('Existing model evidence differs')
    else:
        with audit.open('x', encoding='utf-8') as f:
            json.dump(evidence, f, ensure_ascii=False, sort_keys=True, indent=2)
            f.write('\n')
    return model_path


if __name__ == '__main__':
    print(build())
