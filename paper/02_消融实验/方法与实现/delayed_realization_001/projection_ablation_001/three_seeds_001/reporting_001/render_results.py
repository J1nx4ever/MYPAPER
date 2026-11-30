"""Render the three-schedule Full ablation tables from the sealed evaluation reports."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import three_report as frozen
from three_report import SEEDS, load_reference, physical, reference, require

INDEX = frozen.REPORT / 'paired_evaluation_summary.json'
OUTPUT = frozen.REPORT / HERE.name
SCOPES = {'held_out': '五个共同留出工况', 'nominal': '标称工况', 'grade_swap': '品位对换工况'}
# Label, reporting unit, conversion from the frozen JSON's native scale.
METRICS = {
    'grade_rmse_pp': ('非空窗品位 RMSE', '品位百分点', 1),
    'out_of_band_fraction_nonempty': ('非空窗越界率', '%', 100),
    'cross_window_tons_per_shift': ('跨窗破碎量', '吨/班', 1),
    'unprocessed_tons_at_shift_end_per_shift': ('班末仓内余量', '吨/班', 1),
    'complete_task_rate': ('整班达标率', '%', 100),
    'failure_fraction_all_windows': ('含空窗的失败窗比例', '%', 100),
}


def load_inputs(index_path):
    index_ref = reference(index_path)
    summary = load_reference(index_ref)
    require(summary['schema'] == 'full-no-window-projection-three-training-schedules-v1'
            and summary['status'] == 'COMPLETE' and summary['training_schedules'] == list(SEEDS)
            and summary['direction'] == 'masked Full minus Full' and summary['paired_episodes'] == 2100
            and summary['physical_evaluation_runs'] == 4200 and summary['common_rng_slots'] == 100
            and summary['intervals']['draws'] == physical.DRAWS
            and summary['intervals']['seed'] == physical.BOOTSTRAP_SEED, 'Unexpected closed experiment')
    reports, common_panel = {}, None
    for seed in SEEDS:
        refs = summary['sources'][seed]
        complete = load_reference(refs['masked_completion'])
        require(complete['status'] == 'COMPLETE' and complete['comparison'] == refs['comparison']
                and complete['new_checkpoint'] == refs['masked_checkpoint'] and complete['training_updates'] == 32
                and complete['training_shifts'] == 1024 and complete['evaluation_shifts'] == 700
                and complete['evaluation_optimizer_updates'] == 0, 'Masked completion or checkpoint differs')
        report = load_reference(refs['comparison'])
        require(report['unit'] == f'projection-{seed}' and report['baseline_seed'] == seed
                and report['checkpoint'] == refs['masked_checkpoint']
                and report['baseline_checkpoint'] == refs['full_checkpoint']
                and report['bootstrap']['draws'] == physical.DRAWS
                and report['bootstrap']['seed'] == physical.BOOTSTRAP_SEED, 'Paired seed or bootstrap differs')
        panel = [(r['scenario'], r['pair_ordinal'], r['environment_seed'], r['actor_sampling_seed'])
                 for r in report['rows']]
        frozen._check_panel(panel)
        require(common_panel is None or panel == common_panel, 'Dual-seed slots differ across training schedules')
        common_panel = panel
        reports[seed] = report
    return index_ref, summary, reports


def scale_value(value, scale):
    return None if value is None else value * scale


def scale_interval(interval, scale):
    return None if interval is None else [value * scale for value in interval]


def slot_stats(deltas, scale, sealed_ci, expected_draws):
    finite = deltas[np.isfinite(deltas)]
    n = len(finite)
    require(n == expected_draws, 'Defined resampling count differs from the sealed comparison')
    interval = np.quantile(finite, [.025, .975]) if n else None
    require((interval is None and sealed_ci is None)
            or (interval is not None and sealed_ci is not None and np.allclose(interval, sealed_ci, rtol=1e-10, atol=1e-12)),
            'Resampled interval differs from the sealed comparison')
    variance = float(np.var(finite * scale, ddof=1)) if n >= 2 else None
    return dict(ci=scale_interval(sealed_ci, scale), variance=variance,
                se=None if variance is None else math.sqrt(variance), n=n)


def build_tables(summary, comparisons):
    draws = np.random.default_rng(physical.BOOTSTRAP_SEED).integers(0, 100, size=(physical.DRAWS, 100))
    tables = {}
    for scope in SCOPES:
        per_metric = {key: dict(by_schedule={}) for key in METRICS}
        differences = {key: [] for key in METRICS}
        counts = {}
        for seed in SEEDS:
            paired = comparisons[seed]
            scoped = paired['metric_scopes'][scope]
            counts[seed] = scoped['counts']
            boot = {arm: frozen._draw_metrics(paired['rows'], physical.SCOPES[scope], arm, draws)
                    for arm in physical.ARMS}
            for key, (_, _, scale) in METRICS.items():
                diff = boot['ablation'][key] - boot['full'][key]
                differences[key].append(diff)
                single = scoped['paired_difference'][key]
                aggregate = summary['scopes'][scope][key]
                require(single['ablation_minus_full'] == aggregate['differences'][seed]
                        and all(scoped['estimates'][arm][key] == aggregate['by_training_schedule'][seed][arm]
                                for arm in physical.ARMS), 'Point estimates differ across sealed reports')
                stat = slot_stats(diff, scale, single['ci95'], single['defined_bootstrap_draws'])
                per_metric[key]['by_schedule'][seed] = dict(
                    full=scale_value(scoped['estimates']['full'][key], scale),
                    ablation=scale_value(scoped['estimates']['ablation'][key], scale),
                    delta=scale_value(single['ablation_minus_full'], scale),
                    slot_ci95=stat['ci'], slot_se=stat['se'], slot_variance=stat['variance'], defined_draws=stat['n'])
        for key, metric in per_metric.items():
            _, _, scale = METRICS[key]
            effect = summary['scopes'][scope][key]
            sd = scale_value(effect.get('difference_sd'), scale)
            stat = slot_stats(np.mean(differences[key], axis=0), scale,
                              effect['fixed_checkpoint_slot95'], effect['defined_slot_draws'])
            metric['across_schedules'] = dict(
                mean_delta=scale_value(effect['mean_difference'], scale), schedule_sd=sd,
                schedule_variance=None if sd is None else sd**2,
                schedule_t95=scale_interval(effect['training_pair_t95'], scale),
                fixed_weights_slot_ci95=stat['ci'], fixed_weights_slot_se=stat['se'],
                fixed_weights_slot_variance=stat['variance'], defined_draws=stat['n'],
                positive=effect['positive'], negative=effect['negative'], ties=effect['ties'])
        tables[scope] = dict(counts=counts, metrics=per_metric)
    return tables


def number(value):
    return '未定义' if value is None else format(value, '.5g')


def interval(values):
    return '未定义' if values is None else f'[{number(values[0])}, {number(values[1])}]'


def markdown(doc):
    lines = ['# 三个训练日程的 Full 分窗投影消融结果', '',
             '差值均按去投影减 Full 计算。RMSE 以 27% 为中心，逐非空实际破碎窗等权。'
             '越界指实际品位低于 26% 或高于 28%。率的点估计用百分数，率差用百分点。'
             '吨量统一用吨/班。标准差和标准误沿用差值的单位，方差的单位为该单位的平方。', '',
             '每个日程均固定两组 u32 权重，对 100 个环境与 Actor 双种子槽配对重采 5,000 次。'
             '同一槽的两臂和所有相应工况共同入样，每次重新计算 RMSE 及比例。'
             '评测槽方差为这些配对差估计值的样本方差，标准误为其平方根。', '',
             '跨日程对三个配对差等权求均值，报告它们在固定面板上的样本标准差、方差及均值的近似 95% t 区间（自由度 2）。'
             '另在六组权重固定时联合重采相同的 100 个槽，估计该均值的评测精度。'
             '各日程的独立初始化、训练随机流与固定面板均参与观测到的日程间差异。', '']
    for scope, title in SCOPES.items():
        table = doc['scopes'][scope]
        lines.extend([f'## {title}', '', '### 各日程与评测槽不确定性', '',
                      '| 指标（单位） | 日程 | Full | 去投影 | 差值 | 配对 Bootstrap 95% 区间 | 槽标准误 | 槽方差 |',
                      '| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |'])
        for key, (label, unit, _) in METRICS.items():
            for seed, row in table['metrics'][key]['by_schedule'].items():
                fields = [f'{label}（{unit}）', seed, number(row['full']), number(row['ablation']),
                          number(row['delta']), interval(row['slot_ci95']), number(row['slot_se']), number(row['slot_variance'])]
                lines.append('| ' + ' | '.join(fields) + ' |')
        lines.extend(['', '### 三日程均值与两类不确定性', '',
                      '| 指标 | 均值差 | 正/负/零日程数 | 日程间 SD | 日程间方差 | 日程均值 95% t 区间 | 固定六权重的槽 95% 区间 | 均值槽标准误 | 均值槽方差 |',
                      '| --- | ---: | --- | ---: | ---: | --- | --- | ---: | ---: |'])
        for key, (label, _, _) in METRICS.items():
            row = table['metrics'][key]['across_schedules']
            signs = '/'.join(str(row[k]) for k in ('positive', 'negative', 'ties'))
            fields = [label, number(row['mean_delta']), signs, number(row['schedule_sd']), number(row['schedule_variance']),
                      interval(row['schedule_t95']), interval(row['fixed_weights_slot_ci95']),
                      number(row['fixed_weights_slot_se']), number(row['fixed_weights_slot_variance'])]
            lines.append('| ' + ' | '.join(fields) + ' |')
        lines.extend(['', '| 日程 | 策略 | 越界窗 / 非空窗 | 空窗 / 全部窗 |', '| --- | --- | ---: | ---: |'])
        for seed in SEEDS:
            for arm, name in (('full', 'Full'), ('ablation', '去投影')):
                counts = table['counts'][seed][arm]
                lines.append(f"| {seed} | {name} | {counts['out_of_band']} / {counts['nonempty']} | {counts['empty']} / {counts['windows']} |")
        lines.append('')
    lines.extend(['跨窗破碎量按实际破碎窗晚于卸载窗的物料累计，班末仓余按已卸仓吨数减实际破碎吨数计算。'
                  '这两项的方向应结合目标窗品位与产量判读。零越界槽可能使百分位区间退化，仍须结合越界计数、非空窗分母与连续 RMSE 阅读。', '',
                  '三个日程同向代表本批次方向复现。判断是否扩展 s04–s05 时，同时考察差值幅度、逐日程区间和日程间波动。', '',
                  '[冻结的三日程汇总](../paired_evaluation_summary.json) · [完整精度与来源 SHA256](results.json)', ''])
    return '\n'.join(lines)


def publish(files, destination, check):
    if not check:
        destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = destination / name
        if not check and not path.exists():
            with TemporaryDirectory(prefix='.render-', dir=destination) as stage:
                temp = Path(stage) / name
                temp.write_bytes(data)
                try:
                    os.link(temp, path)
                except FileExistsError:
                    pass
        require(path.is_file() and path.read_bytes() == data, 'Table output missing or differs: ' + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify existing output without writing')
    args = parser.parse_args()
    if not INDEX.is_file():
        parser.exit(2, f'等待三日程最终封存文件 {INDEX}\n')
    index_ref, summary, reports = load_inputs(INDEX)
    doc = dict(schema='projection-three-schedule-paper-tables-v1', index=index_ref, sources=summary['sources'],
               direction='masked Full minus Full', draws=physical.DRAWS, bootstrap_seed=physical.BOOTSTRAP_SEED,
               units={key: dict(estimate=unit, difference='百分点' if unit == '%' else unit)
                      for key, (_, unit, _) in METRICS.items()},
               uncertainty=dict(slot='Sample variance of paired differences across finite bootstrap draws, ddof=1',
                                schedule='Sample variance of three paired point differences on the shared panel, ddof=1'),
               scopes=build_tables(summary, reports))
    files = {'results.json': (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode(),
             'results.md': markdown(doc).encode()}
    publish(files, OUTPUT, args.check)
    print(OUTPUT / 'results.md')


if __name__ == '__main__':
    main()
