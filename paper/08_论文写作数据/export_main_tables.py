"""Export manuscript table inputs from the traceable BG128 evidence catalogue."""
import argparse
import json
from pathlib import Path

from recompute_projection import write_csv

PAPER = Path(__file__).resolve().parents[1]
HELD = {'held_order_1', 'held_order_2', 'new_numeric', 'joint_shift', 'waste_swap'}
STRUCTURE = ('M08', 'M11', 'M12', 'M13', 'M14')
DEPTH = tuple(zip(('M08', 'M09', 'M10', 'M21', 'M23'), ('M14', 'M15', 'M16', 'M22', 'M24')))
SPLITS = (
    'nominal', 'grade_swap', 'held_order_1', 'held_order_2', 'new_numeric', 'joint_shift', 'waste_swap',
)
COUNT_METRICS = ('complete', 'fourwindows', 'ore_met', 'waste_met')
MEAN_METRICS = ('cost', 'wait', 'ore_tons', 'waste_tons')


def export_row(table, rows, scenario=None):
    assert rows and len({x['model'] for x in rows}) == 1
    n = sum(row['n'] for row in rows)
    out = dict(table=table, evidence_id=rows[0]['evidence_id'], model=rows[0]['model'],
               schedule=rows[0].get('seed'), scenario=scenario or rows[0]['scenario'], n_shifts=n)
    for k in COUNT_METRICS:
        out[k] = sum(r[k] for r in rows) if all(r.get(k) is not None for r in rows) else None
    out['complete_pct'] = 100 * out['complete'] / n if out['complete'] is not None else None
    for k in MEAN_METRICS:
        out[k] = sum(r[k] * r['n'] for r in rows) / n if all(r.get(k) is not None for r in rows) else None
    out['source_ids'] = ' '.join(dict.fromkeys(r['source_id'] for r in rows))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    catalog = json.loads((PAPER/'00_证据总表/evidence_catalog.json').read_bytes())
    m = catalog['metrics']

    def cases(eid, scenarios):
        rows = [r for r in m if r['evidence_id'] == eid and r['scenario'] in scenarios]
        assert {r['scenario'] for r in rows} == set(scenarios)
        assert len(rows) == len(scenarios) and {r['n'] for r in rows} == {100}
        return rows

    out = []
    for eid in STRUCTURE:
        out.append(export_row('结构消融', cases(eid, HELD), '五共同留出'))
    assert [r['complete'] for r in out] == [498, 20, 32, 491, 500]
    for full, gat1 in DEPTH:
        for eid in (full, gat1):
            out.append(export_row('传播深度', cases(eid, HELD), '五共同留出'))
    assert (sum(r['complete'] for r in out[5:15:2]),
            sum(r['complete'] for r in out[6:15:2])) == (2464, 2418)
    baselines = [r for r in m if r['panel'] == 'P5']
    assert [r['evidence_id'] for r in baselines] == [f'B{i:02}' for i in range(2,10)]
    out.extend(export_row('标称派车方法', [r]) for r in baselines)

    for eid in ('M09', 'B23'):
        panel = cases(eid, SPLITS)
        out.append(export_row('训练目标对比合计', panel, '七工况'))
        out.extend(export_row('训练目标对比逐工况', cases(eid, [case])) for case in SPLITS)
    assert [r['complete'] for r in out if r['table'] == '训练目标对比合计'] == [693,139]

    robust = [r for r in m if r['evidence_id'] in {'R01', 'R06', 'T04', 'T07'}
              or (r['evidence_id'] == 'T05' and r['n'] == 50)]
    assert len(robust) == 17
    out.extend(export_row('车队与路网扰动', [r]) for r in robust)
    projection = [r for r in m if r['evidence_id'] in {'M27','M28','M29'}]
    assert len(projection) == 48
    out.extend(export_row('投影消融按班指标', [r]) for r in projection)
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/'主文_按班指标.csv', out)
    print(f'Exported {len(out)} manuscript rows with evidence/source IDs.')


if __name__ == '__main__':
    main()
