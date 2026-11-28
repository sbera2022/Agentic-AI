import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
SCORES = ['correctness', 'relevance', 'clarity', 'helpfulness']
METRICS = SCORES + ['solution_leakage']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'evaluated_hints.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--judge')
    args = parser.parse_args()

    d = pd.read_csv(args.input)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.judge:
        d = d[d.judge_model == args.judge].copy()

    if d.empty or d.judge_model.nunique() != 1 or d.model.nunique() != 1:
        raise SystemExit('Select exactly one judge and one generation model')

    keys = ['case_id', 'method', 'temperature', 'repeat']
    if d.duplicated(keys).any():
        raise SystemExit('Duplicate ratings; inspect input')

    for k in METRICS:
        if not d[k].isin([0, 1] if k == 'solution_leakage' else [1,2,3,4,5]).all():
            raise SystemExit('Select exactly one metric')

    print(f'Ratings: {len(d)}/270; judge: {d.judge_model.iloc[0]}')
    if len(d) != 270:
        print("WARNING: partial results; use only as pilot, not final findings.")

    for group, name in [(['method'], 'by_method'), (['method', 'temperature'], 'by_temperature')]:
        g = d.groupby(group)
        s = g[METRICS].mean()
        s['n'] = g.size()
        s['solution_leakage'] *= 100
        s = s.rename(columns={'solution_leakage': 'leakage_percent'})
        s.to_csv(args.output / f'{name}.csv')

        print(s.round(3))

    pair = d.pivot(index=['case_id', 'temperature', 'repeat'], columns='method', values=METRICS).dropna()
    if len(pair) and {'baseline', 'context'}.issubset(d.method):
        delta = pd.DataFrame({k : pair[k]['context'] - pair[k]['baseline'] for k in METRICS})
        delta['solution_leakage'] *= 100
        case = delta.groupby(level='case_id').mean()
        case.to_csv(args.output / 'paired_case_differences.csv')
        print('Matched pairs:', len(pair), 'Case:', len(case))
        print('Mean paired case differences (context minus baseline; leakage in percentage points):\n',case.mean())

    def save(name):
        plt.tight_layout()
        plt.savefig(args.output / name, dpi=180)
        plt.close()

    d.groupby('method')[SCORES].mean().T.plot.bar(rot=0)
    plt.ylabel('Mean judge score (1-5)')
    plt.ylim(0, 5)
    plt.title('Hint quality by prompting method')
    save('quality_by_method.png')
    (d.groupby('method').solution_leakage.mean()*100).plot.bar(rot=0)
    plt.ylabel('Leakage (%)')
    plt.ylim(0, 100)
    plt.title('Solution leakage by prompting method')
    save('leakage.png')

    for k in METRICS:
        t = d.groupby(['temperature', 'method'])[k].mean().unstack()
        t = t * 100 if k == 'solution_leakage'else t
        t.plot(marker='o')
        plt.ylabel('Leakage (%)' if k == 'solution_leakage' else 'Mean judge score')
        plt.ylim(0, 100 if k == 'solution_leakage' else 5)
        plt.title(k.replace('_', ' ').title() + ' by temperature')
        save(k + '_temperature.png')

if __name__ == '__main__':
    main()

