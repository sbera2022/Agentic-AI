
import csv, pathlib, collections, statistics
root=pathlib.Path(__file__).parent
path=root/'ratings_completed.csv'
if not path.exists():
    raise SystemExit('Create ratings_completed.csv from ratings_template.csv after scoring generated hints.')
rows=list(csv.DictReader(path.open(encoding='utf-8')))
metrics=['correctness_1_5','relevance_1_5','clarity_1_5','helpfulness_1_5','solution_leakage_0_1']
groups=collections.defaultdict(list)
for r in rows:
    if all(r.get(m,'').strip() for m in metrics):
        groups[(r['method'],r['temperature'])].append(r)
if not groups:
    raise SystemExit('No complete rating rows found.')
print('method,temperature,n,'+','.join(metrics))
for (method,temp),group in sorted(groups.items()):
    print(','.join([method,temp,str(len(group))]+[f'{statistics.mean(float(r[m]) for r in group):.3f}' for m in metrics]))
print('Compare methods within the same case, temperature, and repeat; use paired differences to reduce case difficulty confounding.')
