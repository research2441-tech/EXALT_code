import json
from analysis import significance, MAIN
out = {ds: significance(ds, MAIN) for ds in ['cic', 'unsw']}
json.dump(out, open('results/significance.json', 'w'), indent=1)
for ds in out:
    for k, v in out[ds].items(): print(ds, k, {a: round(b, 4) for a, b in v.items()})
