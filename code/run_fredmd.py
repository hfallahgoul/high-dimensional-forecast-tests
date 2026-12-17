import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fredmd_illustration as fi
csv_p=sys.argv[1]; X, th, names, dates = fi.build(csv_p)
out_p='results/fredmd/fredmd_illustration_mc_v2.json'
done = json.load(open(out_p))['cells'] if os.path.exists(out_p) else []
grid=[(T,r2,inn) for T in [60,120,240] for r2 in [0.0,0.02,0.05,0.1] for inn in ['normal','t5']]
for i,(T,r2,inn) in enumerate(grid):
    if i < len(done): continue
    # each cell gets its own seed so that a resumed run gives the same numbers as an uninterrupted one
    rng=np.random.default_rng([20261210, i])
    r=fi.one(rng, X, th, T, r2, inn, z=1.0, reps=1000); done.append(r)
    print(T, r2, inn, {k: round(r[k]['rej5'],3) for k in ['DM','CW','CC','XF']}, 'LBmc', r['LBmc_rej5'], 'CCmc', r['CCmc_rej5'], 'XFmc', r['XFmc_rej5'], 'spec', round(r['spec'],3), 'q95', [round(x,2) for x in r['mc_q95']], flush=True)
    json.dump(dict(panel=list(X.shape), dates=[dates[0], dates[-1]], vintage='2026-11', seed='per-cell [20261210, i]', cells=done), open(out_p,'w'), indent=1)
print('done')
