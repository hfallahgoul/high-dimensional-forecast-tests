import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['MC_OUT'] = 'results/mc'
import mc_paper1 as mc
os.makedirs('results/mc', exist_ok=True)
for i, cfg in enumerate(mc.block_V()):
    t0 = time.time(); r = mc.run_cell(cfg, 2000)
    json.dump(r, open(f'results/mc/mc_V_{i:03d}.json', 'w'))
    print(i, cfg['omit_rho'], f'{time.time()-t0:.0f}s', {k: (v['rej5'] if isinstance(v, dict) else round(v,4)) for k, v in r['res'].items() if k in ('CCp','CCp_real','LB','LBp','mubar')}, flush=True)
print('done')
