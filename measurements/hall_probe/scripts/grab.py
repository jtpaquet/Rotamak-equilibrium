"""Run v1 and v2 (from the repo root given as argv[1]) and pickle their solutions to eq.pkl in the cwd, for eq_figs.py.

Usage: python grab.py <repo_root>  (run from a scratch folder: v1/v2 also save their PNGs in the cwd)
"""
import runpy, pickle, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None
repo = sys.argv[1]
out = {}
for tag, f in (('v1', 'v1_gs_free_boundary_min.py'), ('v2', 'v2_gs_free_boundary_omega_const.py')):
    g = runpy.run_path(f'{repo}/{f}', run_name='__main__')
    keep = {k: g[k] for k in ('r', 'z', 'R', 'Z', 'Rv', 'Zv', 'h', 'psi_ext', 'B0', 'R_in_c', 'R_out_c', 'z_lo_c', 'z_hi_c', 'I_coil', 'N_turns')}
    keep['states'] = [(t, ps, F) for t, ps, F, _ in g['states']]
    if tag == 'v2':
        keep['sol'] = {k: {kk: vv for kk, vv in v.items() if isinstance(vv, (float, int, np.ndarray, np.floating))} for k, v in g['sol'].items()}
    out[tag] = keep
pickle.dump(out, open('eq.pkl', 'wb'))
