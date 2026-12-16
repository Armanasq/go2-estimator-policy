"""Figures for docs/index.html, drawn from results/*.json. The velocity trace is re-simulated (policy C, sensor seed 1, ekf arm)
and must reproduce the stored P2 of that run in results/full.json, otherwise the script stops.
Run with go2-nav-sim's .venv-modules:  python docs/make_figures.py"""
import json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOCS = pathlib.Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT))
R = {p.stem: json.loads(p.read_text()) for p in (ROOT / 'results').glob('*.json')}
OUT = DOCS / 'fig'; OUT.mkdir(exist_ok=True)
STYLE = {'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'figure.constrained_layout.use': False}
plt.rcParams.update(STYLE)
INK, EKF, MOD, GREY = '#222222', '#b2182b', '#2166ac', '#999999'


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / f'{name}.png', dpi=200); plt.close(fig)


def trace():
    import swap as W
    plt.rcParams.update(STYLE)      # swap loads module 16's validate.py, whose figstyle import switches on constrained layout
    s, L = W.run_arm(W.RL / 'runs' / 'C' / 'final.npz', 'ekf', 1, W.V16.EVAL_CMDS)
    stored = R['full']['arms']['C']['1']['ekf']['exy_mean']
    assert abs(s['exy_mean'] - stored) < 1e-9, (s['exy_mean'], stored)     # known answer: the registered run
    fig, ax = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True)
    t0 = 0.0
    for k, (l, c) in enumerate(zip(L, W.V16.EVAL_CMDS)):
        t = l['t'] + t0
        for a, i in ((ax[0], 0), (ax[1], 1)):
            a.plot(t, l['v_true'][:, i], color=INK, lw=0.8, label='true' if k == 0 else None)
            a.plot(t, l['v_ekf'][:, i], color=EKF, lw=0.8, alpha=0.8, label='EKF (given to the policy)' if k == 0 else None)
            a.hlines(c[i], t0, t0 + W.V16.EVAL_DUR, color=GREY, ls='--', lw=0.8, label='command' if k == 0 else None)
            a.axvspan(t0 + W.V16.EVAL_DUR - W.V16.EVAL_WIN, t0 + W.V16.EVAL_DUR, color='#f0f0f0', zorder=-1)
        t0 += W.V16.EVAL_DUR
    ax[0].set_ylabel('$v_x$ body (m/s)'); ax[1].set_ylabel('$v_y$ body (m/s)'); ax[1].set_xlabel('time (s), 10 commands of 4 s')
    ax[0].legend(frameon=False, ncol=3, loc='lower right', bbox_to_anchor=(1, 1), fontsize=8)
    save(fig, 'trace')
    return s['exy_mean'], stored


def step1():
    S = R['summary']; pols = ['C', 'D', 'Cd', 'A3']
    arms = [('truth', 'truth', INK), ('white_train', 'white, training level', GREY), ('white_matched', 'white, EKF RMS', '#cccccc'),
            ('ekf', 'live EKF', EKF)]
    fig, ax = plt.subplots(figsize=(6, 2.8)); w = 0.2
    for j, (k, lab, col) in enumerate(arms):
        m = [S[p][k] if k == 'truth' else S[p][k]['mean'] for p in pols]
        e = [0 if k == 'truth' else S[p][k]['se'] for p in pols]
        ax.bar(np.arange(4) + (j - 1.5) * w, m, w, yerr=e, color=col, label=lab, error_kw=dict(lw=0.7))
    ax.set_xticks(range(4), [f'policy {p}' for p in pols]); ax.set_ylabel('P2, mean speed error (m/s)')
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, 'step1')
    return {p: (S[p]['truth'], S[p]['ekf']['mean'], S[p]['gap']['d']) for p in pols}


def mechanism():
    M = R['mechanism']; fig, ax = plt.subplots(figsize=(3.6, 3.2)); cols = {'C': INK, 'D': MOD, 'Cd': '#5aae61', 'A3': EKF}
    for p, rows in M['per_command'].items():
        x = np.array([[-r['ekf_bias_xyz'][0], -r['ekf_bias_xyz'][1]] for r in rows]).ravel()
        y = np.array([r['shift_true_v_xy'] for r in rows]).ravel()
        ax.scatter(x, y, s=9, color=cols.get(p, GREY), label=p)
    lim = np.array([-0.03, 0.08]); P = M['pooled']
    ax.plot(lim, lim, color=GREY, ls='--', lw=0.8, label='slope 1')
    ax.plot(lim, P['slope'] * lim + P['intercept'], color=INK, lw=0.8, label=f"fit, slope {P['slope']:.2f}")
    ax.set_xlabel('minus EKF bias, per axis and command (m/s)'); ax.set_ylabel('shift of true velocity (m/s)')
    ax.legend(frameon=False, fontsize=7)
    save(fig, 'mechanism')
    return P


def settling():
    X = R['explore_ekf_sources']; ms = [0, 4, 10, 20, 30, 40, 60]
    key = {0: 'no_settle', 60: 'base'}
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for p, col in (('C', INK), ('A3', EKF)):
        y = [X.get(f"{key.get(m, f'settle_{m}ms')}/{p}", {}).get('rmse', np.nan) for m in ms]
        ax.plot(ms, y, 'o-', color=col, ms=3, lw=0.9, label=f'policy {p}')
    ax.axhline(0.023, color=GREY, ls='--', lw=0.8); ax.text(42, 0.0235, "module 09's trot", fontsize=7, color=GREY)
    ax.set_xlabel('contact settling time (ms)'); ax.set_ylabel('EKF velocity RMSE (m/s)'); ax.legend(frameon=False, fontsize=8)
    save(fig, 'settling')
    return {m: X.get(f"{key.get(m, f'settle_{m}ms')}/C", {}).get('rmse') for m in ms}


def step2():
    F = R['ft_phase2']; H = R['explore_heldout']
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    rng = np.random.default_rng(0)
    for i, k in enumerate(('truth', 'ekf')):
        for j, (arm, col) in enumerate((('base', GREY), ('ekfm', MOD))):
            y = np.array(F[f'{arm}_{k}']); x = 2 * i + j + rng.uniform(-0.08, 0.08, len(y))
            ax[0].scatter(x, y, s=12, color=col, label=('fine-tuned without model' if arm == 'base' else 'fine-tuned with error model') if i == 0 else None)
            ax[0].hlines(y.mean(), 2 * i + j - 0.25, 2 * i + j + 0.25, color=col, lw=1.5)
    ax[0].set_xticks([0.5, 2.5], ['true velocity', 'live EKF'])
    ax[0].set_ylabel('P2 (m/s), one dot per training seed'); ax[0].legend(frameon=False, fontsize=7, loc='upper left')
    d_reg = np.mean(F['ekfm_ekf']) - np.mean(F['base_ekf'])
    se_reg = np.sqrt(np.var(F['ekfm_ekf'], ddof=1) / 5 + np.var(F['base_ekf'], ddof=1) / 5)
    rows = [('registered\n(seeds 1-5)', d_reg, se_reg), ('new sensor\nseeds 6-10', H['heldout_seeds']['diff'], H['heldout_seeds']['se']),
            ('EKF retuned\n(settling 0)', H['settle0']['diff'], H['settle0']['se'])]
    ax[1].errorbar(range(3), [r[1] for r in rows], yerr=[2 * r[2] for r in rows], fmt='o', color=MOD, ms=4, capsize=3, lw=0.9)
    ax[1].axhline(0, color=GREY, lw=0.8); ax[1].set_xticks(range(3), [r[0] for r in rows], fontsize=7)
    ax[1].set_ylabel('ekfm − base under EKF (m/s), ±2 SE')
    save(fig, 'step2')
    return d_reg, se_reg


def offpolicy():
    """P2 against training wall-clock for PPO and the two FastTD3 arms of github.com/Armanasq/go2-offpolicy. Time to
    target is re-derived from the curves with that study's registered rule (P2 <= 0.015 and no falls at two consecutive
    checkpoints, time of the first) and must equal its published values."""
    O = R['offpolicy_curves']; T = {}
    fig, ax = plt.subplots(figsize=(7, 3))
    style = {'P': (INK, 'PPO'), 'F1': (EKF, 'F1, FastTD3 Go1 settings'), 'F2': (MOD, 'F2, 2 updates per step')}
    for name, run in sorted(O['runs'].items()):
        c = np.array(run['curve'], float); ok = (c[:, 2] <= 0.015) & (c[:, 3] == 0)
        hit = next((c[i, 0] for i in range(len(c) - 1) if ok[i] and ok[i + 1]), None)
        pub = run['T_015_s']
        assert (hit is None and pub is None) or abs(hit - pub) < 1e-6, (name, hit, pub)     # known answer: published T
        T[name] = hit
        col, lab = style[name.split('_')[0]]
        ax.plot(c[1:, 0], c[1:, 2], color=col, lw=0.9, alpha=0.85, label=lab if name.endswith('s0') else None)
        if hit is not None:
            ax.plot(hit, c[np.searchsorted(c[:, 0], hit), 2], 'o', color=col, ms=4)
    ax.axhline(0.015, color=GREY, ls='--', lw=0.8); ax.axvline(900, color=GREY, ls=':', lw=0.8)
    ax.text(905, 0.2, 'cap', fontsize=7, color=GREY)
    ax.set_yscale('log'); ax.set_xlim(0, 930); ax.set_ylim(0.004, 0.4)
    ax.set_xlabel('training wall-clock on the laptop GPU (s)'); ax.set_ylabel('P2 (m/s)')
    ax.legend(frameon=False, fontsize=8)
    save(fig, 'offpolicy')
    return T


def offpolicy_why():
    """go2-offpolicy steps 1 and 2. (a) Along-command error per moving command, final checkpoints, CPU harness (step 1 D1).
    (b) Reward change against the command scale shown to the policy (step 2). Known answers: the D1 group means equal
    go2-offpolicy's published d1_summary.txt, and the registered step 2 rule gives 5 of 5 off-policy policies."""
    O = R['offpolicy_why']; D1, S2 = O['d1'], O['step2']
    grp = lambda p: [k for k in D1 if k.startswith(p)]
    pub = {'P_': 0.0010, 'F1': -0.0140, 'F2': -0.0147}            # d1_summary.txt, mean e_par over all 10 commands
    for p, v in pub.items():
        m = np.mean([np.mean([r['e_par'] for r in D1[k]]) for k in grp(p)])
        assert abs(m - v) < 5e-5, (p, m, v)
    hits = 0
    for k in grp('F'):
        base = S2[k]['1.0']
        hits += any(v['D'] > 3 * v['SE'] and (v['e_par_moving'] > base['e_par_moving'] or v['turn_short'] < base['turn_short'])
                    for s, v in S2[k].items() if float(s) > 1)
    assert hits == 5, hits                                          # REPORT.md step 2: verdict L, 5 of 5
    S3 = O['step3']; assert S3['summary']['verdict'] == 'the shortfall is the gap'          # REPORT.md step 3
    for k in D1:                                                    # step 3 at s = 1 reproduces step 1's P2
        assert abs(S3[k]['1.0']['P2'] - np.mean([r['exy'] for r in D1[k]])) < 1e-12, k
    style = {'P_': (INK, 'PPO'), 'F1': (EKF, 'F1'), 'F2': (MOD, 'F2')}
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3), gridspec_kw=dict(width_ratios=[1.25, 1]))
    rows = D1['F2_s0']; mv = [i for i, r in enumerate(rows) if np.hypot(*r['cmd'][:2]) > 0]
    labels = [f"({r['cmd'][0]:g}, {r['cmd'][1]:g}, {r['cmd'][2]:g})" for r in (rows[i] for i in mv)]
    for j, (p, (col, lab)) in enumerate(style.items()):
        for n, k in enumerate(grp(p)):
            x = np.arange(len(mv)) + (j - 1) * 0.22
            ax[0].plot(x, [D1[k][i]['e_par'] for i in mv], 'o', color=col, ms=3.5, alpha=0.8, label=lab if n == 0 else None)
    ax[0].axhline(0, color=GREY, lw=0.8)
    ax[0].set_xticks(range(len(mv))); ax[0].set_xticklabels(labels, rotation=40, ha='right', fontsize=7)
    ax[0].set_ylabel('along-command error (m/s)'); ax[0].set_title('(a) final policies, 7 moving commands', fontsize=9)
    ax[0].set_ylim(-0.05, 0.048); ax[0].legend(frameon=False, fontsize=8, ncol=3, loc='upper center')
    for p, (col, lab) in style.items():
        for n, k in enumerate(grp(p)):
            s = np.array(sorted(map(float, S2[k]))); dv = np.array([S2[k][str(x)]['D'] for x in s])
            ax[1].plot(s, dv, '-o', color=col, ms=2.5, lw=0.9, alpha=0.85, label=lab if n == 0 else None)
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set_ylim(-0.32, 0.13); ax[1].set_xlim(0.995, 1.105); ax[1].set_xlabel('command scale shown to the policy, s')
    ax[1].set_ylabel('reward change against s = 1'); ax[1].set_title('(b) reward against the true command', fontsize=9)
    save(fig, 'offpolicy_why')
    return dict(step2_L=hits)


if __name__ == '__main__':
    out = dict(step1=step1(), mechanism=mechanism(), settling=settling(), step2=step2(), offpolicy=offpolicy(),
               offpolicy_why=offpolicy_why())
    if '--no-trace' not in sys.argv:
        out['trace'] = trace()
    print(json.dumps(out, indent=1, default=float))
