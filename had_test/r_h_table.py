"""Table of r and H(N)/H(100B) from the stopping-rule results of one training run.

    python r_h_table.py mamba3_187m_B_wd     # -> logs/stop_rule_mamba3_187m_B_wd_r_H.csv

One row per tap that needs an online Hadamard transform (SPEC_HAD in had_quant.py), in data-flow order.
r_<N>B       = M(N) / M(N/2), M = raw kurtosis mu4/sigma^4 averaged over the layers
               (empty for the first checkpoint, which has no N/2 checkpoint)
H_100B       = had_bit_save of the official 100B checkpoint (logs/stop_rule_reference.json)
H_ratio_<N>B = had_bit_save(N) / H_100B
Input: logs/stop_rule_<run>.json, written by stop_rule.py (run_stop_rule.sh).
"""
import csv
import json
import os
import sys

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
# SPEC_HAD 的順序 (had_quant.py)，即資料流順序；此處寫死，避免載入 had_quant 需要的 GPU 套件
TAPS = ['x', 'z', 'B_raw', 'C_raw', 'ADT', 'C_normed', 'B_rope', 'C_rope', 'x_post_mimo', 'ssm_mimo_ver_out',
        'z_post_silu', 'y_mimo_ver_ew_mult', 'y_pre_outproj', 'mlp_up', 'mlp_gate', 'mlp_silu', 'mlp_act',
        'resid_final', 'norm_f_out']


def main(run, out=None):
    state = json.load(open(os.path.join(LOGS, f'stop_rule_{run}.json')))
    ref = json.load(open(os.path.join(LOGS, 'stop_rule_reference.json')))['taps']
    assert sorted(TAPS) == sorted(ref), 'tap list differs from the reference'
    ns = sorted(state, key=float)
    # r 以前一個 checkpoint 為 N/2，所以 checkpoint 必須逐次加倍 (0.5, 1, 2, 4, ...)
    assert all(float(b) == 2 * float(a) for a, b in zip(ns, ns[1:])), f'checkpoints are not doublings: {ns}'

    out = out or os.path.join(LOGS, f'stop_rule_{run}_r_H.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['tap'] + [f'r_{n}B' for n in ns] + ['H_100B'] + [f'H_ratio_{n}B' for n in ns])
        for t in TAPS:
            kurt = [state[n]['taps'][t]['kurt'] for n in ns]
            r = [''] + [f'{kurt[i] / kurt[i - 1]:.4f}' for i in range(1, len(ns))]
            h = [f"{state[n]['taps'][t]['had_bit_save'] / ref[t]['had_bit_save']:.4f}" for n in ns]
            w.writerow([t] + r + [f"{ref[t]['had_bit_save']:.4f}"] + h)

    # 自我檢查：與停止規則存下的 r 一致 (0.5B、1B 沒有評估規則 1，rule_1 為 None)
    for i in range(1, len(ns)):
        for t, v in (state[ns[i]].get('rule_1') or {}).items():
            if 'r' in v:
                assert abs(v['r'] - state[ns[i]]['taps'][t]['kurt'] / state[ns[i - 1]]['taps'][t]['kurt']) < 1e-9
    print(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
