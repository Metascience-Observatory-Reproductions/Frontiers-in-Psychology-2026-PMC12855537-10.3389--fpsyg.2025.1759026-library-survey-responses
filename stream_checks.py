"""Diagnostics that use the seed-42 stream (NumPy only):

A. For every choice() column, the interval of cut-points the published codes allow, given the
   uniform draw behind each row. The recipe's round probabilities must fall inside each interval.
B. How the PCSQS items differ from the recipe that reproduces the UWES and BPNSS items.
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'clean_data_820.csv', encoding='utf-8')))
D = {c: np.array([int(r[c]) for r in rows]) for c in rows[0]}
n = 820

u = np.random.RandomState(42).random_sample(6860)        # the uniform draws of the demographics
i = np.arange(n)
disc_u = u[0:n]                       # draws 0-979: discipline; first 820 rows
gen_u, maj_u = u[980 + 2 * i], u[981 + 2 * i]             # draws 980-2939: per-row gender, major
A = np.isin(D['Major'], [1, 2, 7, 8, 9])                 # humanities/social-science majors


WIDTHS = []


def brackets(y, s, order):
    """Cut-point k lies between max(draw of codes order[:k+1]) and min(draw of codes order[k+1:])."""
    out = []
    for k in range(len(order) - 1):
        lo = s[np.isin(y, order[:k + 1])].max()
        hi = s[np.isin(y, order[k + 1:])].min()
        WIDTHS.append(hi - lo)
        out.append(f'({lo:.4f}, {hi:.4f}]')
    return ' '.join(out)


print('A. Cut-points allowed by the data (cumulative p of the recipe in brackets)')
print('   discipline, draws 0-819:          ', brackets(A.astype(int), disc_u, [1, 0]), '[0.45]')
print('   gender | humanities, odd draws:   ', brackets(D['Gender'][A], gen_u[A], [1, 2]), '[0.35]')
print('   gender | STEM:                    ', brackets(D['Gender'][~A], gen_u[~A], [1, 2]), '[0.60]')
print('   major | humanities, even draws:   ', brackets(D['Major'][A], maj_u[A], [1, 2, 7, 8, 9]), '[0.20 0.60 0.75 0.90]')
print('   major | STEM:                     ', brackets(D['Major'][~A], maj_u[~A], [3, 4, 5, 6]), '[0.20 0.70 0.80]')
for c, off, order, cum in [('Grade', 2940, [1, 2, 3, 4, 5], '0.25 0.50 0.75 0.90'),
                           ('GPA', 3920, [1, 2, 3, 4, 5, 6], '0.15 0.50 0.85 0.95 0.98'),
                           ('Lib_Freq', 4900, [1, 2, 3, 4], '0.10 0.40 0.70'),
                           ('Study_Mode', 5880, [2, 3, 4, 5], '0.30 0.60 0.90')]:
    print(f'   {c}, draws {off}-{off + n - 1}:'.ljust(39), brackets(D[c], u[off:off + n], order), f'[{cum}]')

print(f'   {len(WIDTHS)} cut-points; widest interval {max(WIDTHS):.4f}')

# ---- B. PCSQS ------------------------------------------------------------------------------
rs = np.random.RandomState(42)
rs.random_sample(6860)                                    # the demographics consume 6,860 doubles
cov = np.array([[1.0, 0.5, 0.3, 0.3, 0.3, 0.3, 0.6], [0.5, 1.0, 0.3, 0.3, 0.3, 0.6, 0.3],
                [0.3, 0.3, 1.0, 0.7, 0.6, 0.4, 0.5], [0.3, 0.3, 0.7, 1.0, 0.7, 0.4, 0.5],
                [0.3, 0.3, 0.6, 0.7, 1.0, 0.4, 0.5], [0.3, 0.6, 0.4, 0.4, 0.4, 1.0, 0.5],
                [0.6, 0.3, 0.5, 0.5, 0.5, 0.5, 1.0]])
lat = rs.multivariate_normal([4.5, 4.8, 4.2, 4.4, 4.1, 4.7, 4.6], cov, 980)
noise = [rs.normal(0, 1.1, (980, k)) for k in (5, 5, 3, 3, 3, 3, 3)]
after = rs.standard_normal((980, 5))                     # the next draws after the last item noise
T = np.column_stack([D[f'PCSQS_T{j}'] for j in range(1, 6)])
S = np.column_stack([D[f'PCSQS_S{j}'] for j in range(1, 6)])
gT = np.clip(np.round(lat[:n, [0]] + noise[0][:n]), 1, 7)
gS = np.clip(np.round(lat[:n, [1]] + noise[1][:n]), 1, 7)
dT, dS = T - gT, S - gS
bt, bs = (dT != 0).any(1), (dS != 0).any(1)
print('\nB. PCSQS items against clip(round(latent + N(0, 1.1)), 1, 7)')
print(f'   cells equal: task {int((dT == 0).sum())} of 4100, socio-emotional {int((dS == 0).sum())} of 4100')
print(f'   rows with all 10 items equal: {int((~bt & ~bs).sum())}; only task items differ: {int((bt & ~bs).sum())}; '
      f'only socio-emotional items differ: {int((~bt & bs).sum())}; both differ: {int((bt & bs).sum())}')
vals, cnt = np.unique(np.r_[dT.ravel(), dS.ravel()], return_counts=True)
print('   published - recipe, all 8,200 cells:', {int(v): int(c) for v, c in zip(vals, cnt)})
r_t = [float(np.corrcoef(dT[:, j], after[:n, j])[0, 1]) for j in range(5)]
r_s = [float(np.corrcoef(dS[:, j], after[:n, j])[0, 1]) for j in range(5)]
print('   correlation of (published - recipe) for item j with column j of the next 980 x 5 normal draws:')
print('     task items           ', [round(x, 2) for x in r_t])
print('     socio-emotional items', [round(x, 2) for x in r_s])
