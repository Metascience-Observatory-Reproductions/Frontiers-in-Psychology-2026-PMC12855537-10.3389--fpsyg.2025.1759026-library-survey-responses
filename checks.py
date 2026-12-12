"""Consistency checks that need no random-number generator: the paper's own tables recomputed
from clean_data_820.csv (the supplementary file, transcribed)."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'clean_data_820.csv', encoding='utf-8')))
D = {c: np.array([int(r[c]) for r in rows]) for c in rows[0]}
cols = list(D)


def items(prefix):
    return np.column_stack([D[c] for c in cols if c.startswith(prefix)]).astype(float)


def ols(y, *xs):
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), *xs]), y, rcond=None)[0]


def alpha(x):
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(0, ddof=1).sum() / x.sum(1).var(ddof=1))


print(f'1. Rows: {len(rows)}; ID runs 1-{D["ID"].max()} without gaps: {np.array_equal(D["ID"], np.arange(1, 821))}')

# Table 1: printed frequencies, mapped to the file's codes by count
TABLE1 = {
    'Gender': {1: 396, 2: 424},
    'Grade': {1: 209, 2: 199, 3: 213, 4: 129, 5: 70},
    'Major': {4: 223, 2: 149, 3: 92, 6: 92, 1: 71, 7: 58, 8: 53, 5: 46, 9: 36},
    'GPA': {1: 129, 2: 281, 3: 300, 4: 74, 5: 21, 6: 15},
    'Lib_Freq': {4: 242, 3: 250, 2: 248, 1: 80},
    'Study_Mode': {2: 246, 3: 262, 4: 234, 5: 78},
}
print('2. Table 1 frequencies against the file:')
for c, want in TABLE1.items():
    got = {int(k): int((D[c] == k).sum()) for k in np.unique(D[c])}
    print(f'   {c:<11} file {got}  equal to Table 1: {got == want}')

S = {'Task-oriented interaction': items('PCSQS_T'), 'Socio-emotional support': items('PCSQS_S'),
     'Need for relatedness': items('BPNSS_R'), 'Need for competence': items('BPNSS_C'),
     'Academic engagement (UWES)': items('UWES')}
TABLE4 = {'Task-oriented interaction': (4.62, 1.09, 1.00, 7.00), 'Socio-emotional support': (4.89, 1.05, 1.40, 7.00),
          'Need for relatedness': (4.60, 1.16, 1.33, 7.00), 'Need for competence': (4.53, 1.16, 1.00, 7.00),
          'Academic engagement (UWES)': (4.18, 0.93, 1.44, 6.56)}
print('3. Table 4 (mean, SD, min, max of the scale means) against the file:')
m = {k: v.mean(1) for k, v in S.items()}
for k, v in m.items():
    got = tuple(round(float(x), 2) for x in (v.mean(), v.std(ddof=1), v.min(), v.max()))
    print(f'   {k:<27} file {got}  printed {TABLE4[k]}  equal: {got == TABLE4[k]}')

TABLE3 = [0.382, 0.199, 0.421, 0.398, 0.174, 0.320, 0.296, 0.300, 0.374, 0.440]
names = list(m)
R = np.corrcoef(np.vstack([m[k] for k in names]))
got = [round(float(R[i, j]), 3) for i in range(5) for j in range(i)]
print(f'4. Table 3 off-diagonal correlations: file {got}\n   printed {TABLE3}  equal: {got == TABLE3}')

TABLE2 = [0.777, 0.766, 0.706, 0.702, 0.817]
got = [round(float(alpha(S[k])), 3) for k in names]
print(f'5. Table 2 Cronbach alpha: file {got}  printed {TABLE2}  equal: {got == TABLE2}')

X, M, Y = items('PCSQS').mean(1), items('BPNSS').mean(1), items('UWES').mean(1)
c = ols(Y, X)[1]
a = ols(M, X)[1]
b, cp = ols(Y, M, X)[1:]
print(f'6. Mediation (Table 5, Figure 3), OLS on the file: total {c:.3f}, a {a:.3f}, direct {cp:.3f}, '
      f'indirect {a * b:.3f}; printed total 0.375, a 0.469, direct 0.179, indirect 0.196')

print('7. Agreement with the stated probabilities: the file\'s category shares against the recipe\'s p')
for c_, p in [('Grade', [0.25, 0.25, 0.25, 0.15, 0.10]), ('GPA', [0.15, 0.35, 0.35, 0.10, 0.03, 0.02]),
              ('Lib_Freq', [0.10, 0.30, 0.30, 0.30]), ('Study_Mode', [0.30, 0.30, 0.30, 0.10])]:
    share = [round(float((D[c_] == k).mean()), 3) for k in np.unique(D[c_])]
    print(f'   {c_:<11} file {share}  recipe p {p}')
