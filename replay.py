"""Regenerate the survey file clean_data_820.xlsx (Tang & Shen 2026, Frontiers in Psychology)
with NumPy's legacy generator, seed 42, and compare every cell with clean_data_820.csv.

One program, seeded once, drawing in this order:
  980 discipline draws, then 980 x (gender, major) per row, then grade, GPA, library
  frequency and study mode (980 each), then 980 x 7 latent scores (multivariate normal),
  then the item noise for PCSQS_T, PCSQS_S, UWES_V, UWES_D, UWES_A, BPNSS_R, BPNSS_C.
The published file is the first 820 of the 980 generated rows.

Claimed columns (must all match): Gender, Grade, Major, GPA, Lib_Freq, Study_Mode and the
15 UWES and BPNSS items. The 10 PCSQS items are compared too but are not claimed: most of
their cells equal the same recipe and the rest do not (see README, "Not explained").

Writes compare.csv; exits non-zero if any claimed cell differs.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_GEN, N_PUB = 980, 820

# ---- the recipe ---------------------------------------------------------------------------
np.random.seed(42)
discipline = np.random.choice([1, 2], N_GEN, p=[0.45, 0.55])        # 1 = humanities/social, 2 = STEM
gender = np.zeros(N_GEN, int)
major = np.zeros(N_GEN, int)
for i in range(N_GEN):
    if discipline[i] == 1:
        gender[i] = np.random.choice([1, 2], p=[0.35, 0.65])
        major[i] = np.random.choice([1, 2, 7, 8, 9], p=[0.20, 0.40, 0.15, 0.15, 0.10])
    else:
        gender[i] = np.random.choice([1, 2], p=[0.60, 0.40])
        major[i] = np.random.choice([3, 4, 5, 6], p=[0.20, 0.50, 0.10, 0.20])
grade = np.random.choice([1, 2, 3, 4, 5], N_GEN, p=[0.25, 0.25, 0.25, 0.15, 0.10])
gpa = np.random.choice([1, 2, 3, 4, 5, 6], N_GEN, p=[0.15, 0.35, 0.35, 0.10, 0.03, 0.02])
lib_freq = np.random.choice([1, 2, 3, 4], N_GEN, p=[0.10, 0.30, 0.30, 0.30])
study_mode = np.random.choice([2, 3, 4, 5], N_GEN, p=[0.30, 0.30, 0.30, 0.10])

# latent scores, order: task interaction, socio-emotional support, vigor, dedication,
# absorption, relatedness, competence
mean = [4.5, 4.8, 4.2, 4.4, 4.1, 4.7, 4.6]
cov = np.array([
    [1.0, 0.5, 0.3, 0.3, 0.3, 0.3, 0.6],
    [0.5, 1.0, 0.3, 0.3, 0.3, 0.6, 0.3],
    [0.3, 0.3, 1.0, 0.7, 0.6, 0.4, 0.5],
    [0.3, 0.3, 0.7, 1.0, 0.7, 0.4, 0.5],
    [0.3, 0.3, 0.6, 0.7, 1.0, 0.4, 0.5],
    [0.3, 0.6, 0.4, 0.4, 0.4, 1.0, 0.5],
    [0.6, 0.3, 0.5, 0.5, 0.5, 0.5, 1.0]])
latent = np.random.multivariate_normal(mean, cov, N_GEN)
SCALES = [('PCSQS_T', 5), ('PCSQS_S', 5), ('UWES_V', 3), ('UWES_D', 3), ('UWES_A', 3),
          ('BPNSS_R', 3), ('BPNSS_C', 3)]
raw = {}                                   # unrounded item values
for f, (name, k) in enumerate(SCALES):
    x = latent[:, [f]] + np.random.normal(0, 1.1, (N_GEN, k))
    for j in range(k):
        raw[f'{name}{j + 1}'] = x[:, j]

GEN = {'Gender': gender, 'Grade': grade, 'Major': major, 'GPA': gpa,
       'Lib_Freq': lib_freq, 'Study_Mode': study_mode}

# ---- compare ------------------------------------------------------------------------------
rows = list(csv.DictReader(open(HERE / 'clean_data_820.csv', encoding='utf-8')))
assert len(rows) == N_PUB
cols = list(rows[0])[1:]
CODE_COLS = list(GEN)
ITEM_COLS = [c for c in cols if c not in GEN]
CLAIMED = CODE_COLS + [c for c in ITEM_COLS if not c.startswith('PCSQS')]

out, ok, n = [], {}, {}
for r in range(N_PUB):
    rec = {'row': r + 2, 'ID': rows[r]['ID']}
    for c in cols:
        pub = int(rows[r][c])
        if c in GEN:
            g = int(GEN[c][r])
            rec.update({f'{c}_published': pub, f'{c}_generated': g, f'{c}_diff': ''})
            hit = pub == g
        else:
            g = float(raw[c][r])
            d = pub - g
            rec.update({f'{c}_published': pub, f'{c}_generated': repr(g),
                        f'{c}_diff': '0' if d == 0 else f'{d:.2e}'})
            hit = pub == int(np.clip(np.round(g), 1, 7))
        ok[c] = ok.get(c, 0) + hit
        n[c] = n.get(c, 0) + 1
    out.append(rec)
with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, list(out[0]))
    w.writeheader()
    w.writerows(out)

print('column        cells equal to the recipe')
for c in cols:
    tag = '' if c in CLAIMED else '   (not claimed)'
    print(f'{c:<12}  {ok[c]:>3} of {n[c]}{tag}')
pc = [c for c in cols if c not in CLAIMED]
print(f'\nPCSQS items (not claimed): {sum(ok[c] for c in pc)} of {sum(n[c] for c in pc)} cells equal '
      'clip(round(latent + noise), 1, 7)')
k_ok = sum(ok[c] for c in CLAIMED)
k_n = sum(n[c] for c in CLAIMED)
print(f'demographic codes: {sum(ok[c] for c in CODE_COLS)} of {sum(n[c] for c in CODE_COLS)} cells reproduced')
print(f'UWES and BPNSS items: {k_ok - sum(ok[c] for c in CODE_COLS)} of {k_n - sum(n[c] for c in CODE_COLS)} cells reproduced')
print(f'{k_ok} of {k_n} claimed cells reproduced')
sys.exit(0 if k_ok == k_n else 1)
