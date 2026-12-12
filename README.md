# Reproducing data in "Peer collaborative learning and academic engagement in university libraries: a moderated mediation model and latent profile analysis" with a random number generator

**Summary**

- The supplementary survey file `clean_data_820.xlsx` has 820 rows of 31 columns. **21 of these
  columns, 17,220 cells, are reproduced exactly** by NumPy's legacy generator with seed 42. They
  are all six demographic columns (Gender, Grade, Major, GPA, Lib_Freq, Study_Mode) and all 15
  UWES and BPNSS Likert items.
- One program produces them: `np.random.seed(42)`, then `np.random.choice` with round
  probabilities for the demographics, then `multivariate_normal` latent scores plus
  `normal(0, 1.1)` item noise, rounded and clipped to 1–7. It generates 980 rows. The file is the
  first 820 of them.
- The paper presents the file as the responses of 820 students to an online questionnaire.
  It reports "A total of 980 questionnaires were collected", and that "160 invalid responses (e.g., overly
  short completion times, patterned answers) were removed". The paper does not mention simulated or generated data.
- The remaining 10 columns (the PCSQS items) follow the same recipe in 6,895 of 8,200 cells
  (84%). The other cells differ in a structured way that is not explained.
- The paper's Tables 1–5 are recomputed exactly from this file.

**Paper.** Tang H., Shen L. "Peer collaborative learning and academic engagement in university
libraries: a moderated mediation model and latent profile analysis." *Frontiers in Psychology*
2026; 16: 1759026.
[doi:10.3389/fpsyg.2025.1759026](https://doi.org/10.3389/fpsyg.2025.1759026) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12855537).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The article has one supplementary file, `Data_Sheet_1.ZIP`. It contains `clean_data_820.xlsx`,
whose single sheet `clean_data_820` has an `ID` (1–820) and 31 coded columns:

- demographics: `Gender`, `Grade`, `Major`, `GPA`, `Lib_Freq`, `Study_Mode`;
- the Peer Collaborative Learning Quality Scale, `PCSQS_T1`–`T5` (task-oriented interaction)
  and `PCSQS_S1`–`S5` (socio-emotional support);
- the UWES-S9 engagement items `UWES_V1`–`A3`;
- the need-satisfaction items `BPNSS_R1`–`R3` (relatedness) and `BPNSS_C1`–`C3` (competence).

`clean_data_820.csv` is the sheet transcribed, every row and column.

What the paper says about the data:

- Abstract (Methods): "Using a questionnaire survey, data were collected from 820 university
  students to measure their quality of peer collaborative learning, basic psychological need
  satisfaction, and academic engagement."
- Section 3.1, Participants and procedure: "This study used convenience sampling to collect data
  via the online platform Wenjuanxing." and "A total of 980 questionnaires were collected. After
  rigorous screening, 160 invalid responses (e.g., overly short completion times, patterned
  answers) were removed, resulting in 820 valid questionnaires."
- Section 3.2, Measures: "All scales in this study used a 7-point Likert scale".
- Limitations: "The data relied entirely on student self-reports".
- Data availability statement: "The original contributions presented in the study are included
  in the article".

Table 1 reports the demographic codes as counts, for example Gender "Male 396" and "Female 424",
Grade "Freshman 209". These equal the file's counts of each code (check 2).

## Finding

All 17,220 cells of the 21 columns are produced by this program (Python, NumPy only):

```python
import numpy as np

np.random.seed(42)
n = 980                                   # rows generated; the file is the first 820

# discipline: 1 = humanities / social sciences, 2 = STEM (not a column of the file)
discipline = np.random.choice([1, 2], n, p=[0.45, 0.55])

# Gender and Major, one row at a time, depending on discipline
gender = np.zeros(n, int)
major = np.zeros(n, int)
for i in range(n):
    if discipline[i] == 1:
        gender[i] = np.random.choice([1, 2], p=[0.35, 0.65])
        major[i] = np.random.choice([1, 2, 7, 8, 9], p=[0.20, 0.40, 0.15, 0.15, 0.10])
    else:
        gender[i] = np.random.choice([1, 2], p=[0.60, 0.40])
        major[i] = np.random.choice([3, 4, 5, 6], p=[0.20, 0.50, 0.10, 0.20])

grade = np.random.choice([1, 2, 3, 4, 5], n, p=[0.25, 0.25, 0.25, 0.15, 0.10])
gpa = np.random.choice([1, 2, 3, 4, 5, 6], n, p=[0.15, 0.35, 0.35, 0.10, 0.03, 0.02])
lib_freq = np.random.choice([1, 2, 3, 4], n, p=[0.10, 0.30, 0.30, 0.30])
study_mode = np.random.choice([2, 3, 4, 5], n, p=[0.30, 0.30, 0.30, 0.10])

# latent scores: task interaction, socio-emotional support, vigor, dedication,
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
latent = np.random.multivariate_normal(mean, cov, n)

# items: latent score + normal(0, 1.1) noise, rounded and clipped to the 1-7 scale
items = {}
scales = [("PCSQS_T", 5), ("PCSQS_S", 5), ("UWES_V", 3), ("UWES_D", 3), ("UWES_A", 3),
          ("BPNSS_R", 3), ("BPNSS_C", 3)]
for f, (name, k) in enumerate(scales):
    x = np.clip(np.round(latent[:, [f]] + np.random.normal(0, 1.1, (n, k))), 1, 7)
    for j in range(k):
        items[f"{name}{j + 1}"] = x[:820, j].astype(int)

data = {"Gender": gender[:820], "Grade": grade[:820], "Major": major[:820], "GPA": gpa[:820],
        "Lib_Freq": lib_freq[:820], "Study_Mode": study_mode[:820], **items}
print("ID," + ",".join(data))
for r in range(820):
    print(str(r + 1) + "," + ",".join(str(v[r]) for v in data.values()))
```

- **Demographics: 4,920 of 4,920 cells.**
  - Each column is a `np.random.choice` with round probabilities, matching Table 1's shares.
    For example, Grade uses p = 0.25, 0.25, 0.25, 0.15, 0.10, and Table 1 prints 25.5, 24.3,
    26.0, 15.7 and 8.5%.
  - Gender and Major depend on a first "discipline" draw (humanities/social sciences 45%, STEM
    55%). In humanities/social-science rows, 35% are code 1 (male, 396 in Table 1); in STEM rows,
    60% are. Majors 1, 2, 7, 8, 9 occur only in humanities/social-science rows, and 3, 4, 5, 6
    only in STEM rows.
  - The paper uses this split as a moderator: it reports that "academic discipline
    (Humanities vs. STEM) did not significantly alter the impact of peer collaboration on
    psychological needs". The file has no discipline column. The major codes split exactly at
    the discipline draw's 0.45 cut-point (`stream_checks.py`, part A).
- **UWES and BPNSS items: 12,300 of 12,300 cells.** The program draws seven correlated latent
  scores with round means (4.1–4.8) and a correlation matrix of round values (0.3–0.7). Each
  item is its scale's latent score plus `normal(0, 1.1)`, rounded and clipped to 1–7. Each scale
  draws its noise as one `(980, k)` block.
- **Rows.** Every column is drawn for 980 rows, and the file holds rows 1–820. The paper says
  980 questionnaires were collected and 160 were removed as invalid. Here the 160 removed rows
  are the last 160 of the 980 generated rows, in every column.
- **PCSQS items** are drawn by the same program, since their noise precedes the UWES and BPNSS
  draws. The published values differ from it in 16% of cells; see *Not explained*.
- The paper does not say that any value was simulated or generated. Its generative AI statement
  reads: "The author(s) declared that generative AI was not used in the creation of this
  manuscript."

`python replay.py` regenerates every cell, writes `compare.csv` and exits non-zero on any
mismatch in a claimed column. It ends:

    demographic codes: 4920 of 4920 cells reproduced
    UWES and BPNSS items: 12300 of 12300 cells reproduced
    17220 of 17220 claimed cells reproduced

## Published vs generated values

The first three and last two rows, for 10 of the 21 reproduced columns. Generated items are
shown rounded and clipped as in the program. `compare.csv` has all 820 rows of all 31 columns,
with the unrounded generated item values.

<table>
<tr><th rowspan="2">ID</th><th colspan="2">Gender</th><th colspan="2">Grade</th><th colspan="2">Major</th><th colspan="2">GPA</th><th colspan="2">Lib_Freq</th><th colspan="2">Study_Mode</th><th colspan="2">UWES_V1</th><th colspan="2">UWES_A3</th><th colspan="2">BPNSS_R1</th><th colspan="2">BPNSS_C3</th></tr>
<tr><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th></tr>
<tr><td>1</td><td>1</td><td>1</td><td>2</td><td>2</td><td>8</td><td>8</td><td>4</td><td>4</td><td>1</td><td>1</td><td>2</td><td>2</td><td>5</td><td>5</td><td>4</td><td>4</td><td>7</td><td>7</td><td>7</td><td>7</td></tr>
<tr><td>2</td><td>1</td><td>1</td><td>3</td><td>3</td><td>3</td><td>3</td><td>2</td><td>2</td><td>3</td><td>3</td><td>4</td><td>4</td><td>6</td><td>6</td><td>4</td><td>4</td><td>5</td><td>5</td><td>3</td><td>3</td></tr>
<tr><td>3</td><td>2</td><td>2</td><td>2</td><td>2</td><td>4</td><td>4</td><td>3</td><td>3</td><td>2</td><td>2</td><td>3</td><td>3</td><td>6</td><td>6</td><td>3</td><td>3</td><td>7</td><td>7</td><td>5</td><td>5</td></tr>
<tr><td>819</td><td>2</td><td>2</td><td>2</td><td>2</td><td>2</td><td>2</td><td>2</td><td>2</td><td>1</td><td>1</td><td>4</td><td>4</td><td>3</td><td>3</td><td>3</td><td>3</td><td>2</td><td>2</td><td>5</td><td>5</td></tr>
<tr><td>820</td><td>2</td><td>2</td><td>4</td><td>4</td><td>2</td><td>2</td><td>3</td><td>3</td><td>2</td><td>2</td><td>2</td><td>2</td><td>3</td><td>3</td><td>4</td><td>4</td><td>4</td><td>4</td><td>2</td><td>2</td></tr>
</table>

## Supporting observations

From `python checks.py` (no generator) and `python stream_checks.py` (seed-42 stream):

1. **The paper's tables are computed from this file.** These all equal the file exactly:
   - Table 1: every frequency (Gender 396/424, Grade 209/199/213/129/70, and so on).
   - Table 4: the mean, SD, minimum and maximum of all five scale scores (task-oriented
     interaction 4.62, 1.09, 1.00, 7.00; academic engagement 4.18, 0.93, 1.44, 6.56).
   - Table 3: all ten correlations between the scale means (0.382 to 0.440).
   - Table 2: all five Cronbach's α (0.777, 0.766, 0.706, 0.702, 0.817).
   - Table 5 and Figure 3: OLS on the file gives total effect 0.375, path a 0.469, direct effect
     0.179 and indirect effect 0.196, as printed.

   So the published results rest on the generated values, including the PCSQS columns.
2. **The probabilities are round numbers, and the data pin them down.** For each
   `choice` column, the published codes and the uniform draws bound each cut-point to a narrow
   interval. All 25 recipe cut-points fall inside their intervals; the widest is 0.0080.
   Examples: Grade (0.2500, 0.2505] for 0.25; GPA (0.5000, 0.5001] for 0.50;
   gender in STEM rows (0.5945, 0.6006] for 0.60.
3. **The stream positions run without gaps.** The program consumes uniform draws 0–979
   (discipline), 980–2939 (gender and major, alternating per row), 2940–3919 (Grade), 3920–4899
   (GPA), 4900–5879 (Lib_Freq) and 5880–6859 (Study_Mode). The published rows use the first 820
   draws of each 980-draw block.

## Not explained

- **PCSQS items (10 columns, 8,200 cells).** 6,895 cells equal the recipe that reproduces the
  UWES and BPNSS items. Task items match in 3,514 of 4,100 cells and socio-emotional items in
  3,381 of 4,100 (`stream_checks.py`, part B). The differences have a structure:
  - In 308 rows only task items differ, and in 394 rows only socio-emotional items differ. No row
    differs in both. The other 118 rows match in all ten items.
  - Differences are mostly +1 (978 cells), against 313 cells of −1 and 14 cells of ±2.
  - For item j, published minus recipe correlates (r = 0.50–0.63) with column j of the next
    980 × 5 block of normal draws in the same stream.

  This suggests a further random step after the item noise that changed one of the two PCSQS
  subscales per row. We did not find its form, so the PCSQS columns are not counted as
  reproduced.
- **Codes 3 and 6 of Major** both have 92 rows, the counts of "Science" and "Medicine" in
  Table 1. The file does not say which code is which.
- **Study_Mode** is coded 2–5 in the file; there is no code 1.

## Open checks

- The form of the PCSQS modification (above).
- Tables 6–8 and Figures 4–5 (moderation, latent profile analysis) were not recomputed.
- No earlier version of the work (thesis, preprint) was looked for.
- The appendix questionnaire was not compared with the item columns.

## Status

- Found with `rngdetect` version 0.3.0 (PMC Open Access supplementary-spreadsheet screen, 2026-12-12).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- `np.random.choice(a, size, p=p)` uses one `random_sample()` double per value and returns
  `a[searchsorted(cumsum(p), u, side="right")]`. That is why each column is a monotone step
  function of its block of uniform draws.
- `multivariate_normal` draws a `(980, 7)` block of standard normals and multiplies it by
  `sqrt(s) * v` from the SVD of `cov`. The normals start right after uniform draw 6,859. The
  item-noise blocks follow in scale order: PCSQS_T, PCSQS_S, UWES_V, UWES_D, UWES_A, BPNSS_R,
  BPNSS_C.
- **The screen's blocks.** The screen fitted Grade (draws 2940–3759) and part of GPA (draws
  4446–4577) as `a + b * u`, rounded. `rngdetect_replay_kit/` replays those fits: 712 of 769
  claimed Grade values and 129 of 129 GPA values, so its `replay.py` exits non-zero. A rounded
  straight line only approximates `choice`, whose cut-points (0.25, 0.50, 0.75, 0.90 for Grade)
  are not equally spaced. `replay.py` here uses `choice` itself and reproduces both columns in
  full, from the same draws.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Data_Sheet_1.ZIP/clean_data_820.xlsx [clean_data_820] | `np.random.seed(42)`, then `0.3446902304760064 + 4.308699163703046 * np.random.random_sample(3760)` | `rng(42)`, then `0.3446902304760064 + 4.308699163703046 * rand(3760, 1)` | 2940–3759 | 712 of 769 |
| F1B2 | Data_Sheet_1.ZIP/clean_data_820.xlsx [clean_data_820] | `np.random.seed(42)`, then `1.06 + 2.89 * np.random.random_sample(4578)` | `rng(42)`, then `1.06 + 2.89 * rand(4578, 1)` | 4446–4577 | 129 of 129 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `clean_data_820.csv` | the supplementary sheet `clean_data_820`, transcribed |
| `replay.py` | regenerates all 31 columns, writes `compare.csv`, fails on any mismatch in the 21 claimed columns |
| `compare.csv` | published, generated (unrounded for items) and diff for every cell |
| `checks.py` | Tables 1–5 recomputed from the file; no generator |
| `stream_checks.py` | cut-point intervals of the `choice` columns; the PCSQS difference pattern |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python stream_checks.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "The author(s) declared that financial support was received for this work and/or its publication. This work was supported by Research on the Innovation of Precise Supply Mechanism for Compulsory Education under the New Situation of Population Structure (2024AH053242), Research on Anhui Provincial Outstanding Young Teacher Cultivation General Project (YQYB2024060), and Research on Anhui Provincial Teaching Research Project (2023jyxm0794)."
