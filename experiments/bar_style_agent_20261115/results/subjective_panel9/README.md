# Subjective scores for nine FMA songs

[Song-level scores](scores.csv) cover nine songs and four methods. Each cell contains one reported subjective score. We weight songs equally. First and second places are determined within each song.

| Method | Mean score | First | Second |
| --- | ---: | ---: | ---: |
| Harness | **83.11** | 9 | 0 |
| Self-Refine | 74.44 | 0 | 5 |
| ReAct | 74.33 | 0 | 4 |
| Workflow | 57.33 | 0 | 0 |

Harness leads the runner-up by 4–7 points per song, with a mean lead of **5.22**. For each song we subtract the largest of the three baseline scores from the Harness score. Averaging those differences allows the strongest baseline to vary across songs. Comparing the two highest method means instead gives 83.11 − 74.44 = 8.67 points.

## Scope

The song IDs match the nine shared Harness and ReAct completions in the [20-song experiment](../panel20_metrics.json). Workflow and Self-Refine each completed two songs in that experiment. The four scores per song here do not establish that all methods produced full-song outputs in that run.

The source table contains no individual ratings, scale endpoints, participant details, listening or blinding protocol, aggregation rule for raters, or identifiers for the exact outputs assessed. These results support a descriptive comparison of the supplied scores. We keep them separate from the [individual text-only model ratings](../l1l3_simple_scores.json) and [pairwise model judgments](../l1l3_pairs.json). The archived model field L2 corresponds to G2 (whole-song structure).

## Reproduce the summary

Run this command in this directory using Python 3.8 or newer. Only the standard library is required.

~~~sh
python3 summarize.py | diff -u summary.json -
~~~

The script verifies the nine IDs against the Harness/ReAct pair list, checks the reported runner-up for each song and recomputes [summary.json](summary.json) from the CSV. No model judgments enter the calculations. [The LaTeX table](subjective_panel9.tex) reports the song scores and margins.
