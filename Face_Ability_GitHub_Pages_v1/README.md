# Face Ability Research Tool — population-percentile update (v2)

This is an **update to the existing GitHub Pages site**, not a new model fit. It implements the Part 1 principle of estimating the probability of being below the **uncertain population 2.5th percentile**, while retaining the optional fixed-threshold result separately.

## Files to update in the existing GitHub repository

The public repository currently hosts this website inside the folder `Face_Ability_GitHub_Pages_v1/`.

1. Replace `Face_Ability_GitHub_Pages_v1/index.html` with **this ZIP's** `index.html`.
2. Replace `Face_Ability_GitHub_Pages_v1/worker.js` with **this ZIP's** `worker.js`.
3. Replace `Face_Ability_GitHub_Pages_v1/app/model.py` with **this ZIP's** `app/model.py`.
4. Add **this ZIP's** `data/part3_bottom_2_5_cutoff_draws.csv` to `Face_Ability_GitHub_Pages_v1/data/`.

**Keep** your existing `Face_Ability_GitHub_Pages_v1/data/part2_posterior_all_ages.csv` unchanged. It is required for the full-age model and is **not duplicated in this small update ZIP**.

Use GitHub's file Edit/Upload interface to make the four changes; commit them to `main`. If GitHub briefly shows a missing-file error after an incomplete upload, finish all four files and reload the page. In an ideal update these would be committed together.

The working address remains:
https://jjtree2001.github.io/face-ability-research-tool/Face_Ability_GitHub_Pages_v1/

If publishing from a different folder, preserve the same relative paths.

## What changes

The headline result is now `P(latent ability < pooled 2.5th-percentile threshold | data)`. For each of 6,000 *aligned* model parameter draws, the reference cutoff was computed from the skew-normal latent distribution pooled over the observed age/gender composition (N=2076); the same draw's threshold is compared with the individual's ability conditional on the four observed scores. Both the individual's uncertainty and the population threshold's uncertainty are integrated; new-person likelihood weighting of the parameter draws is preserved.

The median reference percentile is −2.598, with 95% posterior interval [−2.748, −2.445]. This **is not age-normed or nationally representative**, and the test versions/measurement model are unchanged. The original fixed threshold, such as −1.7, remains visible as a separate optional result. The graph shows the median population cutoff as a visual guide; its shaded area is not the same quantity as the headline probability because the latter integrates threshold uncertainty.

The percentile file contains **6,000 ordered cutoff draws**, computed by the earlier `Part3_Uncertain_Population_Threshold_Check` using the exact full-age posterior on GitHub. Do not sort, shuffle, or change the ordering of either CSV without regenerating them together.

## Expected four-case results in full (6,000-draw) mode

| Participant | Expected P(bottom 2.5%) |
|---|---:|
| 978136, age 22 | 99.36% |
| 963858, age 55 | 99.26% |
| 952671, age 55 | 96.04% |
| 966211, age 28 | 87.87% |

These are an **in-sample consistency check**, not independent validation. Site deployment should be tested against these cases after updating.

## Requirements and limitations

The browser needs an internet connection to download the Pyodide runtime, the same 6,000 full-age posterior draws, and the cutoff file. Scores remain within the visitor's browser. Research use only; no clinical diagnosis; uncertainty and sampling limitations of the model still apply. Updating the source code on GitHub publishes it publicly, so inspect changes before committing.
