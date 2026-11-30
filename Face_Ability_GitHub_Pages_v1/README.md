# Face Ability Research Tool — GitHub Pages edition (v1)

This is the **same Bayesian measurement engine as the local Python v3 app**, adapted to run in a browser using Pyodide (WebAssembly). The site is static and can be hosted *entirely* on GitHub Pages. It does not use a Python server or transmit assessment inputs to any backend.

## Publish on GitHub (account `jjtree2001`)

1. On GitHub, create a **public** repository named `face-ability-research-tool` (or another name).
2. Upload the **contents of this folder** to the repository's default branch, preserving `index.html`, `worker.js`, `app/model.py` and `data/part2_posterior_6000.csv`.
3. In **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, select `main` and **/(root)**, then **Save**.
4. Open `https://jjtree2001.github.io/face-ability-research-tool/` (change the path if you picked another repo name). GitHub provides the actual live address once published.

This package has not been uploaded to your account automatically. GitHub repository creation and enabling Pages require your action. After the repository exists and the GitHub integration has permission, it may be possible to upload updates through the GitHub connector.

## Age range

The included posterior export supports **ages 25–35**. To serve the full fitted model **ages 6–100**, first run the original Mac app's R posterior-export helper (no model refit), generating `part2_posterior_all_ages.csv`. Copy that file into this site's **`data/`** folder and publish it to GitHub along with the site. On loading, the app detects this file and enables ages 6–100. It does not and must not infer unsupported age values.

**Note:** If you haven't copied `part2_posterior_all_ages.csv`, the public site will correctly remain limited to 25–35. This distinction cannot be bypassed by changing the browser form.

## Running / testing locally

Because modern browsers restrict `file://` workers and network fetches, do **not** double-click `index.html`. In a terminal, run `python3 -m http.server 8001` from this folder and open `http://127.0.0.1:8001`. Alternatively, on a Mac double-click `preview-on-mac.command` and visit `http://127.0.0.1:8123/`. An internet connection is required to load the Pyodide runtime and scientific Python libraries, including on first visit. On first load, initialisation can take a while, and a slower browser may take longer for full posterior mode.

## What happens to participant data?

Data entry and posterior calculations happen **locally in each visitor's browser**. The site makes ordinary GET requests for the fixed model code and posterior data and loads Pyodide runtime files from a version-pinned public CDN. It does **not** send entered test scores to a server, nor does it store entered scores between visits. Visitors can explicitly download their results. The site host/CDN may receive visitors' IP addresses and other normal web request metadata.

**Check the full-age posterior CSV before publishing:** it should contain model parameter draws only, not participant-level information or identifiers. The included fallback CSV contains parameter draws only.

## Scientific cautions

- Research prototype only; not independently validated for individual prediction or clinical DP diagnosis.
- Enter only the precise test versions/scoring used in model fitting.
- A selected fixed threshold of −1.7 **is not the population 2.5th-percentile threshold**; calibration is outstanding.
- The model includes ages/recorded gender; age extrema sparsely represented; binary gender coding; measurement invariance not demonstrated.
- Check cross-browser numeric agreement against the local Python implementation before using in a study.
- Site code and model parameter draws are openly downloadable when published.

## Contents

- `index.html` — same responsive site with explanatory four-test and −2 SD sections.
- `worker.js` — Pyodide bootstrap and in-browser calculation worker.
- `app/model.py` — original four-test Bayesian posterior inference engine, unmodified.
- `data/part2_posterior_6000.csv` — model parameter draws, ages 25–35.
- `.nojekyll` — ensures GitHub Pages serves files without Jekyll processing.
