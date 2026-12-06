PLATEAU_70 — separate browser tool release candidate

Genuine exported 6000 draws and age basis included. No participant-level records included.
Upload the entire Face_Ability_GitHub_Pages_PLATEAU_70 folder alongside the old v1 folder, not over it. Use the resulting GitHub Pages URL for testing.
Initial native checks: conditional prior and quantile checks passed; age-30 worked example passed grid/quadrature refinement; three additional Fast-mode profiles returned finite results. Full-mode and remaining refinement checks exceeded execution limits here; browser/Pyodide validation remains outstanding. Do not treat as a validated release.
Run python tests/check_export.py locally with numpy, scipy and pandas for the full native check suite. Test Fast and Full in browser, particularly borderline cases. The old site remains unchanged.
