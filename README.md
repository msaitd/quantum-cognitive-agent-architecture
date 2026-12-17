# Quantum cognitive agent architecture

Code for the synthetic demonstrations in *Toward a Quantum Cognitive Agent Architecture: From Quantum-Like Cognition to Hybrid Quantum-Classical AI and Quantum-Native Cognitive Agents*, by Mehmet Sait Dündar.

## Reproduce

Tested with CPython 3.14.11 on Windows, NumPy 2.4.4 and Matplotlib 3.11.0. No quantum SDK, device, private dataset, login or online service is needed to run the experiments. In a clean environment:

```console
python -m pip install -r requirements.txt
python run_all.py
```

Run `python -m unittest -v test_qca` for the eight regression checks alone. Each full run replaces the generated files in the local, ignored `outputs/` folder. Random generators are NumPy default_rng with integer seeds. Small floating-point differences can occur across BLAS implementations. Arial is used if available.

## Modules

- `simulation_qq.py` checks the binary projective QQ identity against shared and independent classical copying (5,000 draws, seed 20260625). It also compares matrix and affine descriptions of 1,000 channels (seed 20261217).
- `vqc_demo.py` simulates an eight-parameter policy on XOR with CX, CZ and no two-qubit gate. States are indexed by two bits, most significant first. Output 0 is read on the first qubit. Seed 3 with CX starts near 0.40956. CX already represents parity at zero angles.
- `order_agent.py` trains on one hidden-rotation task, transfers a frozen CZ policy to 100 settings including training, then compares calibrated models on new axes. Seeds 0–99 initialise policies. Seeds 81400–81499 determine calibration and test axes and binomial noise. Each test pair is evaluated in both orders. Reward is exact conditional accuracy, not a sampled test proportion. Gate tests are separate from the reported pass-through policy.
- `figures.py` reads the generated CSV files and makes figures 1–7 locally. Run this last.
- `test_qca.py` cross-checks derivatives, statevector evolution, both measurement orders, classical controls, gate behaviour, limits and calibration selection.

## Reading the results

**Agreement checks (section 7.1).** The console reports three maximum absolute errors across 1,000 channels: one for each of the two opposite initial states and one for the average of their residuals. In `affine.csv`, `error_full` is the error for the first state and `error_paired` is the error for the average. The opposite-state error is `q_minus - skew + drift`. The console uses unrounded values, so the last digits can differ from calculations on the CSV.

**Policy transfer (section 7.2).** Regret is `bayes - CZ` in `grid.csv`. The full grid contains 100 policies × 100 settings (mean regret about 1.19128e-5). The article reports the other console line: exclude only the 100 rows where `(alpha_deg, delta_deg, lambda) = (90, 30, 0)`. The remaining 9,900 rows have mean regret about 1.16143e-5 and maximum regret about 0.00084.

The agreement residual is AB minus BA. A zero value is not a quantum witness. In the calibration task the target is the difference of agreement probabilities between two labelled channels **at a fixed order**. This equals the positive-channel order residual only for matched attenuation. Each row of transfer.csv is one paired replicate. For each of the twelve designs (including four matched-mean controls), compare cross minus ridge within a row and divide the sample standard deviation by the square root of the number of replicates for a Monte Carlo standard error. Positive gaps favour the cross-product restriction. With 12 pairs and 16 shots per sign, expect approximately +0.01668 for matched attenuation and −0.01958 for unequal attenuation. The exact parity decoder is classical. Neither benchmark demonstrates quantum advantage or validates a cognitive model in humans.

## Revisions and scope

The [earlier two-script version](https://github.com/msaitd/quantum-cognitive-agent-architecture/tree/bd9e705f2f146bd5e42b2e573a406657b6f459d7) is preserved for comparison. In that version, separately clipping the two agreement cells could produce a sum above one. The current classical control instead builds a normalised four-cell table. Its residual distribution should not be compared as if it were the same baseline. The new policy and calibration experiments are separate from the original XOR example.

## Author and citation

Mehmet Sait Dündar, Medical Imaging Techniques, Halil Bayraktar Health Services Vocational School, Erciyes University, Kayseri, Türkiye. [ORCID: 0000-0002-0336-4825](https://orcid.org/0000-0002-0336-4825).

When citing the software, include the repository URL and the commit identifier used for the run. No external research funding was received.

## Licence

The [MIT licence](LICENSE) covers the code. This repository contains only source files and project documentation. Simulation outputs, figures, the manuscript and submission files are not included.
