# Heat Diffusion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/egemenbaha/heat-diffusion/blob/main/03_HeatDiffusion.ipynb)

**Can the temperature measured at one location predict the cooling curve at a second sensor?**

Egemen Baha BARUTCU · Engineering Physics and Data Science · December 2026

[Notebook source](03_HeatDiffusion.ipynb) · [Validation record](validation.json)

## Reference result

Grid refinement at 16 s yields an observed order of 2.00007. The median held-out temperature RMSE is 0.25424 K over 100 pairs of synthetic sensor records.

![Heat Diffusion results from an isolated CPU run](reference.png)

## What the checks establish

The finite-difference solver is checked against an analytic solution. A high-frequency perturbation tests the stability bound. The two sensors share an ideal rod model, so heat loss and calibration drift remain untested.

## Run in Colab

Open the notebook and select a standard CPU runtime with High-RAM off. Choose **Runtime → Run all**. The notebook includes its inputs and needs no other project or mounted Drive. Download `HeatDiffusion-validation.json` from the Files panel to retain a new record before disconnecting. Reading the reference figure and JSON requires no runtime.

## Run locally

From the extracted project directory, create a fresh Python environment. The packages in `requirements.txt` match the tested local CPU environment with Python 3.14.6.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

The Python script saves `HeatDiffusion-figure.png` and `HeatDiffusion-validation.json` in the working directory. Running it again replaces those two outputs. The reference files remain unchanged.

## Reproducibility

The file `validation.json` contains an isolated local CPU run and this project's section of the earlier combined Colab CPU run. It records versions, measured values and 2 cross-runtime comparisons. Tolerances measure numerical repeatability. They do not measure scientific uncertainty. Execution times include different plotting and import costs.

## Further investigation

Compare the decay of the highest spatial mode at the two step sizes. Explain why the two curves correspond to different elapsed times.

## Source study

[Original solver, tests and tables](https://github.com/egemenbaha/scientific-computing/tree/21fbbc69f6cfe8da533fd7454ee6c479c1573795/01-heat-equation)
