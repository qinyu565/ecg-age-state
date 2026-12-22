# Third-Party Code, Model Weights, and Dataset Attributions

## 1. Public 12-Lead ECG Age Model (`vendor_lima_resnet.py`)

The 1D residual network implementation in `src/ecg_age_state/vendor_lima_resnet.py`
is adapted without architectural modification from the official repository of Lima et al.:

- **Paper:** Lima EM, Ribeiro AH, Paixao GMM, et al. Deep neural network-estimated
  electrocardiographic age as a mortality predictor. *Nature Communications*. 2021;12:5117.
  DOI: `10.1038/s41467-021-25351-7`
- **Source code:** https://github.com/antonior92/ecg-age-prediction (MIT License)
- **Pretrained weights (not bundled in this repository):** Zenodo record 4892365
  (version 1.0.0, CC BY 4.0), DOI: `10.5281/zenodo.4892365`
- **Official preprocessing (`--scale 2`):** https://github.com/antonior92/ecg-preprocessing

### Upstream MIT License (`antonior92/ecg-age-prediction`)

```text
MIT License

Copyright (c) 2021 Emilly M Lima and Antônio H Ribeiro

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Public Datasets (Not Bundled)

All public ECG recordings are hosted on PhysioNet under their respective open licenses
and must be downloaded directly from the original sources:

1. **PTB-XL v1.0.3** (CC BY 4.0): DOI `10.13026/kfzx-aw45`
2. **PTB-XL+ v1.0.1** (CC BY 4.0): DOI `10.13026/nqnf-jy09`
3. **Chapman-Shaoxing / Ningbo (`ecg-arrhythmia` v1.0.0)** (CC BY 4.0): DOI `10.13026/wgex-er52`
4. **ECGRDVQ v1.0.0** (NCT01873950, ODC-BY / PhysioNet Open Access): DOI `10.13026/C2HP45`
5. **ECGDMMLD v1.0.0** (NCT02308748, ODC-BY / PhysioNet Open Access): DOI `10.13026/C2D016`

## 3. Restricted Exercise Cohort (Not Bundled)

The **USSTDB** paired rest-and-squat ECG recordings are governed by institutional ethics
approval (Ethics Committee of Shidong Hospital Affiliated to University of Shanghai for
Science and Technology, approval no. IRB-AF63-V1.0). Raw waveforms and participant-level
tables are **not** included in this repository and are available from the corresponding
author upon reasonable request and data use agreement.
