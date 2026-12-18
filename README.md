<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:2a9d8f,50:8ab17d,100:e9c46a&height=160&section=header&text=Where%20is%20my%20package%3F&fontSize=40&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Predicting%20delivery%20outcomes%20for%201.2M%2B%20shipments%20%F0%9F%93%A6&descAlignY=60&descSize=16" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Datavidia-11.0-2a9d8f?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-pandas-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LightGBM-multiclass-8ab17d?style=for-the-badge" />
</p>

## 📦 The challenge

Every shipment ends in one of **7 outcomes**. Can we predict which one before it happens?

| Outcome | Share |
|---|---:|
| ✅ normal | 38.1% |
| 🏠 konfirmasi_alamat (address confirmation) | 21.9% |
| ⏳ tertunda_operasional (operational delay) | 14.9% |
| 🚪 gagal_antar_awal (first delivery failed) | 10.0% |
| ↩️ retur_pengirim (returned to sender) | 7.1% |
| 💥 rusak_perjalanan (damaged in transit) | 5.0% |
| ❓ klaim_hilang (lost-package claim) | 3.0% |

- **Data:** 1,243,617 training shipments and 362,245 test shipments
- **Metric:** Macro F1, so every class counts the same, including the rare ones 🎯

## 🗺️ How I approached it

Each notebook answers one question, in order:

| # | Notebook | Question |
|:-:|---|---|
| 01 | Problem understanding | What exactly are we predicting? |
| 02 | Dataset inventory | What tables do we have and how do they join? |
| 03 | Data quality | What's missing, broken, or duplicated? |
| 04 | Target analysis | How imbalanced are the classes? |
| 05 | Feature analysis | Which single features separate the classes? |
| 06 | Multivariate analysis | Which features interact? |
| 07 | Train vs. test distribution | Is the test set different from training? (No shift found ✅) |
| 08 | Data leakage | Which features secretly leak the answer? 🕵️‍♀️ |
| 09 | Entity-level patterns | Do some customers, couriers, or hubs behave differently? |
| 10 | Modeling | Baseline LightGBM with 5-fold CV |
| 11 | Modeling v2 | Improvements from the strategy below |

## 📊 Results so far

Baseline LightGBM, 5-fold stratified CV (out-of-fold):

| Metric | Score |
|---|---:|
| **Macro F1** | **0.494** (± 0.002 across folds) |
| Weighted F1 | 0.623 |
| Accuracy | 64.2% |

The big classes are easy (normal F1 ≈ 0.78); the rare ones (returns, damage, lost claims) hold the score down. So the next step, written up in [`MODELING_STRATEGY.md`](MODELING_STRATEGY.md), focuses on **raising recall for the minority classes**: smoothed out-of-fold target encoding per customer, courier, and hub, deviation features, a LightGBM + CatBoost ensemble, and per-class threshold tuning.

## 🚀 Run it

```bash
git clone https://github.com/dindawijayanto/logistics-delivery-outcome-prediction.git
cd logistics-delivery-outcome-prediction
pip install pandas polars numpy scipy scikit-learn lightgbm matplotlib seaborn jupyter
jupyter notebook
```

> The competition dataset is not included in this repo. Place it locally before running the notebooks.

<p align="center">Made with ☕ and many confusion matrices by <a href="https://github.com/dindawijayanto">Dinda</a></p>
