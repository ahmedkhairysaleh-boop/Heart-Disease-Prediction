# Heart Disease Prediction — CSE271 Project

This is our spring 2026 project for CSE271 (Data Science Methodology) at EUI.
We took the UCI Heart Disease dataset, cleaned it up, ran two regressions and
two classifiers (plus a bonus Random Forest each), and built a Streamlit
dashboard you can actually click around in.

**Team leader:** Yehia Mourad 23-101196
**Course:** CSE271,
**University:** Egypt University of Informatics, Faculty of Engineering

---

## What we did

Two questions, same dataset:

1. Can we predict whether a patient has heart disease? (yes/no)
2. Can we predict their max heart rate during exercise? (a number, in bpm)

The classification side worked well. The regression side sort of worked —
R² landed around 0.33, which we explain below. We trained the four required
models from the lectures plus a bonus Random Forest for each task, so six
models total.

If you only read one line: **Logistic Regression is the model we'd
actually use.** It catches 90% of the disease cases in the test set, which
is the metric that matters when you're screening patients.

---

## The dataset

- **Where it's from:** UCI Machine Learning Repository, via Redwan Karim
  Sony's [Kaggle mirror](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
- **Hospitals included:** Cleveland, Hungary, Switzerland, VA Long Beach
- **Size:** 920 rows originally, 918 after cleaning
- **What we're predicting:** the `num` column (severity 0–4) collapsed
  into `target` (0 = healthy, 1 = disease)

### How we cleaned it

We stuck strictly to what Lecture 3 allowed — drop, mean, median. No mode
imputation anywhere.

- Dropped `id`, `ca` (66% missing), `thal` (53% missing), `slope` (34% missing)
- Dropped 2 rows that were missing `restecg`
- Mean imputation for `trestbps` and `thalch` (these are roughly symmetric)
- Median imputation for `chol`, `oldpeak`, `fbs`, `exang` (skewed or binary)
- Binarized `num` to 0/1
- One-hot encoded `cp`, `restecg`, and `dataset`
- StandardScaler on the numeric columns
- 80/20 train-test split, stratified, `random_state=42`

---

## Results

### Regression — predicting max heart rate

| Model | R² | RMSE (bpm) |
|-------|-----|------------|
| Linear Regression | 0.332 | 20.08 |
| Ridge Regression (α=1.0) | 0.33 | 20.1 |
| Random Forest Regressor (BONUS) | 0.206 | 21.88 |

Linear and Ridge are basically tied. The Random Forest does *worse*, which
surprised us at first — turns out 700ish training rows isn't enough for
100 trees and it just memorizes noise.

About the R² of 0.34: max heart rate depends on a lot of stuff that isn't
in this dataset (fitness level, beta-blocker use, effort on the day, etc).
So 34% of variance explained is honestly about as good as we can do here.

### Classification — does this patient have heart disease?

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| Logistic Regression | 0.837 | 0.821| 0.902| 0.860 | 0.928 |
| kNN (k=7) | 0.826 | 0.818 | 0.882 | 0.849 | 0.889 |
| Random Forest (BONUS) | 0.837 | 0.833 | 0.882 | 0.857 | 0.921 |

Logistic Regression wins on recall and AUC, and that matters more than
accuracy here — a missed diagnosis is way worse than a false alarm.

---

## What's in this repo

```
.
├── app.py                          # Streamlit dashboard
├── Code.ipynb    # Main notebook (everything happens here)
├── heart_disease_uci.csv           # Raw data
├── heart_disease_cleaned.csv       # Cleaned data, used by the dashboard
├── requirements.txt                # Python packages you need
├── figures/                        # The 8 PNGs used in the report and slides
├── Report.docx    # The full report
├── presentation.pptx       # Slides
└── README.md                       
```

---

## Running the dashboard

```bash
# Clone it
git clone [https://github.com/23-101170-ux/Heart-Disease-Prediction-CSE271]
cd heart-disease-cse271

# Optional but recommended — make a virtual env
python -m venv .venv
# On Windows:
.venv\Scripts\Activate.ps1
# On Mac/Linux:
source .venv/bin/activate

# Install everything
python -m pip install -r requirements.txt

# Launch
python -m streamlit run app.py
```

It'll open in your browser at `http://localhost:8501`. Stop it with
`Ctrl + C` in the terminal.

If `streamlit run app.py` doesn't work, use `python -m streamlit run app.py`
instead — that fixed it on Windows for us.

### Running the notebook

The notebook is where all the numbers come from — if you want to verify
anything in the report, run this:

```bash
python -m pip install jupyter
jupyter notebook heart_disease_simple_2.ipynb
```

Or just open it in Google Colab. Same thing.

---

## What the dashboard does

Four pages on the left sidebar:

- **Overview** — dataset summary, top-level numbers, what each feature means
- **Visualizations** — class balance, age histograms, correlation heatmap,
  hospital-by-hospital comparison
- **Model Results** — all the metrics tables, confusion matrices, ROC
  curves, regression scatter plots
- **Predict** — punch in a patient's details, get a prediction back

A few interactive bits we added that we're proud of:

- A **color theme picker** in the sidebar — including a colorblind-safe
  palette, since the default red/green is hard to read for ~8% of men
- A **hospital filter** so you can isolate one of the four hospitals
  and see how that hospital's data looks on its own
- A **decision threshold slider** on the Predict page — drag it from
  0.5 down to 0.3 and watch the recall go up and the false negatives drop
- A **compare two patients** mode where you fill in two profiles
  side-by-side, useful for sanity checking what features the model
  actually cares about

---

## Team

| Member | EUI ID | What they did |
|--------|--------|---------------|
| Yehia Mourad (Lead) | [23-101196] | Data Cleaning - Visualization - Classification Models - Train/Test Split and Scaling - Dashboard - PPT - Report |
| [Kareem Shaaban] | [23-101170] | Data Cleaning - Visualization - Regression Models - Train/Test Split and Scaling - Dashboard - PPT - Report - Video |
| [Ahmed Khairy] | [23-101243] |  Data Cleaning - Visualization - Classification Models - Train/Test Split and Scaling - Dashboard - PPT - Report |
| [Mohamed Yasser] | [23-101102] | Data Cleaning - Visualization - Regression Models - Train/Test Split and Scaling - Dashboard - PPT - Report - Video |
| [Yasseen Mourad] | [23-101198] | Data Cleaning - Visualization - Classification Models - Train/Test Split and Scaling - Dashboard - PPT - Report |
| [Omar Yasser] | [24-101451] | Data Cleaning - Visualization - Classification Models - Train/Test Split and Scaling - Dashboard - PPT - Report |


---

## A note on AI use

We used Claude (by Anthropic) for parts of this project — mostly for
scaffolding boilerplate code, debugging when something broke, and
drafting prose for the report. Every line was read, tested, and edited
by the team. Screenshots of the prompts and our edits live in
`ai_audit_trail/`, and the full disclosure is in Appendix A of the
report.

---

## Disclaimer

This is a class project. Don't use these predictions for anything real —
go see a doctor. The model is trained on data from the late 80s and
early 90s on patients from four specific hospitals; it doesn't generalize
to actual modern populations and we don't claim it does.
