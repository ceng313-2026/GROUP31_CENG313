# GROUP31_CENG313

CENG313 Introduction to Data Science, course project

## Group

**Group ID:** 31

| Name | Student ID | GitHub |
|---|---|---|
| Enes Tekneci | 23118080705 | [enesTekneci](https://github.com/enesTekneci) |
| Marziye Can | 23118080706 | [Marziyecann](https://github.com/Marziyecann) |

## Competition

[MAP - Charting Student Math Misunderstandings](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings) (Kaggle, final submissions closed 15 Oct 2025, late submissions accepted)

From a student's multiple-choice answer and written explanation, predict `Category:Misconception`. For example, `True_Correct:NA` means a right answer with correct reasoning, and `False_Misconception:Incomplete` means a wrong answer whose explanation shows the `Incomplete` misconception. Up to 3 ranked guesses are allowed per row, scored with MAP@3: a right label at rank 1, 2 or 3 earns 1, 1/2 or 1/3 points.

## Dataset

`train.csv` has 36,696 student answers to 15 maths questions: the question, the chosen answer, the student's explanation and the label. After dropping 736 exact copies, 35,960 rows and 65 different labels remain. The labels are very unequal: `True_Correct:NA` covers 40 % of the rows, while 24 labels have fewer than 10. The real test set (about 16,000 rows) is hidden and only used when Kaggle re-runs a submission.

## Approach

- **Assignment 1:** TF-IDF on words and character pieces with logistic regression, plus two rules from the EDA. A label must agree with whether the chosen answer is right, and it must have been seen for that question in the training data.
- **Assignment 2:** the average of two models, followed by the same rules. The first is one TF-IDF + logistic regression model per question, the second is a fine-tuned `microsoft/deberta-v3-base`. The settings of the TF-IDF model were chosen with 5-fold cross-validation and the blend weight (0.5) on fold 0. No setting was chosen on the hold-out set; it was used for the final comparison and the error analysis.

## Results

All validation scores are MAP@3 on the same 20 % hold-out set (7,192 rows).

| | Model | Validation | Kaggle public | Kaggle private |
|---|---|---|---|---|
| A1 | Majority (3 most frequent labels) | 0.5403 | n/a | n/a |
| A1 | TF-IDF + logistic regression | 0.9167 | n/a | n/a |
| A1 | TF-IDF + logistic regression + EDA rules (baseline) | 0.9196 | 0.90732 | 0.90760 |
| A2 | One TF-IDF model per question + EDA rules | 0.9208 | n/a | n/a |
| A2 | DeBERTa-v3 + EDA rules | 0.9196 | n/a | n/a |
| A2 | **Blend + EDA rules (final)** | **0.9287** | **0.92184** | **0.91908** |

The final model is 0.0091 better than the baseline on the hold-out set (95 % bootstrap interval 0.0056 to 0.0126) and 0.0115 better on the private leaderboard. It is weaker on the rare category `False_Correct`; see the error analysis in the Assignment 2 notebook.

Winning private score on the leaderboard: 0.94919.

## Kaggle submission history

| Date | Model | Public | Private | Screenshot |
|---|---|---|---|---|
| 13 Nov 2026 | Assignment 1 baseline | 0.90732 | 0.90760 | [link](submissions/assignment1_late_submission.png) |
| 29 Dec 2026 | Assignment 2 blend (final) | 0.92184 | 0.91908 | [link](submissions/assignment2_late_submission.png) |

## Repository layout

```
├── assignment1_eda_baseline.ipynb   Assignment 1: EDA & baseline
├── assignment2_solution.ipynb       Assignment 2: proposed solution
├── run_classic_experiments.py       5-fold experiments with the TF-IDF models (CPU)
├── run_extra_checks.py              kNN, decision tree and class weights on the same folds (CPU)
├── train_transformer.py             DeBERTa training (GPU)
├── kaggle_submit.py                 Self-contained script for the Assignment 1 late submission
├── kaggle_submit_a2.py              Self-contained script for the Assignment 2 late submission
├── requirements.txt                 packages for the notebooks
├── requirements-colab.txt           versions to install on Colab
├── src/
│   ├── data.py                      loading, target, is_correct feature, text cleaning, splits
│   ├── models.py                    baselines, label rules, cross-validation, per-question models, blend
│   ├── transformer.py               DeBERTa fine-tuning and prediction
│   └── utils.py                     plots, MAP@3 metric, bootstrap interval, writing submission.csv
├── tests/                           pytest tests for src/ and the Kaggle script
├── artifacts/                       saved scores and probabilities read by the Assignment 2 notebook
├── data/                            Kaggle data (not committed)
└── submissions/                     score screenshots
```

## Getting the data

First get the code:

```bash
git clone https://github.com/ceng313-2026/GROUP31_CENG313.git
cd GROUP31_CENG313
```

Then get the data:

1. Join the competition on Kaggle and accept the rules.
2. Download it from the competition's *Data* tab (*Download All*). With the Kaggle API instead, run `pip install kaggle`, create a token (Kaggle → Settings → API → *Generate New Token*) and save it in `~/.kaggle/access_token` first:
   ```bash
   kaggle competitions download -c map-charting-student-math-misunderstandings
   ```
3. Unzip into `data/` from the repository root, so that you have `data/train.csv`, `data/test.csv` and `data/sample_submission.csv`:
   ```bash
   unzip map-charting-student-math-misunderstandings.zip -d data
   ```
   On Windows, right-click the zip → *Extract All…* and choose the `data` folder.

## Running the notebooks

Python 3.12, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

| Notebook | Runtime (laptop CPU) | View | Run |
|---|---|---|---|
| Assignment 1 | 3 to 4 minutes | [GitHub](assignment1_eda_baseline.ipynb), [nbviewer](https://nbviewer.org/github/ceng313-2026/GROUP31_CENG313/blob/main/assignment1_eda_baseline.ipynb) | [Open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP31_CENG313/blob/main/assignment1_eda_baseline.ipynb) |
| Assignment 2 | about 2 minutes | [GitHub](assignment2_solution.ipynb), [nbviewer](https://nbviewer.org/github/ceng313-2026/GROUP31_CENG313/blob/main/assignment2_solution.ipynb) | [Open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP31_CENG313/blob/main/assignment2_solution.ipynb) |

On Colab, the setup cell at the top of each notebook gets the code, the packages and the data. It needs a Kaggle token, as explained in Section 0 of the Assignment 2 notebook. On Colab's CPU a notebook can take more than 10 minutes.

On another machine the Assignment 1 baseline can differ in the fourth decimal (on Colab it scored 0.9198 instead of 0.9196), because logistic regression stops at an approximate solution. The final model scored 0.9287 on both.

Run the notebooks from the repository root so that `from src... import` works. Keep the scikit-learn version of `requirements.txt`: other versions build different folds.

### Repeating the Assignment 2 experiments

The Assignment 2 notebook reads the slow results from `artifacts/`. To create them again:

```bash
python run_classic_experiments.py            # CPU, about 7 minutes
python run_extra_checks.py                   # CPU, about 3 minutes
python train_transformer.py --mode fold0     # GPU
python train_transformer.py --mode holdout   # GPU
```

`train_transformer.py` also needs PyTorch and Transformers, which are preinstalled on Colab. On Colab, run the setup cell of the Assignment 2 notebook first: it gets the code, the data and the right package versions. On another GPU machine, run `pip install -r requirements.txt -r requirements-colab.txt torch transformers sentencepiece`.

Tests: `pip install pytest torch transformers`, then `python -m pytest`. Tests that need the Kaggle data are skipped if `data/` is empty.

## Kaggle late submission

This is a code competition, so predictions must come from a Kaggle notebook (with internet turned off) that writes `submission.csv`. For Assignment 1, paste [`kaggle_submit.py`](kaggle_submit.py) into a new notebook on the competition page, choose *Save Version → Save & Run All*, and submit the `submission.csv` from the version's output.

For Assignment 2, use [`kaggle_submit_a2.py`](kaggle_submit_a2.py) in the same way, with the folder `models/deberta_full` attached as an input. `python train_transformer.py --mode full` creates this folder; upload it as a private Kaggle dataset. The script uses a GPU if there is one. We ran our submission without a GPU, and scoring took a little over 1 hour (the limit is 9 hours).

## Progress log

| Date | Who | What |
|---|---|---|
| 13 Nov 2026 | Enes | Project structure, data loading, preprocessing, baseline models, Kaggle late submission |
| 13 Nov 2026 | Marziye | Plot helpers, MAP@3 metric, problem definition, data overview, EDA, README and conclusion |
| 28 Dec 2026 | Enes | Clean training table, hold-out and 5-fold splits, DeBERTa training code |
| 29 Dec 2026 | Enes | DeBERTa fold 0 and hold-out predictions, Kaggle script for Assignment 2 |
| 29 Dec 2026 | Marziye | Cross-validation, per-question TF-IDF models and their experiments, blend, final comparison, error analysis, README |
| 29 Dec 2026 | Enes | Notebook sections on setup and DeBERTa, final model trained on all rows, Kaggle late submission |
| 30 Dec 2026 | Enes | Notebook sections on the Kaggle result and the conclusion, README scores, kNN / decision tree / class weight checks, final checks |

## Use of AI tools

Generative AI was used as an assistant for debugging and editing text in this project. All experiments, runs, Kaggle submissions, and model decisions were carried out by our group; no public Kaggle notebooks were copied.
