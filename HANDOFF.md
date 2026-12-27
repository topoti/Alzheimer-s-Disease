# Session handoff: OASIS-1 dementia staging

Last updated: 2026-12-27. Read this first when continuing on another computer.

To resume with Claude Code, open it in the repo root and say: *"Read HANDOFF.md, then continue from section 7."*

## 1. Where things stand

- **Goal:** predict dementia stage from brain MRI, one prediction per person: healthy, very mild, or mild/moderate.
- **Status:** the model is finished and tested on development people, both locally and on Kaggle. The code is in `alzheimer-ensemble/notebooks/train_kaggle.ipynb`, commit `dc436a13f` on `master`.
- **Result:** macro-F1 0.534 for 3 stages, just under the proposal's 0.55-0.70 target. It does not clearly beat brain volume alone (0.538).
- **Next:** score the held-out test people once. This is not approved, planned or coded yet.

## 2. Terms

- **Macro-F1:** a score from 0 to 1 that gives each stage equal weight, so calling everyone healthy scores badly.
- **CDR:** the official clinical dementia rating. 0 = healthy, 0.5 = very mild, 1-2 = mild/moderate.
- **Rated / unrated:** whether a person has a CDR in the official OASIS-1 table.
- **Fold:** one of 5 groups of people. The model trains on 4 and is graded on the fifth, in turn.
- **Nested tuning:** settings are chosen inside the training groups only, never on the people being graded.
- **Shrinkage measurements:** 27 numbers per person describing brain tissue loss, such as ventricle size.

## 3. Data

| Group | People | Healthy / very mild / mild-moderate |
|---|---|---|
| Development, rated (**main result**) | 157 | 92 / 46 / 19 |
| Development, all (secondary) | 277 | 212 / 46 / 19 |
| Test, rated (locked) | 43 | 27 / 12 / 4 |
| Test, all (locked) | 70 | not needed |

- Images: Kaggle dataset `ninadaithal/imagesoasis`. Test people have `fold == -1`.
- **Why rated only:** 120 development "healthy" people were never rated, and their average age is 27. People with dementia average 76. Including the unrated group lets a model score well partly by recognising age.
- Folder labels agree with the official table for all 347 people.

## 4. Final model

1. Three CNNs pretrained on everyday photos (ResNet18, EfficientNet-B0, DenseNet-121) turn slices 124, 126, ..., 136 into features. The CNNs are not retrained.
2. A separate step computes the 27 shrinkage measurements.
3. Each of the four sources gets its own logistic regression, with strength `C` chosen by nested tuning.
4. Final probability = 50% average of the three CNNs + 50% shrinkage.

| Notebook section | Content |
|---|---|
| 1 | Settings (`CFG`): `cohort="rated"`, `run_finetune=False` |
| 2, 2b | Split; official ratings table |
| 5b, 5c, 5d | Older baselines |
| 5e, 5f, **5g** | CNN features, shrinkage, **final result** |
| 6, 7 | CNN training, off by default |
| 8 | Saves `outputs.zip` |
| 9 | Optional diagnostics |

## 5. Results

Kaggle run of 2026-12-27, macro-F1 per person, mean of 10 random 5-fold splits. All 36 averages are within 0.01 of the local run.

| Model | Rated: 3 stages | Rated: dementia or not | All 277: 3 stages | All 277: dementia or not |
|---|---|---|---|---|
| Age only | 0.383 | 0.614 | 0.499 | 0.739 |
| ResNet18 | 0.480 | 0.668 | 0.565 | 0.759 |
| EfficientNet-B0 | 0.495 | 0.646 | 0.565 | 0.751 |
| DenseNet-121 | 0.507 | 0.671 | 0.557 | 0.748 |
| Shrinkage only | 0.475 | 0.706 | 0.503 | 0.748 |
| Average of 3 CNNs | 0.504 | 0.678 | 0.584 | 0.769 |
| **Final model** | **0.534** | **0.704** | 0.581 | 0.775 |
| Brain volume only | 0.538 | 0.716 | 0.610 | 0.792 |
| Age + brain volume | 0.521 | 0.693 | 0.612 | 0.784 |

On the notebook's own 5 folds, the final model scores 0.527 (3 stages) and 0.741 (dementia or not) on rated people:

| Truth | Said healthy | Said very mild | Said mild/moderate |
|---|---|---|---|
| Healthy (92) | 65 | 17 | 10 |
| Very mild (46) | 17 | 21 | 8 |
| Mild/moderate (19) | 3 | 6 | 10 |

- 3 stages: 61% correct. Calling everyone healthy gives 59%.
- Dementia or not: 75% correct. It finds 48 of 65 people with dementia and clears 70 of 92 healthy people.

**Findings for the thesis**

1. Splitting by image instead of by person raises the per-image score from about 0.46 to 0.74. That gain is leakage.
2. Unrated young people make the task look easier: 0.581 with them, 0.534 without.
3. Three CNNs plus shrinkage did not clearly beat one brain-volume number.

**Limits:** the 10 splits reuse the same 157 people, and several models were compared, so the final score may be slightly high. Differences under about 0.05 are within noise.

## 6. Decisions and mistakes not to repeat

- **Decided:** rated people are the main result. All 277 are secondary.
- **Stop tuning on the 157 people.** More attempts would mostly find lucky scores.
- **Do not quote** 0.606 (old section 5c), 0.600 (old 5d) or 0.609 (diagnostics). Each was tuned on the people it graded.
- **Tried without reliable gain** (on all 277): wider slices 102-158, other classifiers, two-step cascade, no augmentation.
- **Retraining the last CNN block (`layer4`):** 0.488 against 0.510 for the final layer only. That was a small CPU test with one seed, so it is not settled. Diagnostics section 10 does not answer it, because the CNN was frozen in all four variants.

## 7. Next steps

1. **Final test, once.** First write `plan.md` and get approval. Proposed rules, not yet agreed:
   - Train on the 157 rated development people and score the 43 rated test people.
   - Score three models: final, brain volume only, age only. Report both tasks with an uncertainty range.
   - Test the code on development people first. Report whatever comes out, with no changes afterwards.
   - The current CNN and shrinkage steps cover development people only, so the new cell must also compute them for test people.
2. **Update the proposal** (`thesis_proposal.docx` and `.pdf`): the 0.55-0.70 target, the rated-only group and the label-audit text.
3. **Write the results chapter** around the three findings in section 5.
4. **Update the outdated notebook docs:** `train_kaggle_architecture.md`, `train_kaggle_runbook.md`, `train_kaggle_concept.md`.
5. **Optional:** test on OASIS-2, after checking for people who are also in OASIS-1.

It is worth showing the supervisor the brain-volume result before step 1, because it changes the thesis's main message.

**The test people have not been scored so far. Do not score them without explicit approval.**

## 8. Setting up another computer

**To run on Kaggle** (no local images needed):

1. Import `train_kaggle.ipynb` and turn on the GPU.
2. Add the input `ninadaithal/imagesoasis`.
3. Add the ratings table as a **private** dataset. If it is not already in the Kaggle account, download it from the [official OASIS site](https://sites.wustl.edu/oasisbrains/files/2024/04/oasis_cross-sectional-5708aa0a98d82080.xlsx). The file name must start with `oasis_cross-sectional`.
4. Run through section 8. Section 2b must print `dev subjects 157   per class [92, 46, 19]`.
5. Compare `final_scores.csv` with section 5. A gap over 0.02 suggests a bug.

**"Official OASIS-1 table not found"** means the dataset is not attached to the notebook or the file has another name. Attach it, or set `ratings_path` in section 1.

**Not in the repo.** These exist only on the original computer:

| Item | Location | Needed? |
|---|---|---|
| Handoff bundle: experiment scripts and results, ratings table, Kaggle scores, `diagnostics.log` | `~/Documents/alzheimer-handoff.zip` | Useful; copy it across |
| MRI images (1.5 GB) | `~/Downloads/Data` | Only for local runs; also on Kaggle |

Local runs used a CPU-only Python environment with torch, torchvision, scikit-learn, scipy and pandas. The old experiment scripts contain paths from the original computer and need editing before reuse.

## 9. How to work with me

- I am a QA engineer and new to machine learning. Use plain language, explain a metric before quoting it, and keep answers short.
- State uncertainty and cite sources. Ask when something is unclear.
- For a new feature, or a change over about 30 lines, write `plan.md` and wait for approval. Never commit `plan.md`; delete it before committing.
- Change only what was asked. Avoid code comments unless they explain a non-obvious reason.
- Commit directly to `master` with `git commit -s`. Ask before pushing. **Never add Claude or AI attribution.**
- Never commit secrets or per-person data. Ask before adding dependencies or running `rm -rf`.
