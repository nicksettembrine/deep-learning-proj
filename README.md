# Accelerometry Activity Viewer

This is my DS 7400 project. It's a web app that takes accelerometer data from the left wrist,
where a smartwatch is worn, and uses a neural network to label each 4 seconds as walking,
descending stairs, ascending stairs, or driving. The idea is a tool for rehabilitation and research: a
patient wears a watch during normal life, and a physical therapist or researcher can see how much
they walked and used stairs. It's a research prototype trained on 32 healthy adults, so it hasn't
been tested on patients.

The trained models and the data for five test participants are included, so you don't need to
download the dataset to run the app.

Final report: [hw4/HW4 final report.pdf](hw4/HW4%20final%20report.pdf). The demo video was
submitted on Canvas.

## Data

The data come from a PhysioNet dataset of 32 healthy adults who wore ActiGraph GT3X+ sensors
while walking outside, climbing stairs, and driving. Each sensor records x, y, and z
acceleration at 100 Hz, and every sample is labeled with the activity. The dataset has sensors
on the wrist, hip, and both ankles, but all of my models use only the left wrist.

## What the app does

The app is for clinicians and researchers and has four tabs:

- Overview: what the app is for, and the data source.
- Data Viewer: pick a test participant or drag in your own CSV file, see the wrist signal and
  the true activity labels, pick a model (the HW4 TCN, the HW2 MLP, or both at once), and click
  Run model. The predictions appear under the true labels, with probabilities on hover, and a
  summary shows minutes in each activity, which you can download as a CSV file. Previous and
  Next (or the left and right arrow keys) step through each stretch the model got wrong (or
  where the two models disagree). Clicking any stretch of the predicted band, or stepping to it,
  shows when it was, how sure the model was on average, and how many of its windows match the
  labels. When you zoom in, a strip under the plot shows the whole recording, and you can drag
  its box to move along it. You can also add annotations, which are saved in a SQLite database.
  The Quick start guide walks through each of these steps.
- Model: the final TCN (an animated diagram of how much of a walking window each convolution
  model sees, test results for every model, the cross-validation results, its confusion matrix,
  and example windows), a
  summary of the Homework 3 experiment, and the HW2 baseline.
- Train: change the HW2 MLP's settings and retrain it while watching the loss. The TCN is
  trained offline with the script below, so it isn't on this tab.

Uploaded files need columns named x, y, and z with acceleration in g at 100 Hz, and an optional
activity column. Two example files are in `public/examples/` and linked in the app. The app
explains what is wrong if a file doesn't fit (wrong columns, too short, not numbers, wrong units).

## Final model (Homework 4)

The final model is a temporal convolutional network (TCN): a 1D CNN that slides small filters
along the signal, with dilation and residual connections. A step takes about 0.5 seconds in
this data, so a full stride (left and right step) takes about 1 second. I wanted to know whether
the network needs to see a whole stride to tell walking from stairs, so I trained three CNNs
that are identical (same layers, same 29,060 weights) except for the dilation, which sets how much
time each one sees. Then I gave the best one the magnitude of the acceleration (the length of
x, y, z at each sample) instead of the three axes. The magnitude doesn't change when the watch
is turned a different way on the wrist. Each model was trained three times with the same split,
loss, and training setup as Homework 2.

| Model | Sees | Test accuracy | Test macro-F1 | Overfitting (train - val) |
|---|---|---|---|---|
| HW2 MLP (baseline) | no time structure | 88.9% | 0.60 | 8.6% |
| CNN, dilations 1, 1, 1, 1 | 0.25 s | 87.9% | 0.64 | 3.6% |
| TCN, dilations 1, 2, 4, 8 | 0.91 s | 88.5% | 0.70 | 2.6% |
| TCN, dilations 2, 4, 8, 16 | 1.81 s | 92.0% | 0.73 | 3.9% |
| TCN 1.81 s, magnitude (final) | 1.81 s | 95.0% | 0.83 | 1.4% |

Each number is the mean of the three runs. The saved models in the app are single runs, so
their scores differ a little (for example, the saved MLP on the Train tab has 89.7% test accuracy).

The test set is only 5 people, so I also ran cross-validation by person over all 32 people.
They were split into 8 groups of 4, and each group took a turn as the test set:

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| HW2 MLP (baseline) | 84.4% | 0.56 |
| CNN, sees 0.25 s | 89.4% | 0.68 |
| TCN, sees 0.91 s | 92.0% | 0.74 |
| TCN, sees 1.81 s | 92.7% | 0.76 |
| TCN 1.81 s, centered (each window's average removed) | 92.9% | 0.77 |
| TCN 1.81 s + an "other" class for non-study time | 82.1% | 0.75 |
| TCN 1.81 s, magnitude (final) | 95.6% | 0.85 |

The more of the walking cycle the network sees, the better it does, and using the magnitude
helped more than anything else I tried. It beat the three-axis TCN in 7 of the 8 groups and was
about the same in the last one, so it's the model the app uses. The "other" class caught about 73% of the
non-study time but also called 14% of real activity "other," so I left it out. The magnitude TCN
also overfits the least of all the models and has about a third of the MLP's weights. Its most
common mistake is still calling walking "ascending stairs." In the saved model, 86 of the 200
test windows with that mistake come from one participant.

## Running it

You need Node.js 22.12+ and Python 3.12+. From the project folder:

```sh
npm ci
python3.12 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
```

Then start the backend and the frontend in two terminals and open the address Vite prints:

```sh
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

```sh
npm run dev
```

## Rerunning the experiments

The trained weights are in `backend/model/` (`mlp.pt` for Homework 2, `tcn.pt` for Homework 4),
and the windowed training data is in `training/cache/windows.npz`, so all of these run without
the raw dataset:

```sh
.venv/bin/python -m training.train            # Homework 2 MLP
.venv/bin/python -m training.hw3_experiment   # Homework 3, about a minute
.venv/bin/python -m training.hw4_experiment   # Homework 4, about 15 minutes on a Mac GPU
```

The Homework 4 script uses the Mac GPU when one is available and the CPU otherwise (slower). It
writes `hw4/results.json` and overwrites `backend/model/tcn.pt`. The models are in
`training/model.py` and the training loop is in `training/train.py`.

The cross-validation needs the raw dataset in `data/physionet/` (it reads the sex of each
participant to balance the groups) and takes over an hour:

```sh
.venv/bin/python -m training.hw4_crossval
```

It writes `hw4/crossval.json` and picks up where it left off if it is stopped.

## Homework 2 and 3

The Homework 2 model is a small MLP: 1,200 inputs (400 samples x 3 axes) -> 64 -> 64 -> 4,
with ReLU and dropout, trained with Adam and a class-weighted cross-entropy loss. I split the
data by person: 22 for training, 5 for validation, and 5 for testing.

For Homework 3, I thought the MLP was memorizing where in the window things happen, so I trained
it on windows shifted in time with a penalty when the prediction changed. The penalty made the
model less sensitive to timing, but accuracy stayed the same, which pointed me to a 1D CNN.

## Libraries

React, Vite, Plotly, FastAPI, SQLite, PyTorch, NumPy, pandas, scikit-learn, and matplotlib.
`DESIGN.md` explains the app's colors, layout, and writing choices.

## Data source

Karas, M., Urbanek, J., Crainiceanu, C., Harezlak, J., & Fadel, W. (2021).
[Labeled raw accelerometry data captured during walking, stair climbing and driving](https://physionet.org/content/accelerometry-walk-climb-drive/1.0.0/)
(version 1.0.0). PhysioNet. https://doi.org/10.13026/51h0-a262. Used under the
[Open Database License v1.0](https://physionet.org/content/accelerometry-walk-climb-drive/view-license/1.0.0/).

## AI use

I used AI coding tools throughout this project. Homework 1 was built with help from Codex. For
Homeworks 2 to 4 I used Claude Code to help write the model, training, and app code, and to
brainstorm and run the experiments. I chose the task, the models and experiments, and the app's
features, and I went through the code and results myself.
