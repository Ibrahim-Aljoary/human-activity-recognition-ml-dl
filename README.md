# Smartphone Activity Recognition

This project compares a Random Forest and a 1D convolutional neural network on six activities from phone motion data. Each prediction uses a 2.56-second window of acceleration and gyroscope readings from the UCI HAR dataset.

## Run the demo

From the project folder, run these commands in PowerShell with Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. On macOS, use `.venv/bin/python` and install directly from `requirements.txt` with the default package index.

Open the Local URL printed by Streamlit. Select an activity and a test example to see the sensor trace, the recorded label, and both model predictions. The repository includes the trained models and 24 examples for the demo.

## Train and reproduce

```powershell
.\.venv\Scripts\python.exe har.py
.\.venv\Scripts\python.exe train.py
```

Use `har.py --archive PATH` if you already have the dataset ZIP. Training regenerates `results/metrics.json`, the model files, and the demo examples. Restart the app after retraining to clear its model cache. Load only trusted model artifacts.

To check the bundled results and UI, run `.\.venv\Scripts\python.exe -m unittest -v test_project` from the project folder.

## Evaluation

- **Random Forest:** per-channel mean, standard deviation, minimum, and maximum for each sensor window.
- **1D CNN:** trains on the nine windowed signal channels. Channel scaling is fitted on the training participants. The CNN checkpoint is chosen by validation macro-F1.
- **Split:** the official test participants stay separate. Validation participants are selected from the official training partition using a fixed seed. Both models use the same fitting participants and test windows.
- **Metrics:** accuracy, macro-F1, and per-class confusion counts. The app shows the full test results as well as individual examples.

### Results

The test set contains 2,947 windows from nine participants held out of training and validation.

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Random Forest | 83.24% | 0.8296 |
| 1D CNN | 90.02% | 0.9010 |

The CNN improved macro-F1 by 0.0714 in this run. It correctly classified 437 of 471 upstairs windows, compared with 343 for the forest. Sitting and standing remained difficult for the CNN. It predicted standing for 110 of the 491 sitting windows.

These results describe the dataset's waist-mounted recordings. The project does not measure how well the models transfer to a phone held in the hand or placed in a different pocket.

## Dataset

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo bundles a selection of the test windows, stored as float32 arrays with zero-indexed labels.
