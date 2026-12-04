"""Fit, compare, and export both models with a subject-disjoint test set."""
import argparse
import copy
import json

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from har import ACTIVITIES, DATA, RESULTS, summary_features
from model import ActivityCNN

SEED = 42


def train(epochs):
    if not DATA.exists():
        raise SystemExit("Run python har.py to prepare the dataset first.")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    with np.load(DATA) as data:
        x, y, groups = (data[key] for key in ("x_train", "y_train", "subject_train"))
        x_test, y_test, test_groups = (data[key] for key in ("x_test", "y_test", "subject_test"))
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit, val = next(split.split(x, y, groups))
    if np.intersect1d(groups[fit], groups[val]).size or np.intersect1d(groups, test_groups).size:
        raise ValueError("Participants overlap between splits.")

    forest = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=2)
    forest.fit(summary_features(x[fit]), y[fit])
    forest_test = forest.predict(summary_features(x_test))

    # Learn scaling from the training participants only.
    mean = x[fit].mean(axis=(0, 2), keepdims=True)
    std = np.maximum(x[fit].std(axis=(0, 2), keepdims=True), 1e-6)
    normalized = torch.from_numpy((x - mean) / std)
    validation = normalized[val]
    loader = DataLoader(TensorDataset(normalized[fit], torch.from_numpy(y[fit])),
                        batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model = ActivityCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_score = -1.0
    for epoch in range(epochs):
        model.train()
        for windows, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(windows), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            predicted = model(validation).argmax(dim=1).numpy()
        score = f1_score(y[val], predicted, average="macro")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
        print(f"Epoch {epoch + 1:02d}: validation macro-F1 = {score:.4f}", flush=True)

    model.load_state_dict(best_state)
    with torch.inference_mode():
        cnn_test = model(torch.from_numpy((x_test - mean) / std)).argmax(dim=1).numpy()

    RESULTS.mkdir(exist_ok=True)
    predictions = {"Random Forest": forest_test, "1D CNN": cnn_test}
    labels = np.arange(len(ACTIVITIES))
    report = {
        "labels": list(ACTIVITIES),
        "split": {"train_subjects": np.unique(groups[fit]).tolist(),
                  "validation_subjects": np.unique(groups[val]).tolist(),
                  "test_subjects": np.unique(test_groups).tolist(),
                  "test_windows": len(y_test)},
        "seed": SEED,
        "epochs": epochs,
        "selected_cnn_epoch": best_epoch,
        "models": {name: {
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, labels=labels, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        } for name, pred in predictions.items()},
    }
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    joblib.dump(forest, RESULTS / "forest.joblib", compress=3)
    torch.save(model.state_dict(), RESULTS / "cnn.pt")

    # Bundle a few held-out windows so the demo needs no training or dataset download.
    sample_indices = np.concatenate([np.flatnonzero(y_test == label)[:4] for label in labels])
    np.savez_compressed(RESULTS / "demo.npz", signals=x_test[sample_indices],
                        actual=y_test[sample_indices], forest=forest_test[sample_indices],
                        cnn=cnn_test[sample_indices], mean=mean, std=std)
    print(json.dumps({name: values["macro_f1"] for name, values in report["models"].items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.epochs)
