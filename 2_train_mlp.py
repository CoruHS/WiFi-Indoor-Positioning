import json
import os
import random
import pickle
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.model_selection import train_test_split


# ============================================
# WIFI RSSI POSITION TRAINER
# ============================================
# What changed from the previous version:
#   1. No RSSI augmentation by default.
#   2. Missing APs are handled with a separate missing/observed mask.
#   3. Random seeds are fixed for more repeatable results.
#   4. Two modes:
#        - EVALUATION_MODE: compare models with a train/val split.
#        - FINAL_TRAIN_ON_ALL_DATA: train the chosen model on 100% of data.
#   5. Slightly wider MLP: [64, 64], no BatchNorm.
# ============================================


@dataclass
class Config:
    training_data_file: str = "training_data.json"

    # Output files
    mlp_model_file: str = "mlp_model.pth"
    best_model_file: str = "best_model.pkl"
    metadata_file: str = "mlp_metadata.json"

    # RSSI settings
    rssi_min: int = -90
    rssi_max: int = -30
    min_aps_per_sample: int = 4

    # Feature settings
    use_missing_mask: bool = True

    # Reproducibility
    seed: int = 42

    # Training modes
    # Use EVALUATION_MODE=True while testing ideas.
    # Use FINAL_TRAIN_ON_ALL_DATA=True only after choosing your best setup.
    evaluation_mode: bool = True
    final_train_on_all_data: bool = True
    final_model_choice: str = "kNN"  # Options: "MLP", "Random Forest", "Extra Trees", "Gradient Boosting", "kNN"

    # Validation split
    val_size: float = 0.20

    # MLP settings
    epochs: int = 4000
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    hidden_sizes: tuple = (64, 64)
    dropout: float = 0.05
    patience: int = 60

    # kNN settings
    # Using our own NumPy kNN avoids occasional sklearn/native-library crashes on some Macs.
    knn_k: int = 9


CFG = Config()


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -----------------------------
# Feature engineering
# -----------------------------

def normalize_rssi(rssi: float) -> float:
    clamped = max(CFG.rssi_min, min(CFG.rssi_max, rssi))
    return (clamped - CFG.rssi_min) / (CFG.rssi_max - CFG.rssi_min)


def build_feature_vector(rssi_dict: dict, bssid_list: list[str]) -> list[float]:
    """
    Returns RSSI values plus an observed/missing mask.

    Old behavior:
      Missing AP was encoded as something like -95, then clamped to -90.
      That made missing look like a very weak real signal.

    New behavior:
      Missing AP value = 0.0
      Missing AP mask  = 0.0
      Seen AP mask     = 1.0

    If use_missing_mask=True, feature length is 2 * number_of_APs.
    """
    values = []
    mask = []

    for bssid in bssid_list:
        if bssid in rssi_dict:
            values.append(normalize_rssi(rssi_dict[bssid]))
            mask.append(1.0)
        else:
            values.append(0.0)
            mask.append(0.0)

    if CFG.use_missing_mask:
        return values + mask
    return values


def prepare_data(training_data: dict):
    samples = training_data["samples"]
    room = training_data["room"]

    all_bssids = set()
    for sample in samples:
        all_bssids.update(sample["rssi"].keys())
    bssid_list = sorted(all_bssids)

    good_samples = [s for s in samples if len(s["rssi"]) >= CFG.min_aps_per_sample]

    print(f"  Loaded:   {len(samples)} samples")
    print(f"  Filtered: {len(samples)} → {len(good_samples)} samples ({len(samples) - len(good_samples)} removed)")
    print(f"  APs:      {len(bssid_list)}")
    print(f"  Features: {len(bssid_list) * (2 if CFG.use_missing_mask else 1)}")

    features = []
    targets = []
    point_ids = []

    for sample in good_samples:
        features.append(build_feature_vector(sample["rssi"], bssid_list))
        targets.append([
            sample["x"] / room["width"],
            sample["y"] / room["height"],
        ])
        point_ids.append(sample.get("point_id", None))

    return (
        np.array(features, dtype=np.float32),
        np.array(targets, dtype=np.float32),
        np.array(point_ids, dtype=object),
        bssid_list,
        room,
        good_samples,
    )


def print_coordinate_diagnostics(good_samples):
    from collections import Counter

    coord_counts = Counter((s["x"], s["y"]) for s in good_samples)
    count_distribution = Counter(coord_counts.values())

    print(f"  Unique coordinates after filtering: {len(coord_counts)}")
    print("  Samples per coordinate:")
    for samples_per_coord, num_coords in sorted(count_distribution.items()):
        print(f"    {samples_per_coord:2d} sample(s): {num_coords} coordinate(s)")

    one_sample_coords = sum(1 for count in coord_counts.values() if count == 1)
    if one_sample_coords > 0:
        print(f"  Warning: {one_sample_coords} coordinates have only one RSSI scan.")
        print("  That makes validation noisy and limits how accurate any model can get.")


# -----------------------------
# Dataset / MLP
# -----------------------------

class WiFiDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


class PositionMLP(nn.Module):
    def __init__(self, input_size: int, hidden_sizes=(64, 64), dropout=0.05):
        super().__init__()
        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, 2))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# -----------------------------
# Metrics
# -----------------------------

def calc_errors(predictions, targets, room):
    errors = []
    for pred, true in zip(predictions, targets):
        px = pred[0] * room["width"]
        py = pred[1] * room["height"]
        tx = true[0] * room["width"]
        ty = true[1] * room["height"]
        errors.append(np.sqrt((px - tx) ** 2 + (py - ty) ** 2))
    return np.array(errors)


def print_results(name: str, errors: np.ndarray) -> float:
    print(f"\n  {name}:")
    print(f"    Average:  {np.mean(errors):.0f} mm ({np.mean(errors) / 1000:.2f} m)")
    print(f"    Median:   {np.median(errors):.0f} mm ({np.median(errors) / 1000:.2f} m)")
    print(f"    75th pct: {np.percentile(errors, 75):.0f} mm")
    print(f"    90th pct: {np.percentile(errors, 90):.0f} mm")
    print(f"    Best:     {np.min(errors):.0f} mm")
    print(f"    Worst:    {np.max(errors):.0f} mm")
    return float(np.median(errors))


# -----------------------------
# Model trainers
# -----------------------------

def train_mlp(X_train, y_train, X_val=None, y_val=None, input_size=None, room=None):
    dataset = WiFiDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=CFG.batch_size, shuffle=True)

    model = PositionMLP(input_size, CFG.hidden_sizes, CFG.dropout)
    optimizer = optim.AdamW(model.parameters(), lr=CFG.learning_rate, weight_decay=CFG.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=25,
        factor=0.5,
        min_lr=1e-6,
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    use_validation = X_val is not None and y_val is not None

    for epoch in range(CFG.epochs):
        model.train()
        train_loss = 0.0

        for feats, tgts in loader:
            optimizer.zero_grad()
            preds = model(feats)
            loss = criterion(preds, tgts)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(loader)

        if use_validation:
            model.eval()
            with torch.no_grad():
                val_preds = model(torch.FloatTensor(X_val))
                val_loss = criterion(val_preds, torch.FloatTensor(y_val)).item()

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= CFG.patience:
                break
        else:
            scheduler.step(train_loss)

    if use_validation and best_state is not None:
        model.load_state_dict(best_state)

    model.eval()

    if use_validation:
        with torch.no_grad():
            preds = model(torch.FloatTensor(X_val)).numpy()
        errors = calc_errors(preds, y_val, room)
        return model, errors

    return model, None


def train_random_forest(X_train, y_train, X_val=None, y_val=None, room=None):
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=CFG.seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    if X_val is None:
        return model, None

    preds = model.predict(X_val)
    errors = calc_errors(preds, y_val, room)
    return model, errors


def train_extra_trees(X_train, y_train, X_val=None, y_val=None, room=None):
    model = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=CFG.seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    if X_val is None:
        return model, None

    preds = model.predict(X_val)
    errors = calc_errors(preds, y_val, room)
    return model, errors


def train_gradient_boosting(X_train, y_train, X_val=None, y_val=None, room=None):
    gb_x = GradientBoostingRegressor(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.85,
        random_state=CFG.seed,
    )
    gb_y = GradientBoostingRegressor(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.85,
        random_state=CFG.seed,
    )

    gb_x.fit(X_train, y_train[:, 0])
    gb_y.fit(X_train, y_train[:, 1])

    model = (gb_x, gb_y)

    if X_val is None:
        return model, None

    preds = np.column_stack([gb_x.predict(X_val), gb_y.predict(X_val)])
    errors = calc_errors(preds, y_val, room)
    return model, errors


class NumpyKNNRegressor:
    """Small distance-weighted kNN regressor.

    This avoids the sklearn KNeighborsRegressor segfault that can happen on some
    Mac/Python/sklearn/native-BLAS combinations.
    """

    def __init__(self, n_neighbors=9):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.y_train = np.asarray(y_train, dtype=np.float32)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        predictions = []

        for row in X:
            distances = np.sqrt(np.sum((self.X_train - row) ** 2, axis=1))
            k = min(self.n_neighbors, len(distances))
            neighbor_idx = np.argpartition(distances, k - 1)[:k]
            neighbor_distances = distances[neighbor_idx]
            neighbor_targets = self.y_train[neighbor_idx]

            # If there is an exact fingerprint match, return its target directly.
            exact = neighbor_distances < 1e-9
            if np.any(exact):
                predictions.append(np.mean(neighbor_targets[exact], axis=0))
                continue

            weights = 1.0 / (neighbor_distances + 1e-6)
            pred = np.sum(neighbor_targets * weights[:, None], axis=0) / np.sum(weights)
            predictions.append(pred)

        return np.array(predictions, dtype=np.float32)


def train_knn(X_train, y_train, X_val=None, y_val=None, room=None):
    model = NumpyKNNRegressor(n_neighbors=CFG.knn_k)
    model.fit(X_train, y_train)

    if X_val is None:
        return model, None

    preds = model.predict(X_val)
    errors = calc_errors(preds, y_val, room)
    return model, errors


TRAINERS = {
    "MLP": train_mlp,
    "Random Forest": train_random_forest,
    "Extra Trees": train_extra_trees,
    "Gradient Boosting": train_gradient_boosting,
    "kNN": train_knn,
}


# -----------------------------
# Saving
# -----------------------------

def save_everything(best_name, best_model, all_models, bssid_list, room, data, input_size, results=None):
    if "MLP" in all_models and all_models["MLP"] is not None:
        torch.save(all_models["MLP"].state_dict(), CFG.mlp_model_file)

    best_data = {
        "best_method": best_name,
        "best_model": best_model,
        "all_models": all_models,
        "bssid_list": bssid_list,
        "room": room,
        "config": CFG.__dict__,
    }

    with open(CFG.best_model_file, "wb") as f:
        pickle.dump(best_data, f)

    metadata = {
        "bssid_list": bssid_list,
        "input_size": input_size,
        "hidden_sizes": list(CFG.hidden_sizes),
        "room": room,
        "rssi_min": CFG.rssi_min,
        "rssi_max": CFG.rssi_max,
        "min_aps_per_sample": CFG.min_aps_per_sample,
        "use_missing_mask": CFG.use_missing_mask,
        "ssid_map": data.get("ssid_map", {}),
        "best_method": best_name,
        "results_median_mm": results or {},
        "final_train_on_all_data": CFG.final_train_on_all_data,
    }

    with open(CFG.metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n  Saved:")
    print(f"    {CFG.best_model_file}")
    print(f"    {CFG.metadata_file}")
    if "MLP" in all_models:
        print(f"    {CFG.mlp_model_file}")


# -----------------------------
# Main workflows
# -----------------------------

def run_evaluation(features, targets, bssid_list, room, data):
    print("\n" + "=" * 54)
    print("  EVALUATION MODE - MODEL COMPARISON")
    print("=" * 54)

    X_train, X_val, y_train, y_val = train_test_split(
        features,
        targets,
        test_size=CFG.val_size,
        random_state=CFG.seed,
        shuffle=True,
    )

    print(f"\n  Train: {len(X_train)}")
    print(f"  Val:   {len(X_val)}")

    results = {}
    all_models = {}
    all_errors = {}

    for model_name, trainer in TRAINERS.items():
        print("\n" + "-" * 54)
        print(f"  Training {model_name}...")

        if model_name == "MLP":
            model, errors = trainer(
                X_train,
                y_train,
                X_val,
                y_val,
                input_size=features.shape[1],
                room=room,
            )
        else:
            model, errors = trainer(X_train, y_train, X_val, y_val, room)

        all_models[model_name] = model
        all_errors[model_name] = errors
        results[model_name] = print_results(model_name, errors)

    print("\n" + "=" * 54)
    print("  COMPARISON - MEDIAN ERROR")
    print("=" * 54)

    for name, median_error in sorted(results.items(), key=lambda x: x[1]):
        bar = "█" * max(1, int(median_error / 100))
        print(f"  {name:18s} {median_error / 1000:.2f} m  {bar}")

    best_name = min(results, key=results.get)
    best_model = all_models[best_name]

    print(f"\n  Winner on this split: {best_name} ({results[best_name] / 1000:.2f} m median)")
    print("  Reminder: after choosing a setup, set final_train_on_all_data=True and train on 100% of data.")

    save_everything(
        best_name=best_name,
        best_model=best_model,
        all_models=all_models,
        bssid_list=bssid_list,
        room=room,
        data=data,
        input_size=features.shape[1],
        results={k: float(v) for k, v in results.items()},
    )


def run_final_training(features, targets, bssid_list, room, data):
    print("\n" + "=" * 54)
    print("  FINAL MODE - TRAINING ON 100% OF DATA")
    print("=" * 54)

    model_name = CFG.final_model_choice
    if model_name not in TRAINERS:
        raise ValueError(f"Unknown final_model_choice: {model_name}. Choose from {list(TRAINERS)}")

    print(f"\n  Final model: {model_name}")
    print(f"  Training samples: {len(features)}")
    print("  No validation score will be printed because all data is used for training.")

    trainer = TRAINERS[model_name]

    if model_name == "MLP":
        model, _ = trainer(features, targets, input_size=features.shape[1], room=room)
    else:
        model, _ = trainer(features, targets, room=room)

    all_models = {model_name: model}

    save_everything(
        best_name=model_name,
        best_model=model,
        all_models=all_models,
        bssid_list=bssid_list,
        room=room,
        data=data,
        input_size=features.shape[1],
        results=None,
    )

    print(f"\n  Final model trained and saved: {model_name}")


def main():
    set_seed(CFG.seed)

    if not os.path.exists(CFG.training_data_file):
        raise FileNotFoundError(f"Could not find {CFG.training_data_file}")

    with open(CFG.training_data_file, "r") as f:
        data = json.load(f)

    features, targets, point_ids, bssid_list, room, good_samples = prepare_data(data)

    print_coordinate_diagnostics(good_samples)

    if CFG.final_train_on_all_data:
        run_final_training(features, targets, bssid_list, room, data)
    elif CFG.evaluation_mode:
        run_evaluation(features, targets, bssid_list, room, data)
    else:
        raise RuntimeError("Set either evaluation_mode=True or final_train_on_all_data=True")


if __name__ == "__main__":
    main()
