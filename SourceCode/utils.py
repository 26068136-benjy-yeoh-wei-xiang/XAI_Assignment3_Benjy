"""Shared data preparation, training, evaluation and explanation inputs."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ("NORMAL", "PNEUMONIA")
SPLITS = ("train", "val", "test")
SIZE = 224


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=Path("chest_xray"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    return parser


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_for(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_records(root):
    """Retain supplied splits, keeping the held-out copy of exact duplicates."""
    records, excluded, seen = [], [], {}
    for split in reversed(SPLITS):
        for label, name in enumerate(CLASSES):
            folder = root / split / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Expected dataset folder: {folder}")
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or path.name.startswith("."):
                    continue
                relative = path.relative_to(root).as_posix()
                try:
                    with Image.open(path) as image:
                        image.load()
                        gray = image.convert("L")
                        digest = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
                except (OSError, ValueError) as error:
                    excluded.append(dict(file=relative, reason=f"Unreadable: {error}", kept=""))
                    continue
                if digest in seen:
                    kept_label, kept_path = seen[digest]
                    if label != kept_label:
                        raise ValueError(f"Conflicting labels: {relative} and {kept_path}")
                    excluded.append(dict(file=relative, reason="Exact pixel duplicate", kept=kept_path))
                    continue
                seen[digest] = label, relative
                records.append(dict(file=relative, split=split, label=label, sha256=digest))
    counts = Counter((row["split"], row["label"]) for row in records)
    for split in SPLITS:
        for label, name in enumerate(CLASSES):
            if not counts[split, label]:
                raise ValueError(f"No usable images in {split}/{name}")
    return sorted(records, key=lambda row: row["file"]), excluded


def prep(args):
    args.output.mkdir(parents=True, exist_ok=True)
    records, excluded = load_records(args.data)
    write_csv(args.output / "split_manifest.csv", records, ["file", "split", "label", "sha256"])
    write_csv(args.output / "excluded.csv", excluded, ["file", "reason", "kept"])
    counts = {split: [sum(r["split"] == split and r["label"] == i for r in records)
                      for i in range(len(CLASSES))] for split in SPLITS}
    (args.output / "split_counts.json").write_text(json.dumps(counts, indent=2))
    print("Image counts in NORMAL, PNEUMONIA order:", counts)
    print(f"Excluded {len(excluded)} images. See excluded.csv.")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), layout="constrained")
    for label, ax in enumerate(axes):
        row = next(r for r in records if r["split"] == "train" and r["label"] == label)
        ax.imshow(read_image(args.data / row["file"]), cmap="gray")
        ax.set_title(f"{CLASSES[label]}\n{Path(row['file']).name}", fontsize=9)
        ax.axis("off")
    fig.savefig(args.output / "dataset_examples.png", dpi=180)
    plt.close(fig)
    return {split: [r for r in records if r["split"] == split] for split in SPLITS}


def read_image(path):
    with Image.open(path) as image:
        return image.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)


class ChestXray(Dataset):
    def __init__(self, root, records, augment=False):
        self.root = root
        self.records = records
        self.augment = augment
        self._resized = {}

    def __len__(self):
        return len(self.records) * (2 if self.augment else 1)

    def __getitem__(self, index):
        base_index = index % len(self.records)
        row = self.records[base_index]
        if base_index not in self._resized:
            self._resized[base_index] = np.array(read_image(self.root / row["file"]))
        image = Image.fromarray(self._resized[base_index])
        if index >= len(self.records):
            angle = random.uniform(-10, 10)
            shift_x, shift_y = (random.uniform(-0.05, 0.05) * SIZE for _ in range(2))
            scale = random.uniform(0.9, 1.1)
            center = SIZE / 2
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
            image = image.transform(
                image.size, Image.Transform.AFFINE,
                (1 / scale, 0, center - (center + shift_x) / scale,
                 0, 1 / scale, center - (center + shift_y) / scale),
                resample=Image.Resampling.BILINEAR,
            )
        return image_tensor(image), row["label"], row["file"]


def image_tensor(image):
    pixels = np.array(image, dtype=np.float32) / 255
    return torch.from_numpy(pixels).unsqueeze(0)


def evaluate(folder, label, probability, files, name):
    label = np.asarray(label, dtype=int)
    probability = np.asarray(probability)
    pred = (probability >= 0.5).astype(int)
    matrix = confusion_matrix(label, pred, labels=[0, 1])
    report = classification_report(label, pred, labels=[0, 1], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    metrics = dict(
        model=name, test_n=len(label), threshold=0.5,
        f1_binary=report["PNEUMONIA"]["f1-score"], f1_macro=report["macro avg"]["f1-score"],
        f1_weighted=report["weighted avg"]["f1-score"], precision=report["PNEUMONIA"]["precision"],
        recall=report["PNEUMONIA"]["recall"], accuracy=accuracy_score(label, pred),
        confusion_matrix=matrix.tolist(), class_report=report,
    )
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    rows = [dict(file=file, true=int(y), predicted=int(p), p_pneumonia=float(s))
            for file, y, p, s in zip(files, label, pred, probability)]
    write_csv(folder / "test_predictions.csv", rows, ["file", "true", "predicted", "p_pneumonia"])
    fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(2), yticks=range(2), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="True class", title=f"{name} · test set")
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "black")
    fig.savefig(folder / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(f"{name}: macro F1 {metrics['f1_macro']:.4f}, weighted F1 {metrics['f1_weighted']:.4f}")


def make_vgg(pretrained):
    from torchvision import models

    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vgg16(weights=weights)
    original = model.features[0]
    gray = nn.Conv2d(1, 64, kernel_size=3, padding=1)
    if pretrained:
        with torch.no_grad():
            gray.weight.copy_(original.weight.mean(dim=1, keepdim=True))
            gray.bias.copy_(original.bias)
    model.features[0] = gray
    model.features[29] = nn.ReLU(inplace=False)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 1)
    return model


def neural_parser(name):
    parser = common_parser(name)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser


def run_epoch(model, loader, device, loss_function, optimizer=None):
    model.train(optimizer is not None)
    total_loss, labels, probabilities, files = 0.0, [], [], []
    for batch_index, (inputs, target, paths) in enumerate(loader, start=1):
        inputs, target = inputs.to(device), target.float().to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(inputs).flatten()
            loss = loss_function(logits, target)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(paths)
        labels.extend(target.int().tolist())
        probabilities.extend(logits.detach().sigmoid().tolist())
        files.extend(paths)
        if optimizer is not None and batch_index % 100 == 0:
            print(f"  Batch {batch_index}/{len(loader)}: loss {total_loss / len(files):.4f}", flush=True)
    return total_loss / len(loader.dataset), labels, probabilities, files


def train_and_evaluate(args, build_model, slug, name):
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.lr <= 0:
        raise ValueError("Training parameters must be positive.")
    seed_everything(args.seed)
    records = prep(args)
    folder = args.output / slug
    folder.mkdir(exist_ok=True)
    device = device_for(args.device)
    print(f"Training {name} on {device}")
    loaders = {
        split: DataLoader(ChestXray(args.data, records[split], augment=split == "train"),
                          batch_size=args.batch_size, shuffle=split == "train")
        for split in SPLITS
    }
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_epoch = float("inf"), 0
    history = []
    checkpoint = folder / "model.pth"
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, loaders["train"], device, criterion, optimizer)[0]
        val_loss = run_epoch(model, loaders["val"], device, criterion)[0]
        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError("Training produced a non-finite loss.")
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss))
        print(f"Epoch {epoch}: train {train_loss:.4f}, val {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), checkpoint)
        write_csv(folder / "history.csv", history, ["epoch", "train_loss", "val_loss"])
        if epoch - best_epoch >= args.patience:
            break
    (folder / "run_config.json").write_text(json.dumps(
        {**vars(args), "selected_epoch": best_epoch, "resolved_device": str(device)},
        default=str, indent=2))
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for split in ("train", "val"):
        ax.plot([r["epoch"] for r in history], [r[f"{split}_loss"] for r in history], label=split)
    ax.axvline(best_epoch, color="gray", linestyle=":", label="Selected epoch")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title=name)
    ax.legend()
    fig.savefig(folder / "loss_curves.png", dpi=180)
    plt.close(fig)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    _, label, probability, files = run_epoch(model, loaders["test"], device, criterion)
    evaluate(folder, label, probability, files, name)


def explanation_parser(name):
    parser = common_parser(name)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser


def shared_cases(args):
    """Use the same checkpoint and deterministic TP/TN/FP/FN cases for both methods."""
    seed_everything(args.seed)
    folder = args.output / "vgg16"
    predictions = folder / "test_predictions.csv"
    checkpoint = folder / "model.pth"
    if not predictions.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("Run 03_vgg_cnn.py first with the same --output path.")
    with predictions.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    outcomes = {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}
    selected = {}
    for row in rows:
        outcome = outcomes[int(row["true"]), int(row["predicted"])]
        selected.setdefault(outcome, dict(outcome=outcome, explained_class=int(row["predicted"]), **row))
    cases = [selected[key] for key in outcomes.values() if key in selected]
    folder = args.output / "xai"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "cases.csv", cases,
              ["outcome", "file", "true", "predicted", "p_pneumonia", "explained_class"])
    device = device_for(args.device)
    model = make_vgg(pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval(), device, cases, folder


def case_title(case):
    return (f"{case['outcome']}  •  True: {CLASSES[int(case['true'])]}  •  "
            f"Predicted and explained: {CLASSES[case['explained_class']]}\n"
            f"P(Pneumonia) = {float(case['p_pneumonia']):.4f}  •  {Path(case['file']).name}")
