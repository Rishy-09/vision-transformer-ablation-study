import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm


@dataclass
class ExperimentConfig:
    name: str
    img_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    num_classes: int = 10
    embed_dim: int = 256
    depth: int = 4
    heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 40
    patience: int = 5
    seed: int = 42
    use_2d_positional: bool = True
    use_attention_pooling: bool = True
    use_transformer: bool = True
    max_train_batches: int = 0
    max_val_batches: int = 0
    max_test_batches: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PatchwiseAttentionEncoder(nn.Module):
    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_size = cfg.patch_size

        self.num_patches_side = cfg.img_size // cfg.patch_size
        self.num_patches = self.num_patches_side * self.num_patches_side

        patch_dim = cfg.patch_size * cfg.patch_size * cfg.in_channels
        self.projection = nn.Linear(patch_dim, cfg.embed_dim)

        if cfg.use_2d_positional:
            self.row_embed = nn.Parameter(torch.zeros(1, self.num_patches_side, cfg.embed_dim))
            self.col_embed = nn.Parameter(torch.zeros(1, self.num_patches_side, cfg.embed_dim))
            nn.init.trunc_normal_(self.row_embed, std=0.02)
            nn.init.trunc_normal_(self.col_embed, std=0.02)

        if cfg.use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=cfg.embed_dim,
                nhead=cfg.heads,
                dim_feedforward=int(cfg.embed_dim * cfg.mlp_ratio),
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.depth)

        if cfg.use_attention_pooling:
            self.pool_query = nn.Parameter(torch.randn(1, 1, cfg.embed_dim))
            self.attn_pool = nn.MultiheadAttention(
                embed_dim=cfg.embed_dim,
                num_heads=cfg.heads,
                dropout=cfg.dropout,
                batch_first=True,
            )
        else:
            self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.embed_dim))

        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.embed_dim, cfg.num_classes),
        )

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        x = x.view(b, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        x = x.view(b, self.num_patches, p * p * c)
        return x

    def _add_2d_positional(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.num_patches_side
        row = self.row_embed.repeat(1, grid, 1)
        col = self.col_embed.repeat_interleave(grid, dim=1)
        return x + row + col

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._patchify(x)
        x = self.projection(x)

        if self.cfg.use_2d_positional:
            x = self._add_2d_positional(x)

        if self.cfg.use_transformer:
            x = self.transformer(x)

        if self.cfg.use_attention_pooling:
            b = x.size(0)
            q = self.pool_query.expand(b, -1, -1)
            pooled, attn_weights = self.attn_pool(q, x, x, need_weights=True, average_attn_weights=False)
            cls_repr = pooled.squeeze(1)
            if return_attn:
                # Mean across heads; shape -> [B, N]
                attn_map = attn_weights.mean(dim=1).squeeze(1)
            else:
                attn_map = None
        else:
            b = x.size(0)
            cls_tok = self.cls_token.expand(b, -1, -1)
            cls_repr = torch.cat([cls_tok, x], dim=1)[:, 0]
            attn_map = None

        logits = self.head(self.norm(cls_repr))
        return logits, attn_map


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.best_state = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int = 0,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    all_probs = []
    all_targets = []

    seen = 0
    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        logits, _ = model(images)
        loss = criterion(logits, labels)
        probs = F.softmax(logits, dim=1)

        running_loss += loss.item() * images.size(0)
        seen += images.size(0)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_targets = np.concatenate(all_targets)
    preds = all_probs.argmax(axis=1)

    denom = seen if seen > 0 else len(loader.dataset)
    avg_loss = running_loss / denom
    acc = accuracy_score(all_targets, preds)
    return avg_loss, acc, all_targets, all_probs


def train_one_experiment(
    cfg: ExperimentConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_names: List[str],
    out_dir: Path,
    device: torch.device,
) -> Dict:
    model = PatchwiseAttentionEncoder(cfg).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    stopper = EarlyStopping(patience=cfg.patience)

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0

        pbar = tqdm(train_loader, desc=f"{cfg.name} Epoch {epoch}/{cfg.epochs}", leave=False)
        seen = 0
        for batch_idx, (images, labels) in enumerate(pbar):
            if cfg.max_train_batches > 0 and batch_idx >= cfg.max_train_batches:
                break
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item() * images.size(0)
            seen += images.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()

        scheduler.step()

        denom = seen if seen > 0 else len(train_loader.dataset)
        train_loss = train_loss_sum / denom
        train_acc = train_correct / denom

        val_loss, val_acc, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
            max_batches=cfg.max_val_batches,
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        print(
            f"[{cfg.name}] Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        if stopper.step(val_loss, model):
            print(f"[{cfg.name}] Early stopping triggered at epoch {epoch}.")
            break

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)

    criterion_test = nn.CrossEntropyLoss()
    test_loss, test_acc, y_true, y_probs = evaluate(
        model,
        test_loader,
        criterion_test,
        device,
        max_batches=cfg.max_test_batches,
    )
    y_pred = y_probs.argmax(axis=1)

    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    y_true_bin = label_binarize(y_true, classes=np.arange(cfg.num_classes))
    roc_auc = roc_auc_score(y_true_bin, y_probs, average="weighted", multi_class="ovr")

    exp_dir = out_dir / cfg.name
    exp_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), exp_dir / "best_model.pt")

    pd.DataFrame(history).to_csv(exp_dir / "history.csv", index=False)

    metrics = {
        "experiment": cfg.name,
        "epochs_ran": len(history["epoch"]),
        "best_val_loss": float(stopper.best_loss),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_precision_weighted": float(precision),
        "test_recall_weighted": float(recall),
        "test_f1_weighted": float(f1),
        "test_roc_auc_ovr_weighted": float(roc_auc),
        "train_time_sec": float(time.time() - start),
    }

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    with open(exp_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    plot_training_curves(history, exp_dir)
    plot_confusion_matrix(y_true, y_pred, class_names, exp_dir)
    plot_multiclass_roc(y_true, y_probs, class_names, exp_dir)

    if cfg.use_attention_pooling:
        plot_attention_examples(model, test_loader, device, exp_dir)

    with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    return metrics


def plot_training_curves(history: Dict[str, List[float]], exp_dir: Path) -> None:
    epochs = history["epoch"]

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(exp_dir / "loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(exp_dir / "accuracy_curve.png", dpi=200)
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], exp_dir: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(exp_dir / "confusion_matrix.png", dpi=200)
    plt.close()


def plot_multiclass_roc(y_true: np.ndarray, y_probs: np.ndarray, class_names: List[str], exp_dir: Path) -> None:
    y_true_bin = label_binarize(y_true, classes=np.arange(len(class_names)))

    plt.figure(figsize=(9, 7))
    for idx, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, idx], y_probs[:, idx])
        auc_class = roc_auc_score(y_true_bin[:, idx], y_probs[:, idx])
        plt.plot(fpr, tpr, label=f"{class_name} (AUC={auc_class:.3f})", alpha=0.8)

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC Curves")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(exp_dir / "roc_curves.png", dpi=200)
    plt.close()


def denormalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.5, 0.5, 0.5], device=x.device).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5], device=x.device).view(3, 1, 1)
    return x * std + mean


@torch.no_grad()
def plot_attention_examples(model: nn.Module, test_loader: DataLoader, device: torch.device, exp_dir: Path, n: int = 6) -> None:
    model.eval()
    images, labels = next(iter(test_loader))
    images, labels = images[:n].to(device), labels[:n].to(device)
    logits, attn_map = model(images, return_attn=True)

    if attn_map is None:
        return

    patches_side = int(math.sqrt(attn_map.shape[1]))

    fig, axes = plt.subplots(n, 2, figsize=(7, 3 * n))
    if n == 1:
        axes = np.array([axes])

    for i in range(n):
        img = denormalize(images[i]).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        heat = attn_map[i].cpu().numpy().reshape(patches_side, patches_side)

        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Input Image (true={labels[i].item()})")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(heat, cmap="hot")
        axes[i, 1].set_title("Attention Pooling Heatmap")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(exp_dir / "attention_examples.png", dpi=220)
    plt.close()


def get_dataloaders(cfg: ExperimentConfig, data_root: str, num_workers: int) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    transform = transforms.Compose(
        [
            transforms.Resize((cfg.img_size, cfg.img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    def _load_cifar10_split(train_split: bool):
        # Try existing local files first to avoid unnecessary downloads.
        try:
            return datasets.CIFAR10(root=data_root, train=train_split, download=False, transform=transform)
        except Exception:
            pass

        try:
            return datasets.CIFAR10(root=data_root, train=train_split, download=True, transform=transform)
        except RuntimeError as err:
            if "File not found or corrupted" not in str(err):
                raise

            archive_path = Path(data_root) / "cifar-10-python.tar.gz"
            extracted_dir = Path(data_root) / "cifar-10-batches-py"

            if archive_path.exists():
                print(f"Detected corrupted archive, removing: {archive_path}")
                archive_path.unlink()
            if extracted_dir.exists():
                print(f"Removing partial extracted directory: {extracted_dir}")
                shutil.rmtree(extracted_dir, ignore_errors=True)

            print("Retrying CIFAR-10 download once after cleanup...")
            return datasets.CIFAR10(root=data_root, train=train_split, download=True, transform=transform)

    train_full = _load_cifar10_split(train_split=True)
    test_set = _load_cifar10_split(train_split=False)

    train_len = int(0.9 * len(train_full))
    val_len = len(train_full) - train_len
    train_set, val_set = random_split(
        train_full,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader, train_full.classes


def build_ablation_set(base: ExperimentConfig) -> List[ExperimentConfig]:
    exp = []

    full = copy.deepcopy(base)
    full.name = "A0_full_model"
    exp.append(full)

    no_pos = copy.deepcopy(base)
    no_pos.name = "A1_no_2d_positional"
    no_pos.use_2d_positional = False
    exp.append(no_pos)

    cls_pool = copy.deepcopy(base)
    cls_pool.name = "A2_cls_token_pooling"
    cls_pool.use_attention_pooling = False
    exp.append(cls_pool)

    shallow = copy.deepcopy(base)
    shallow.name = "A3_shallow_transformer"
    shallow.depth = 2
    exp.append(shallow)

    return exp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final report experiments for Patchwise Attention Encoder")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./FinalReport/outputs")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-batches", type=int, default=0, help="For debug runs only")
    parser.add_argument("--max-val-batches", type=int, default=0, help="For debug runs only")
    parser.add_argument("--max-test-batches", type=int, default=0, help="For debug runs only")
    parser.add_argument("--ablation", action="store_true", help="Run all ablation experiments")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    base_cfg = ExperimentConfig(
        name="A0_full_model",
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seed=args.seed,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        max_test_batches=args.max_test_batches,
    )

    set_seed(base_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        base_cfg,
        data_root=args.data_root,
        num_workers=args.num_workers,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exps = build_ablation_set(base_cfg) if args.ablation else [base_cfg]

    all_metrics = []
    for cfg in exps:
        print("=" * 90)
        print(f"Running {cfg.name}")
        metrics = train_one_experiment(
            cfg=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            class_names=class_names,
            out_dir=out_dir,
            device=device,
        )
        all_metrics.append(metrics)

    summary_df = pd.DataFrame(all_metrics).sort_values(by="test_f1_weighted", ascending=False)
    summary_path = out_dir / "ablation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nAblation summary:")
    print(summary_df)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
