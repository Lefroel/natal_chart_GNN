import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score

from dataset import NatalChartDataset
from model import AstroGNN

# ──────────────────────────────────────
# Configuration
# ──────────────────────────────────────
DEVICE = torch.device(
    'cuda' if torch.cuda.is_available() else
    'mps' if torch.backends.mps.is_available() else
    'cpu'
)
CSV_PATH = 'natal_charts_aa_complete.csv'
ROOT_DIR = ''
EPOCHS = 100
BATCH_SIZE = 32
HIDDEN_DIM = 64
PATIENCE = 15

# ──────────────────────────────────────
# Training function
# ──────────────────────────────────────
def train(model, train_loader, val_loader, epochs=EPOCHS):
    # Compute class weights from training set
    train_labels = []
    for batch in train_loader:
        train_labels.extend(batch.y.cpu().numpy().flatten().tolist())
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos]).to(DEVICE) if n_pos > 0 else None
    print(f"Training set: {n_pos} actors, {n_neg} non‑actors, pos_weight={pos_weight.item():.2f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    best_auc = 0.0
    trigger_times = 0
    best_epoch = 0

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        total_loss = 0.0

        # Linear warmup for first 5 epochs
        if epoch < 5:
            for param_group in optimizer.param_groups:
                param_group['lr'] = 0.0001 * (epoch + 1) / 5

        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()

            logits = model(batch, mode='fine-tune')   # (batch, 1)
            targets = batch.y                         # could be (batch,) or (batch,1)
            # Ensure targets have the same shape as logits
            if targets.dim() == 1:
                targets = targets.unsqueeze(1)        # (batch, 1)
            loss = criterion(logits, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

            # Debug shapes once
            if epoch == 0 and total_loss == loss.item():   # only first batch
                print(f"[Debug] logits shape: {logits.shape}, targets shape: {targets.shape}")

        avg_train_loss = total_loss / len(train_loader)

        # --- Validation ---
        model.eval()
        all_probs = []
        all_targets = []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                logits = model(batch, mode='fine-tune')
                targets = batch.y

                probs = torch.sigmoid(logits)
                all_probs.extend(probs.cpu().numpy().flatten())
                all_targets.extend(targets.cpu().numpy().flatten())

        all_probs = np.array(all_probs)
        all_targets = np.array(all_targets)
        all_preds = (all_probs > 0.5).astype(float)

        # Metrics
        acc = accuracy_score(all_targets, all_preds)
        if len(np.unique(all_targets)) > 1:
            auc = roc_auc_score(all_targets, all_probs)
        else:
            auc = 0.5
        prec = precision_score(all_targets, all_preds, zero_division=0)
        rec = recall_score(all_targets, all_preds, zero_division=0)

        scheduler.step(auc)

        # Logging
        if epoch % 5 == 0 or trigger_times >= PATIENCE - 2:
            print(
                f"Epoch {epoch:3d} | "
                f"Loss: {avg_train_loss:.4f} | "
                f"Acc: {acc:.4f} | AUC: {auc:.4f} | "
                f"Prec: {prec:.4f} | Rec: {rec:.4f} | "
                f"Patience: {trigger_times}/{PATIENCE}"
            )

        # Early stopping based on AUC
        if auc > best_auc:
            best_auc = auc
            best_epoch = epoch
            trigger_times = 0
            torch.save(model.state_dict(), 'best_astrognn.pth')
            print(f"✓ New best AUC: {auc:.4f} (epoch {epoch})")
        else:
            trigger_times += 1
            if trigger_times >= PATIENCE:
                print(f"\n⚠ Early stopping at epoch {epoch} – best AUC {best_auc:.4f} from epoch {best_epoch}")
                break

    print(f"\nTraining finished. Best AUC: {best_auc:.4f} (epoch {best_epoch})")
    return {
        'best_auc': best_auc,
        'best_epoch': best_epoch,
    }

# ──────────────────────────────────────
# Main
# ──────────────────────────────────────
def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return

    # Load dataset (binary labels now created in dataset.py)
    dataset = NatalChartDataset(root=ROOT_DIR, csv_path=CSV_PATH)
    print(f"✓ Dataset loaded: {len(dataset)} charts")

    # Quick class balance check
    labels = [d.y.item() for d in dataset]
    print(f"Class distribution: {sum(labels):.0f} actors, {len(labels)-sum(labels):.0f} non‑actors")

    # Split
    n_train = int(0.8 * len(dataset))
    train_dataset = dataset[:n_train]
    val_dataset = dataset[n_train:]

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model (binary output → num_classes=1)
    model = AstroGNN(hidden_dim=HIDDEN_DIM, num_classes=1).to(DEVICE)

    results = train(model, train_loader, val_loader)

    print("\n" + "="*50)
    print(f"Best validation AUC: {results['best_auc']:.4f} at epoch {results['best_epoch']}")

if __name__ == '__main__':
    main()