"""
Pure-PyTorch training entry point for the ReTraceKT model on the MoocRadar
dataset.

No PyTorch Lightning: the training / validation loops, early stopping and
checkpointing are implemented explicitly.

Pipeline:
    1. Build the training / validation DataLoaders (retracekt.data).
    2. Instantiate the ReTraceKT model with the configured hyper-parameters.
    3. Train with Adam, monitoring the validation AUC with early stopping
       (which never triggers before `min_epochs` epochs).
    4. Save the best checkpoint (highest validation AUC) and report
       AUC / ACC / RMSE / MAE after every epoch.

Run:
    python train.py
"""

import os
import time

import torch
import torch.nn as nn

from config import ModelConfig, DataConfig, TrainConfig
from retracekt import ReTraceKT, build_dataloaders, evaluate_all


# ---------------------------------------------------------------------------
# Early stopping (monitors the validation AUC, higher is better)
# ---------------------------------------------------------------------------
class EarlyStopper:
    """
    Early stopping on a monitored metric (mode="max").

    Stopping is only considered once `min_epochs` epochs have elapsed, and
    triggers after `patience` consecutive epochs without an improvement of
    at least `min_delta`.
    """

    def __init__(self, min_epochs=20, patience=10, min_delta=1e-5):
        self.min_epochs = min_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("-inf")
        self.num_bad_epochs = 0

    def step(self, value, epoch):
        """
        Update the state with the latest metric value.

        Args:
            value : monitored metric of the current epoch
            epoch : current epoch index (0-based)

        Returns:
            improved (bool), should_stop (bool)
        """
        improved = value > self.best + self.min_delta
        if improved:
            self.best = value
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        # Never stop before the minimum number of epochs.
        should_stop = (epoch + 1 >= self.min_epochs) and (self.num_bad_epochs >= self.patience)
        return improved, should_stop


# ---------------------------------------------------------------------------
# Batch utilities
# ---------------------------------------------------------------------------
def move_batch_to_device(batch, device):
    """Move every tensor of a (inputs, target_ids, target) batch to `device`."""
    inputs, target_ids, target = batch
    inputs = {k: v.to(device) for k, v in inputs.items()}
    return inputs, target_ids.to(device), target.to(device)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    Run one training or evaluation epoch.

    Args:
        model     : the ReTraceKT model
        loader    : DataLoader to iterate over
        criterion : loss function (BCEWithLogitsLoss)
        device    : torch device
        optimizer : if given, run in training mode and update the weights;
                    if None, run in evaluation mode under torch.no_grad()

    Returns:
        (avg_loss, metrics_dict)
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_count = 0
    all_outputs, all_targets = [], []

    for batch in loader:
        inputs, target_ids, target = move_batch_to_device(batch, device)

        with torch.set_grad_enabled(is_train):
            output = model(inputs["input_ids"], inputs["input_cat"], inputs["input_master"])

            # Only score positions with a real question (padding has target id 0).
            target_mask = (target_ids != 0)
            output = torch.masked_select(output.squeeze(), target_mask)
            target = torch.masked_select(target, target_mask)

            loss = criterion(output.float(), target.float())

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * target.numel()
        total_count += target.numel()
        all_outputs.append(output.cpu().detach())
        all_targets.append(target.cpu().detach())

    avg_loss = total_loss / max(total_count, 1)
    outputs = torch.cat(all_outputs, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = evaluate_all(targets, outputs)
    return avg_loss, metrics


# ---------------------------------------------------------------------------
# Main training procedure
# ---------------------------------------------------------------------------
def main():
    model_cfg = ModelConfig()
    data_cfg = DataConfig()
    train_cfg = TrainConfig()

    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Data ---------------------------------------------------------------
    train_loader, val_loader = build_dataloaders(data_cfg)

    # --- Model / optimiser / loss -------------------------------------------
    model = ReTraceKT(
        model_cfg,
        text_emb_file=data_cfg.text_emb_file,
        sim_map_path=data_cfg.sim_map_file,
        device=device,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr)
    criterion = nn.BCEWithLogitsLoss()

    # --- Training loop ------------------------------------------------------
    stopper = EarlyStopper(
        min_epochs=train_cfg.min_epochs,
        patience=train_cfg.patience,
        min_delta=train_cfg.min_delta,
    )
    os.makedirs(os.path.dirname(train_cfg.checkpoint_path), exist_ok=True)

    for epoch in range(train_cfg.max_epochs):
        start_time = time.time()

        train_loss, train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, device)

        elapsed = time.time() - start_time

        print(f"\n===== Epoch {epoch + 1}/{train_cfg.max_epochs} ({elapsed:.1f}s) =====")
        print(f"train loss: {train_loss:.5f} | "
              f"auc: {train_metrics['auc']:.5f} | acc: {train_metrics['acc']:.5f} | "
              f"rmse: {train_metrics['rmse']:.5f} | mae: {train_metrics['mae']:.5f}")
        print(f"val   loss: {val_loss:.5f} | "
              f"auc: {val_metrics['auc']:.5f} | acc: {val_metrics['acc']:.5f} | "
              f"rmse: {val_metrics['rmse']:.5f} | mae: {val_metrics['mae']:.5f}")

        # Early stopping + best-checkpoint saving on the validation AUC.
        improved, should_stop = stopper.step(val_metrics["auc"], epoch)
        if improved:
            torch.save(model.state_dict(), train_cfg.checkpoint_path)
            print(f"New best validation AUC: {stopper.best:.5f} "
                  f"(checkpoint saved to {train_cfg.checkpoint_path})")

        if should_stop:
            print(f"\nEarly stopping triggered at epoch {epoch + 1} "
                  f"(best validation AUC: {stopper.best:.5f})")
            break

    print(f"\nTraining finished. Best validation AUC: {stopper.best:.5f}")
    print(f"Best checkpoint: {train_cfg.checkpoint_path}")


if __name__ == "__main__":
    main()
