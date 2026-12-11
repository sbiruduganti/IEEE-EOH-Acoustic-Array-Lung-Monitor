import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from dataset import ICBHIDataset
from model import HierarchicalICBHIModel
from model_qat import (
    HierarchicalICBHIModelQAT,
    load_fp32_weights_into_qat,
    export_finn_qonnx,
)
from train import (
    augment_spectrogram,
    compute_hierarchical_loss,
    build_patient_stratified_folds,
    predict_subset,
    apply_class_offsets,
    tune_class_offsets,
    aggregate_by_patient,
    compute_detailed_metrics,
    print_report_block,
)


def calibrate_quant_ranges(
    model: HierarchicalICBHIModelQAT,
    train_loader: DataLoader,
    device: torch.device,
    num_batches: int = 16,
) -> None:
    model.train()
    with torch.no_grad():
        for b_idx, batch in enumerate(train_loader):
            if b_idx >= num_batches:
                break
            spec = batch["spectrogram"].to(device)
            _ = model(spec)


def get_or_train_fp32_warmstart(
    fold_k: int,
    fp32_checkpoint_dir: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_train_samples: int,
    device: torch.device,
    seed: int,
    fp32_epochs: int = 25,
) -> str:
    """
    Loads existing FP32 audio-only fold weights if present; otherwise trains a fast
    FP32 model on this exact fold split so QAT warm-starts from converged features.
    """
    os.makedirs(fp32_checkpoint_dir, exist_ok=True)
    fp32_fold_ckpt = os.path.join(fp32_checkpoint_dir, f"best_fp32_audio_only_fold{fold_k}.pth")
    if os.path.exists(fp32_fold_ckpt):
        return fp32_fold_ckpt

    print(f"  [Warm-Start] Training {fp32_epochs}-epoch FP32 teacher on Fold {fold_k} first...")
    torch.manual_seed(seed + fold_k)
    fp32_model = HierarchicalICBHIModel().to(device)
    optimizer = torch.optim.AdamW(fp32_model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=fp32_epochs, eta_min=1e-5)

    best_score = -1.0
    for ep in range(1, fp32_epochs + 1):
        fp32_model.train()
        for batch in train_loader:
            spec = augment_spectrogram(batch["spectrogram"].to(device))
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = compute_hierarchical_loss(fp32_model(spec), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fp32_model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        val_lps, val_y, _ = predict_subset(fp32_model, val_loader, device)
        val_rep = compute_detailed_metrics(np.exp(val_lps), val_y)
        score = val_rep["macro_recall_pct"] + 0.01 * val_rep["overall_accuracy_pct"]
        if score >= best_score:
            best_score = score
            torch.save(fp32_model.state_dict(), fp32_fold_ckpt)

    print(f"  [Warm-Start] Saved FP32 Fold {fold_k} checkpoint (Best Val Score: {best_score:.2f}).")
    return fp32_fold_ckpt


def train_qat_audio_only(
    data_dir: str = "/content/icbhi_dataset",
    fp32_checkpoint_dir: str = "/content/checkpoints_fp32_audio_only",
    checkpoint_dir: str = "/content/checkpoints_qat_audio_only",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-4,
    bit_width: int = 8,
    n_folds: int = 5,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Brevitas QAT Audio-Only] Device: {device} | Uniform W{bit_width}A{bit_width} | "
        f"Folds: {n_folds}/5 | Epochs/Fold: {epochs}"
    )

    dataset = ICBHIDataset(data_dir=data_dir)
    if len(dataset) == 0:
        raise RuntimeError(f"No valid cycles loaded from {data_dir}.")

    fold_cycle_indices = build_patient_stratified_folds(dataset, n_splits=5, seed=seed)

    oof_cal_probs_list, oof_raw_lps_list = [], []
    oof_labels_list, oof_pids_list = [], []
    fold_summaries = []

    best_overall_val_macro = -1.0
    best_global_ckpt = os.path.join(checkpoint_dir, "best_qat_w8a8_audio_only_model.pth")
    best_qonnx_path = os.path.join(checkpoint_dir, f"lung_sound_3gate_w{bit_width}a{bit_width}_finn.onnx")

    for fold_k in range(n_folds):
        test_idx = fold_cycle_indices[fold_k]
        val_fold = (fold_k + 1) % 5
        val_idx = fold_cycle_indices[val_fold]
        train_idx = np.concatenate(
            [fold_cycle_indices[f] for f in range(5) if f not in (fold_k, val_fold)]
        )

        train_pids = set(dataset.patient_ids[train_idx])
        val_pids = set(dataset.patient_ids[val_idx])
        test_pids = set(dataset.patient_ids[test_idx])
        assert (
            len(train_pids & val_pids) == 0
            and len(train_pids & test_pids) == 0
            and len(val_pids & test_pids) == 0
        )

        print(
            f"\n==================== QAT FOLD {fold_k + 1}/{n_folds} "
            f"(Test=Fold {fold_k}, Val=Fold {val_fold}) ===================="
        )

        train_labels = dataset.labels[train_idx]
        class_counts = np.bincount(train_labels, minlength=4)
        sample_weights = (1.0 / np.maximum(class_counts, 1))[train_labels]
        sampler = WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_labels),
            replacement=True,
        )

        train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, sampler=sampler)
        val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(Subset(dataset, test_idx), batch_size=batch_size, shuffle=False)

        fp32_fold_ckpt = get_or_train_fp32_warmstart(
            fold_k=fold_k,
            fp32_checkpoint_dir=fp32_checkpoint_dir,
            train_loader=train_loader,
            val_loader=val_loader,
            num_train_samples=len(train_idx),
            device=device,
            seed=seed,
            fp32_epochs=25,
        )

        torch.manual_seed(seed + fold_k)
        model = HierarchicalICBHIModelQAT(bit_width=bit_width).to(device)
        fp32_sd = torch.load(fp32_fold_ckpt, map_location=device, weights_only=True)
        n_loaded, _ = load_fp32_weights_into_qat(model, fp32_sd)
        model.to(device)

        if fold_k == 0:
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f"[Model] W{bit_width}A{bit_width} Quantized 3-Gate CNN | Trainable Params: {total_params:,} | "
                f"Warm-started {n_loaded} tensors from FP32 fold checkpoints"
            )

        calibrate_quant_ranges(model, train_loader, device, num_batches=16)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )

        best_val_score = -1.0
        fold_ckpt = os.path.join(checkpoint_dir, f"best_qat_w8a8_fold{fold_k}.pth")

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                spec = augment_spectrogram(batch["spectrogram"].to(device))
                labels = batch["label"].to(device)

                optimizer.zero_grad()
                out = model(spec)
                loss = compute_hierarchical_loss(out, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                running_loss += loss.item() * labels.size(0)

            scheduler.step()
            train_loss = running_loss / len(train_idx)

            val_lps, val_y, _ = predict_subset(model, val_loader, device)
            val_rep = compute_detailed_metrics(np.exp(val_lps), val_y)
            val_score = val_rep["macro_recall_pct"] + 0.01 * val_rep["overall_accuracy_pct"]

            if val_score >= best_val_score:
                best_val_score = val_score
                torch.save(model.state_dict(), fold_ckpt)
                if val_rep["macro_recall_pct"] >= best_overall_val_macro:
                    best_overall_val_macro = val_rep["macro_recall_pct"]
                    torch.save(model.state_dict(), best_global_ckpt)

            if epoch % 5 == 0 or epoch == epochs:
                print(
                    f"  [Ep {epoch:02d}/{epochs:02d}] Loss: {train_loss:.4f} | "
                    f"Val Macro Recall: {val_rep['macro_recall_pct']:5.2f}% | "
                    f"Val Acc: {val_rep['overall_accuracy_pct']:5.2f}% | "
                    f"Recalls [H/C/P/U]: "
                    f"{val_rep['per_class']['Healthy']['recall_se_pct']:.0f}/"
                    f"{val_rep['per_class']['COPD']['recall_se_pct']:.0f}/"
                    f"{val_rep['per_class']['Pneumonia']['recall_se_pct']:.0f}/"
                    f"{val_rep['per_class']['URTI']['recall_se_pct']:.0f}%"
                )

        # Reload best QAT checkpoint and explicitly ensure all Brevitas quant buffers are on `device`
        state_dict = torch.load(fold_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)

        val_lps, val_y, _ = predict_subset(model, val_loader, device)
        offsets = tune_class_offsets(val_lps, val_y)

        test_lps, test_y, test_pids_list = predict_subset(model, test_loader, device)
        test_cal_probs = apply_class_offsets(test_lps, offsets)
        fold_rep = compute_detailed_metrics(test_cal_probs, test_y)

        print(
            f"  --> QAT Fold {fold_k} Test Macro Recall: {fold_rep['macro_recall_pct']:.2f}% | "
            f"Acc: {fold_rep['overall_accuracy_pct']:.2f}% | "
            f"Calibrated Offsets: {np.round(offsets, 3).tolist()}"
        )

        oof_cal_probs_list.append(test_cal_probs)
        oof_raw_lps_list.append(test_lps + offsets[None, :])
        oof_labels_list.append(test_y)
        oof_pids_list.extend(test_pids_list)
        fold_summaries.append(
            {
                "fold": fold_k,
                "offsets": [round(float(x), 4) for x in offsets],
                "test_macro_recall_pct": fold_rep["macro_recall_pct"],
                "test_overall_acc_pct": fold_rep["overall_accuracy_pct"],
            }
        )

    all_oof_probs = np.concatenate(oof_cal_probs_list, axis=0)
    all_oof_lps = np.concatenate(oof_raw_lps_list, axis=0)
    all_oof_y = np.concatenate(oof_labels_list, axis=0)

    cycle_report = compute_detailed_metrics(all_oof_probs, all_oof_y)
    print_report_block(
        f"QAT W{bit_width}A{bit_width} OUT-OF-FOLD TEST SET ({n_folds} FOLDS, PER-CYCLE)", cycle_report
    )

    pat_lps, pat_y, _ = aggregate_by_patient(all_oof_lps, all_oof_y, oof_pids_list)
    pat_lps -= np.max(pat_lps, axis=-1, keepdims=True)
    pat_probs = np.exp(pat_lps) / np.sum(np.exp(pat_lps), axis=-1, keepdims=True)
    patient_report = compute_detailed_metrics(pat_probs, pat_y)
    print_report_block(
        f"QAT W{bit_width}A{bit_width} OUT-OF-FOLD TEST SET ({n_folds} FOLDS, PATIENT-LEVEL)", patient_report
    )

    # Export on CPU cleanly so QONNX export has zero CUDA/CPU device mismatch
    best_model = HierarchicalICBHIModelQAT(bit_width=bit_width).cpu()
    best_sd = torch.load(best_global_ckpt, map_location="cpu", weights_only=True)
    best_model.load_state_dict(best_sd, strict=False)
    best_model = best_model.cpu()
    export_finn_qonnx(best_model, export_path=best_qonnx_path, input_shape=(1, 1, 128, 128))
    print(f"\n[FINN Export] Exported complete W{bit_width}A{bit_width} quantized graph to {best_qonnx_path}")

    full_report = {
        "architecture": f"qat_w{bit_width}a{bit_width}_3gate_audio_only",
        "n_folds_evaluated": n_folds,
        "qonnx_export_path": best_qonnx_path,
        "fold_summaries": fold_summaries,
        "oof_per_cycle": cycle_report,
        "oof_per_patient": patient_report,
    }
    report_path = os.path.join(checkpoint_dir, f"qat_w{bit_width}a{bit_width}_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"[Done] Saved best QAT weights to {best_global_ckpt} and report to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/icbhi_dataset")
    parser.add_argument("--fp32_checkpoint_dir", type=str, default="/content/checkpoints_fp32_audio_only")
    parser.add_argument("--checkpoint_dir", type=str, default="/content/checkpoints_qat_audio_only")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--bit_width", type=int, default=8)
    parser.add_argument("--n_folds", type=int, default=5)
    args = parser.parse_args()

    train_qat_audio_only(
        data_dir=args.data_dir,
        fp32_checkpoint_dir=args.fp32_checkpoint_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        bit_width=args.bit_width,
        n_folds=args.n_folds,
    )