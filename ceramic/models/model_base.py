from typing import Any, Dict, List

import numpy as np
import pytorch_lightning as pl
import torch

from .metrics import calculate_survival_metrics
from .logging_utils import save_survival_predictions, save_training_logs
from .results_io import dump_test_metrics


class BaseMultiModalSurvivalModule(pl.LightningModule):
    """Base LightningModule for multi-modal survival tasks.

    Child classes must implement:
        - forward_and_loss(batch) -> Dict[str, torch.Tensor]
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

        # Tracking and logging state (same semantics as v1)
        self.train_output_lst: List[Dict[str, torch.Tensor]] = []
        self.val_output_lst: List[Dict[str, torch.Tensor]] = []
        self.test_output_lst: List[Dict[str, torch.Tensor]] = []

        self.val_survival_preds: List[torch.Tensor] = []
        self.val_survival_times: List[torch.Tensor] = []
        self.val_survival_events: List[torch.Tensor] = []

        self.test_survival_preds: List[torch.Tensor] = []
        self.test_survival_times: List[torch.Tensor] = []
        self.test_survival_events: List[torch.Tensor] = []

        self.training_logs: List[Dict[str, Any]] = []

        self.survival_predictions = {
            "val": {"hazard": [], "time": [], "event": [], "patient_id": []},
            "test": {"hazard": [], "time": [], "event": [], "patient_id": []},
        }

        self.log_dir = None
        self.path_prefix = None

    # --------- abstract API ---------
    def forward_and_loss(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    # --------- Lightning hooks ---------
    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        output = self.forward_and_loss(batch)
        survival_loss = output.get(
            "survival_loss", torch.tensor(0.0, device=self.device)
        )

        with torch.no_grad():
            loss_scalar = survival_loss.item() if survival_loss.numel() > 0 else 0.0

            self.train_output_lst.append(
                {
                    "loss": torch.tensor(loss_scalar),
                    "survival_loss": torch.tensor(loss_scalar),
                }
            )

        self.log("train/survival_loss", survival_loss, on_step=True, prog_bar=True)
        return survival_loss

    def on_train_epoch_end(self) -> None:
        if not self.train_output_lst:
            return

        with torch.no_grad():
            survival_losses = []
            for o in self.train_output_lst:
                loss = o["survival_loss"]
                if torch.is_tensor(loss) and loss.numel() > 0:
                    value = loss.item()
                    if not (torch.isnan(torch.tensor(value)) or torch.isinf(torch.tensor(value))):
                        survival_losses.append(torch.tensor(value))
                elif isinstance(loss, (int, float)):
                    survival_losses.append(torch.tensor(loss))

            if survival_losses:
                epoch_survival_loss = torch.stack(survival_losses).mean()
                self.log(
                    "train/survival_loss",
                    epoch_survival_loss,
                    on_epoch=True,
                    prog_bar=True,
                )

                self.training_logs.append(
                    {
                        "epoch": self.current_epoch,
                        "train_survival_loss": epoch_survival_loss.item(),
                        "val_survival_loss": None,
                        "val_c_index": None,
                        "val_hazard_time_corr": None,
                    }
                )

        self.train_output_lst = []

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        output = self.forward_and_loss(batch)
        survival_loss = output.get(
            "survival_loss", torch.tensor(0.0, device=self.device)
        )

        with torch.no_grad():
            loss_scalar = survival_loss.item() if survival_loss.numel() > 0 else 0.0

            self.val_output_lst.append(
                {
                    "loss": torch.tensor(loss_scalar),
                    "survival_loss": torch.tensor(loss_scalar),
                }
            )

            if "log_hazard" in output:
                log_hazard = output["log_hazard"].detach().cpu()
                surv_time = output["survival_time"].detach().cpu()
                surv_event = output["survival_event"].detach().cpu()

                self.val_survival_preds.append(log_hazard)
                self.val_survival_times.append(surv_time)
                self.val_survival_events.append(surv_event)

                # Also collect flat lists for CSV saving (match v1 behavior)
                self.survival_predictions["val"]["hazard"].extend(
                    log_hazard.numpy().reshape(-1).tolist()
                )
                self.survival_predictions["val"]["time"].extend(
                    surv_time.numpy().reshape(-1).tolist()
                )
                self.survival_predictions["val"]["event"].extend(
                    surv_event.numpy().reshape(-1).tolist()
                )

        self.log("val/survival_loss", survival_loss, on_step=True, prog_bar=False)
        return survival_loss

    def on_validation_epoch_end(self) -> None:
        if not self.val_output_lst:
            return

        # Aggregate predictions
        if self.val_survival_preds and self.val_survival_times and self.val_survival_events:
            all_preds = torch.cat(self.val_survival_preds).numpy().squeeze()
            all_times = torch.cat(self.val_survival_times).numpy()
            all_events = torch.cat(self.val_survival_events).numpy()

            # Validation loss
            survival_losses = []
            for o in self.val_output_lst:
                loss = o["survival_loss"]
                if torch.is_tensor(loss):
                    value = loss.item() if loss.numel() > 0 else 0.0
                    if not (np.isnan(value) or np.isinf(value)):
                        survival_losses.append(value)
                elif isinstance(loss, (int, float)):
                    survival_losses.append(loss)

            val_survival_loss = (
                float(np.mean(survival_losses)) if survival_losses else 0.0
            )

            # Metrics
            metric_dict = calculate_survival_metrics(all_preds, all_times, all_events)
            dump_test_metrics(self, metric_dict)
            c_index = metric_dict.get("concordance_index", None)
            hazard_corr = metric_dict.get("hazard_time_correlation", None)

            if c_index is not None:
                self.log("val/concordance_index", c_index, on_epoch=True)
            if hazard_corr is not None:
                self.log("val/hazard_time_correlation", hazard_corr, on_epoch=True)

            if self.training_logs:
                self.training_logs[-1].update(
                    {
                        "val_survival_loss": val_survival_loss,
                        "val_c_index": c_index,
                        "val_hazard_time_corr": hazard_corr,
                    }
                )

            # Save predictions CSV
            if self.path_prefix is not None:
                save_survival_predictions(self.path_prefix, "val", self.survival_predictions)

        # Reset
        self.val_survival_preds = []
        self.val_survival_times = []
        self.val_survival_events = []
        self.val_output_lst = []

        if self.log_dir is not None:
            save_training_logs(self.log_dir, self.training_logs)

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        output = self.forward_and_loss(batch)
        survival_loss = output.get(
            "survival_loss", torch.tensor(0.0, device=self.device)
        )

        with torch.no_grad():
            self.test_output_lst.append({"loss": survival_loss.detach().cpu()})

            if "log_hazard" in output:
                log_hazard = output["log_hazard"].detach().cpu()
                surv_time = output["survival_time"].detach().cpu()
                surv_event = output["survival_event"].detach().cpu()

                self.test_survival_preds.append(log_hazard)
                self.test_survival_times.append(surv_time)
                self.test_survival_events.append(surv_event)

                self.survival_predictions["test"]["hazard"].extend(
                    log_hazard.numpy().reshape(-1).tolist()
                )
                self.survival_predictions["test"]["time"].extend(
                    surv_time.numpy().reshape(-1).tolist()
                )
                self.survival_predictions["test"]["event"].extend(
                    surv_event.numpy().reshape(-1).tolist()
                )

        return survival_loss

    def on_test_epoch_end(self) -> None:
        if not self.test_output_lst:
            return

        if self.test_survival_preds and self.test_survival_times and self.test_survival_events:
            all_preds = torch.cat(self.test_survival_preds).numpy().squeeze()
            all_times = torch.cat(self.test_survival_times).numpy()
            all_events = torch.cat(self.test_survival_events).numpy()

            metric_dict = calculate_survival_metrics(all_preds, all_times, all_events)
            dump_test_metrics(self, metric_dict)
            c_index = metric_dict.get("concordance_index", None)
            hazard_corr = metric_dict.get("hazard_time_correlation", None)

            if c_index is not None:
                self.log("test/concordance_index", c_index, on_epoch=True)
            if hazard_corr is not None:
                self.log("test/hazard_time_correlation", hazard_corr, on_epoch=True)

            if self.path_prefix is not None:
                save_survival_predictions(self.path_prefix, "test", self.survival_predictions)

        self.test_output_lst = []
        self.test_survival_preds = []
        self.test_survival_times = []
        self.test_survival_events = []

