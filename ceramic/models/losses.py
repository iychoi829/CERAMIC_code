import torch


class SurvivalLoss:
    """Cox Proportional Hazards Loss — vectorized implementation.

    The previous version used a Python for-loop over events × at-risk set
    (O(n*k) with Python overhead). This version uses a cumulative log-sum-exp
    approach after sorting, achieving O(n log n) with full GPU parallelism.
    """

    @staticmethod
    def cox_ph_loss(log_hazard: torch.Tensor,
                    time: torch.Tensor,
                    event: torch.Tensor) -> torch.Tensor:
        device = log_hazard.device
        time = time.to(device)
        event = event.to(device)

        # Squeeze log_hazard to 1D if needed
        log_hazard = log_hazard.squeeze(-1)

        # logcumsumexp backward is not implemented for Half — compute in float32
        log_hazard = log_hazard.float()
        time = time.float()
        event = event.float()

        # Sort by survival time (descending order)
        sorted_indices = torch.argsort(time, descending=True)
        log_hazard = log_hazard[sorted_indices]
        time = time[sorted_indices]
        event = event[sorted_indices]

        n_events = event.sum()
        if n_events == 0:
            # No events in batch — use regularization
            return 0.1 * torch.mean(log_hazard ** 2)

        # Vectorized cumulative log-sum-exp over the at-risk set.
        # After descending sort, for position i, the at-risk set is indices [0..i]
        # (all subjects with time >= time[i]).
        # We compute cumulative logsumexp from left to right.
        cumsum_log_hazard = torch.logcumsumexp(log_hazard, dim=0)

        # Cox partial log-likelihood: sum over events of
        # log_hazard[i] - log(sum_{j in at_risk(i)} exp(log_hazard[j]))
        # Negative partial log-likelihood (loss):
        # sum over events of (cumsum_log_hazard[i] - log_hazard[i])
        event_mask = event.bool()
        loss = (cumsum_log_hazard[event_mask] - log_hazard[event_mask]).mean()

        return loss


