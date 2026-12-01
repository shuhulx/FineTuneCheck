"""CKA (Centered Kernel Alignment) layer-by-layer representation similarity analysis.

Measures how much each layer's representational geometry changed during fine-tuning.
Produces a "forgetting heatmap" showing exactly which layers diverged most.

Reference: Kornblith et al., "Similarity of Neural Network Representations Revisited"
(ICML 2019).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch

from finetunecheck.models import CKAReport
from finetunecheck.utils.device import resolve_model_device

if TYPE_CHECKING:
    from finetunecheck.utils.model_loader import AnalysisModel

logger = logging.getLogger(__name__)


class CKAAnalyzer:
    """Layer-by-layer CKA between base and fine-tuned model representations.

    CKA measures representational similarity independent of rotation/scaling.
    CKA measures centered sample geometry. Layer flags are descriptive heuristics.
    """

    def __init__(self, num_samples: int = 256, batch_size: int = 32) -> None:
        self.num_samples = num_samples
        self.batch_size = batch_size

    @staticmethod
    def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
        """Compute linear CKA between two representation matrices.

        CKA = HSIC(K, L) / sqrt(HSIC(K, K) * HSIC(L, L))
        where K = X @ X^T and L = Y @ Y^T (linear kernels).

        For computational efficiency, we use the equivalent formulation:
        HSIC(X, Y) = ||Y^T X||_F^2 / (n-1)^2  (after centering).

        Args:
            X: Activation matrix of shape [n_samples, n_features_x].
            Y: Activation matrix of shape [n_samples, n_features_y].

        Returns:
            CKA similarity score in [0, 1].
        """
        if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
            raise ValueError("Sample counts must match in two aligned activation matrices")
        if X.shape[0] < 2 or min(X.shape[1], Y.shape[1]) == 0:
            raise ValueError("CKA requires two or more samples and nonempty features")

        def centered(values: torch.Tensor) -> torch.Tensor:
            values = values.cpu().double() if values.device.type == "mps" else values.double()
            if not torch.isfinite(values).all():
                raise ValueError("CKA requires finite activations")
            scale = values.abs().max()
            if scale > 0:
                values = values / scale
            values = values - values[0]
            values = values - values.mean(dim=0)
            scale = values.abs().max()
            if scale == 0:
                raise ValueError("CKA is undefined for constant activations")
            return values / scale

        x, y = centered(X), centered(Y)
        if x.shape[0] <= min(x.shape[1], y.shape[1]):
            k, l = x @ x.T, y @ y.T
            score = (k / k.norm() * (l / l.norm())).sum()
        else:
            score = (x.T @ y).norm().square() / ((x.T @ x).norm() * (y.T @ y).norm())
        return float(score.clamp(0, 1))

    def collect_hidden_states(
        self,
        model: AnalysisModel,
        texts: list[str],
        device: str,
        *,
        aligned_tokens: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        record_tokens: bool = False,
    ) -> dict[int, torch.Tensor]:
        """Collect hidden states from all layers, mean-pooled over sequence length.

        Args:
            model: AnalysisModel wrapping the torch model.
            texts: Input texts to process.
            device: Device string.

        Returns:
            Dict mapping layer_idx -> tensor of shape [num_samples, hidden_dim].
        """
        all_states: dict[int, list[torch.Tensor]] = {}

        for batch_start in range(0, len(texts), self.batch_size):
            batch_texts = texts[batch_start : batch_start + self.batch_size]
            encodings = model.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings["attention_mask"].to(device)

            if (
                input_ids.ndim != 2
                or input_ids.shape != attention_mask.shape
                or input_ids.shape[0] != len(batch_texts)
            ):
                raise ValueError("Invalid sample/token alignment in tokenizer output")
            if (
                not ((attention_mask == 0) | (attention_mask == 1)).all()
                or not attention_mask.any(dim=1).all()
            ):
                raise ValueError("Attention masks must select tokens for every sample")
            if aligned_tokens is not None:
                current = (input_ids.detach().cpu(), attention_mask.detach().cpu())
                if record_tokens:
                    aligned_tokens.append(current)
                elif not all(
                    torch.equal(a, b)
                    for a, b in zip(
                        current, aligned_tokens[batch_start // self.batch_size], strict=True
                    )
                ):
                    raise ValueError("Token IDs or attention masks differ across aligned samples")
            # Use AnalysisModel's hook-based hidden state collection
            hidden_states = model.get_hidden_states(input_ids, attention_mask=attention_mask)

            # Mean-pool over sequence length (respecting attention mask)
            mask_expanded = attention_mask.unsqueeze(-1).float()  # (batch, seq, 1)

            for layer_idx, states in hidden_states.items():
                # states shape: (batch, seq_len, hidden_dim)
                if states.ndim != 3 or states.shape[:2] != input_ids.shape:
                    raise ValueError(
                        "Hidden states must align with the input batch and token positions"
                    )
                masked_states = states * mask_expanded
                token_counts = mask_expanded.sum(dim=1).clamp(min=1)  # (batch, 1)
                pooled = masked_states.sum(dim=1) / token_counts  # (batch, hidden_dim)

                if layer_idx not in all_states:
                    all_states[layer_idx] = []
                all_states[layer_idx].append(pooled.cpu().float())

        result: dict[int, torch.Tensor] = {}
        for layer_idx, tensors in all_states.items():
            result[layer_idx] = torch.cat(tensors, dim=0)

        return result

    def analyze(
        self,
        base_model: AnalysisModel,
        ft_model: AnalysisModel,
        sample_texts: list[str],
    ) -> CKAReport:
        """Full CKA analysis across all layers.

        Collects hidden states from both models on the same inputs,
        then computes CKA per layer.

        Args:
            base_model: AnalysisModel for the base model.
            ft_model: AnalysisModel for the fine-tuned model.
            sample_texts: Texts to use for collecting activations.

        Returns:
            CKAReport with per-layer CKA scores and divergence analysis.
        """
        texts = sample_texts[: self.num_samples]
        if not texts:
            raise ValueError("sample_texts must be non-empty.")

        logger.info("Collecting hidden states from base model (%d samples)...", len(texts))
        base_device = resolve_model_device(base_model)
        tokens: list[tuple[torch.Tensor, torch.Tensor]] = []
        base_states = self.collect_hidden_states(
            base_model, texts, base_device, aligned_tokens=tokens, record_tokens=True
        )

        logger.info("Collecting hidden states from fine-tuned model...")
        ft_device = resolve_model_device(ft_model)
        ft_states = self.collect_hidden_states(ft_model, texts, ft_device, aligned_tokens=tokens)

        per_layer_cka: dict[str, float] = {}
        common_layers = sorted(set(base_states.keys()) & set(ft_states.keys()))

        for layer_idx in common_layers:
            base_act = base_states[layer_idx]
            ft_act = ft_states[layer_idx]

            cka_score = self.linear_cka(base_act, ft_act)
            per_layer_cka[f"layer_{layer_idx}"] = cka_score

        if not per_layer_cka:
            raise ValueError("No compatible hidden-state layers were available for CKA")

        sorted_layers = sorted(per_layer_cka.items(), key=lambda x: x[1])
        most_diverged = [name for name, score in sorted_layers[:5] if score < 0.9]

        mean_cka = float(np.mean(list(per_layer_cka.values())))

        logger.info(
            "CKA analysis complete: mean=%.4f, %d diverged layers",
            mean_cka,
            len(most_diverged),
        )

        return CKAReport(
            per_layer_cka=per_layer_cka,
            most_diverged_layers=most_diverged,
            mean_cka=mean_cka,
        )
