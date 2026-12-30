"""Pinned benchmark data; unavailable data fails without substituting samples."""

from __future__ import annotations

import abc

from distllm.core.evaluation.models import EvalSample


class DatasetLoader(abc.ABC):
    @abc.abstractmethod
    def load(self, split: str = "test") -> list[EvalSample]:
        """Load real samples or raise with the reason the dataset is unavailable."""
        ...


class _HFDatasetLoader(DatasetLoader):
    dataset_id: str
    dataset_config: str
    revision: str

    def __init__(self, num_samples: int = 20) -> None:
        if not 1 <= num_samples <= 500:
            raise ValueError("num_samples must be between 1 and 500")
        self._num_samples = num_samples

    def _rows(self, split: str):
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Benchmark data requires the optional 'datasets' package. "
                "Install distllm[evaluation], or use a custom JSONL workload."
            ) from exc
        try:
            dataset = load_dataset(
                self.dataset_id,
                self.dataset_config,
                split=split,
                revision=self.revision,
            )
            if not len(dataset):
                raise ValueError("dataset is empty")
            return dataset.shuffle(seed=42).select(range(min(self._num_samples, len(dataset))))
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {self.dataset_id}@{self.revision} ({split}); "
                "no substitute dataset was used. Check dataset access/cache."
            ) from exc

    def _metadata(self, split: str) -> dict[str, str | int]:
        return {
            "source": self.dataset_id,
            "revision": self.revision,
            "dataset_config": self.dataset_config,
            "split": split,
            "shuffle_seed": 42,
        }


class _MMLULoader(_HFDatasetLoader):
    dataset_id = "cais/mmlu"
    dataset_config = "all"
    # Public dataset commit, retained for reproducible benchmark inputs.
    revision = "c30699e8356da336a370243923dbaf21066bb9fe"  # pragma: allowlist secret

    def load(self, split: str = "test") -> list[EvalSample]:
        samples = []
        for item in self._rows(split):
            choices, answer = item["choices"], item["answer"]
            if len(choices) != 4 or not isinstance(answer, int) or not 0 <= answer < 4:
                raise ValueError("Invalid MMLU choices or answer index")
            samples.append(
                EvalSample(
                    question=item["question"],
                    answer="ABCD"[answer],
                    category=item.get("subject", "general"),
                    metadata={**self._metadata(split), "choices": list(choices)},
                )
            )
        return samples


class _GSM8KLoader(_HFDatasetLoader):
    dataset_id = "openai/gsm8k"
    dataset_config = "main"
    # Public dataset commit, retained for reproducible benchmark inputs.
    revision = "740312add88f781978c0658806c59bc2815b9866"  # pragma: allowlist secret

    def load(self, split: str = "test") -> list[EvalSample]:
        return [
            EvalSample(
                question=item["question"],
                answer=item["answer"],
                category="math",
                metadata=self._metadata(split),
            )
            for item in self._rows(split)
        ]


class _HumanEvalLoader(DatasetLoader):
    def __init__(self, num_samples: int = 10) -> None:
        self._num_samples = num_samples

    def load(self, split: str = "test") -> list[EvalSample]:
        raise NotImplementedError(
            "HumanEval is unavailable: isolated execution of official test cases is not "
            "implemented. Source-text similarity is not a code correctness score."
        )


class _MTBenchLoader(DatasetLoader):
    def __init__(self, num_samples: int = 8) -> None:
        self._num_samples = num_samples

    def load(self, split: str = "test") -> list[EvalSample]:
        raise NotImplementedError(
            "MT-Bench is unavailable: the official multi-turn protocol is not implemented. "
            "Use custom expected-answer workloads for preview evaluation."
        )


class _ArenaLoader(DatasetLoader):
    def __init__(self, num_samples: int = 10) -> None:
        self._num_samples = num_samples

    def load(self, split: str = "test") -> list[EvalSample]:
        raise NotImplementedError(
            "Arena is unavailable: a validated pairwise comparison protocol is not implemented. "
            "Use custom expected-answer workloads for preview evaluation."
        )


__all__ = [
    "DatasetLoader",
    "_MMLULoader",
    "_GSM8KLoader",
    "_HumanEvalLoader",
    "_MTBenchLoader",
    "_ArenaLoader",
]
