"""Compatibility imports for the shared evaluation engine.

Implementation lives in :mod:`distllm.core.evaluation`. Keeping this module
preserves the public import path without maintaining another engine.
"""

from distllm.core.evaluation import (
    EvalBenchmark,
    EvalDB,
    EvalReport,
    EvalResult,
    EvalRunner,
    EvalSample,
    EvalStatus,
    run_all_heim,
)

# Preserve the helper names previously available from this module.
from distllm.core.evaluation.constants import (  # noqa: F401
    _ARENA_SYSTEM_PROMPT,
    _DEFAULT_DB_PATH,
    _EVAL_TIMEOUT_S,
    _MAX_WORKERS,
    _MTBENCH_CATEGORIES,
    _MTBENCH_SYSTEM_PROMPT,
    _SecretStr,
)
from distllm.core.evaluation.formatters import (  # noqa: F401
    PromptFormatter,
    _ArenaPromptFormatter,
    _HeimPromptFormatter,
    _MTBenchPromptFormatter,
)
from distllm.core.evaluation.loaders import (  # noqa: F401
    DatasetLoader,
    _ArenaLoader,
    _GSM8KLoader,
    _HumanEvalLoader,
    _MMLULoader,
    _MTBenchLoader,
)
from distllm.core.evaluation.report import ReportGenerator  # noqa: F401
from distllm.core.evaluation.scorers import (  # noqa: F401
    Scorer,
    _ArenaScorer,
    _ExactMatchScorer,
    _MTBenchScorer,
)
from distllm.core.evaluation.worker import _count_tokens, _WorkerPool  # noqa: F401

__all__ = [
    "EvalBenchmark",
    "EvalDB",
    "EvalReport",
    "EvalResult",
    "EvalRunner",
    "EvalSample",
    "EvalStatus",
    "run_all_heim",
]
