"""DistLLM gRPC client SDK — JSON-over-gRPC inference client."""

__version__ = "0.1.0"

from distllm_grpc.client import DistLLMGrpcClient, GrpcServerContractError

__all__ = ["__version__", "DistLLMGrpcClient", "GrpcServerContractError"]
