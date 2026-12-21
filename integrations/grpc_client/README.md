# distllm-grpc-client

gRPC client SDK for DistLLM — JSON-over-gRPC inference client.

The client speaks an explicit JSON-over-gRPC contract on service name
`distllm.InferenceService`:

- `/distllm.InferenceService/ChatCompletion` (unary-unary)
- `/distllm.InferenceService/ChatCompletionStream` (unary-stream)
- `/distllm.InferenceService/Embeddings` (unary-unary)

Request and response bodies are UTF-8 JSON; the full wire format is documented
in `distllm_grpc.client`'s module docstring. There are no generated protobuf
stubs: `proto/node.proto` defines the server's low-level `NodeService`
(forward-pass / layer-weight RPCs), which has no chat or embeddings methods.
If the server does not implement the paths above (gRPC `UNIMPLEMENTED`) or
answers with non-JSON bytes, the client raises `GrpcServerContractError` —
it never silently falls back to another protocol.

Part of the DistLLM integrations family — see the
[main repository](https://github.com/dev25bansal-ops/distributed-llm)
for installation and usage.
