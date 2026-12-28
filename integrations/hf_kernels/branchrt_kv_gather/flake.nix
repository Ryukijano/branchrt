{
  description = "Hugging Face kernel-builder flake for branchrt_kv_gather (K1 multi-layer KV slot gather/scatter)";

  inputs = {
    kernel-builder.url = "github:huggingface/kernel-builder";
  };

  outputs = {
    self,
    kernel-builder,
  }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
