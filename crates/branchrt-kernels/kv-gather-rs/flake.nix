# HF Kernel Hub flake scaffold (kernel-builder convention).
# NOTE: Nix is NOT installed on spark-1240-tailscale; this flake has never been
# evaluated. Provided for future `hf-kernel-builder` reproducible builds only.
{
  description = "branchrt-kv-gather-rs — multi-layer KV slot gather/scatter kernel";

  inputs = {
    kernel-builder.url = "github:huggingface/kernel-builder";
    nixpkgs.follows = "kernel-builder/nixpkgs";
  };

  outputs = { self, kernel-builder, nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
    in {
      packages = forAllSystems (system:
        let builder = kernel-builder.lib.${system};
        in {
          default = builder.buildKernel {
            name = "branchrt-kv-gather-rs";
            src = ./.;
            # build.toml drives CUDA arch list (sm_89/sm_90/sm_121a).
          };
        });
    };
}
