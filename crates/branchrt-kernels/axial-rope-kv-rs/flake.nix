# flake.nix — SCAFFOLD ONLY, never evaluated.
# No `nix` binary exists on spark-1240-tailscale or the Windows dev host
# (TOOLCHAIN_PINS_SPARK.md §4). Written to match the huggingface/kernel-builder
# flake pattern so `hf-kernel-builder check-config` can pick this package up
# once Nix + kernel-builder + HF auth are provisioned.
{
  description = "axial-rope-kv-rs — BranchRT fused axial RoPE + ring KV append (cuda-oxide + CUDA C++ fallback)";

  inputs = {
    kernel-builder.url = "github:huggingface/kernel-builder";
    nixpkgs.follows = "kernel-builder/nixpkgs";
    flake-utils.follows = "kernel-builder/flake-utils";
  };

  outputs =
    {
      self,
      kernel-builder,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        # Pinned for reproducibility with the verified Spark toolchain:
        #   CUDA 13.0.x, sm_121a (GB10), cuda-oxide nightly-2026-08-28.
        buildConfig = {
          cudaCapabilities = [ "12.1" "12.1a" ];
          cudaVersion = "13.0";
        };
        builder = kernel-builder.lib.${system}.withConfig buildConfig;
      in
      {
        packages.default = builder.buildKernel {
          name = "axial-rope-kv-rs";
          src = ./.;
        };
        devShells.default = builder.devShell;
      }
    );
}
