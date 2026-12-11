"""Train the policy on prepared, task-independent tensor samples."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    from omegaconf import OmegaConf
    from policy.runtime import run_training

    cfg = OmegaConf.load(args.config)
    Path(cfg.output_dir).expanduser().mkdir(parents=True, exist_ok=True)
    run_training(cfg)


if __name__ == "__main__":
    main()
