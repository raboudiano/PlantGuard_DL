"""Manually approve and promote an evaluated model candidate."""
import argparse
import json
import re
from pathlib import Path

from ml.pipeline import configure
from ml.registry import promote_checkpoint


def promote_candidate(version: str, approved: bool) -> dict:
    if not approved:
        raise ValueError("Promotion requires explicit manual approval")
    if not re.fullmatch(r"[0-9a-f]{20}", version):
        raise ValueError("Invalid registered model version")

    config = configure()
    candidate = json.loads(
        (Path("models") / "registry" / version / "metadata.json").read_text(encoding="utf-8")
    )
    evaluation = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))
    if (evaluation.get("model_version") != version
            or evaluation.get("checkpoint_sha256") != candidate.get("checkpoint_sha256")
            or evaluation.get("split_sha256") != candidate.get("split_sha256")
            or evaluation.get("split") != "test"):
        raise ValueError("Candidate must have a matching held-out test evaluation before promotion")

    return promote_checkpoint(
        Path("models"),
        version,
        config["registry"]["min_validation_macro_f1"],
        config["registry"]["max_cpu_p95_ms"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="registered candidate version")
    parser.add_argument("--approve", action="store_true", help="confirm manual promotion")
    args = parser.parse_args()
    if not args.approve:
        parser.error("promotion requires the explicit --approve flag")
    print(json.dumps(promote_candidate(args.version, approved=True), indent=2))


if __name__ == "__main__":
    main()
