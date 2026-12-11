"""Exercise the host-only Inkling 2 Small contract through the installed CLI."""

import json
from pathlib import Path
import subprocess
import sys


def main(executable: Path) -> None:
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "cli"

    def invoke(*args: str, expected: int = 0) -> subprocess.CompletedProcess:
        result = subprocess.run([executable, *args], capture_output=True, text=True, check=False)
        assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
        return result

    def plan(inventory: str, context: int, expected: int = 0) -> dict:
        result = invoke("plan", "inkling2-small", "--context", str(context),
                        "--devices", str(fixtures / inventory), "--json", expected=expected)
        return json.loads(result.stdout)

    inspected = json.loads(invoke("inspect", "inkling2_small", "--json").stdout)
    assert inspected["name"] == "inkling2-small"
    metadata = inspected["metadata"]
    dims = metadata["dims"]
    assert (dims["layers"], dims["heads"], dims["experts"], dims["top_k"]) == (48, 48, 384, 8)
    assert metadata["attention"]["global_layers"] == [5, 11, 17, 23, 29, 35, 41, 47]
    assert metadata["schedule"]["order"] == "0..47"
    assert "loop" not in metadata
    for profile in ("exact", "fast", "turbo"):
        config = json.loads(invoke("run", "inkling2-small", "--profile", profile, "--print-effective-config").stdout)
        assert config["model"] == "inkling2-small" and config["profile"] == profile
        assert config["kv"]["native"] == "bf16"

    single = plan("inkling2-small-single.toml", 1048576)
    assert single["status"] == "planned" and not single["measurement"] and not single["execution"]
    assert single["planning_source"] == "model-specification"
    assert single["deployment"]["chosen"]["topology"] == "single"
    rank, = single["deployment"]["ranks"]
    assert rank["footprint"]["weights"] == 390056448320
    assert rank["kv_bytes"] == 34695282688

    pair = plan("inkling2-small-pair.toml", 1048576)
    assert pair["deployment"]["chosen"]["topology"] == "pipeline"
    ranks = pair["deployment"]["ranks"]
    assert all(rank["fits"] for rank in ranks)
    assert [rank["footprint"]["weights"] for rank in ranks] == [220357005632, 183665234240]
    assert [rank["kv_bytes"] for rank in ranks] == [21684551680, 13010731008]

    refused = plan("devices.toml", 8192, expected=2)
    assert refused["status"] == "refused" and len(refused["deployment"]["ranks"]) == 2
    past_limit = plan("inkling2-small-single.toml", 1048577, expected=2)
    assert any("context exceeds the Inkling 2 Small limit" in reason for reason in past_limit["deployment"]["reasons"])

    for verb in ("run", "serve"):
        refused_launch = invoke(verb, "inkling2-small", "--asset", "MODEL.safetensors", "--dry-run", expected=2)
        assert f"no registered {verb} route" in refused_launch.stderr

    print("Inkling 2 Small host specification, CLI and memory plans passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
