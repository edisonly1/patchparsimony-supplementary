"""Probe SWE-bench experiments repo to see which Verified submissions ship patches."""
import json
import requests
import sys

CANDIDATES = [
    "20241202_agentless-1.5_claude-3.5-sonnet-20241022",
    "20241029_OpenHands-CodeAct-2.1-sonnet-20241022",
    "20241022_tools_claude-3-5-sonnet-updated",
    "20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022",
    "20250224_tools_claude-3-7-sonnet",
    "20250225_sweagent_claude-3-7-sonnet",
    "20250214_agentless_lite_o3_mini",
    "20250203_openhands_4x_scaled",
    "20250415_openhands",
    "20250122_autocoderover-v2.1-claude-3-5-sonnet-20241022",
    "20241016_composio_swekit",
    "20241028_agentless-1.5_gpt4o",
    "20240620_sweagent_claude3.5sonnet",
    "20250206_agentscope",
    "20240728_sweagent_gpt4o",
    "20240402_sweagent_gpt4",
    "20240628_autocoderover-v20240620",
]


def list_dir(sub):
    url = f"https://api.github.com/repos/SWE-bench/experiments/contents/evaluation/verified/{sub}?per_page=200"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def main():
    out = {}
    for sub in sorted(set(CANDIDATES)):
        try:
            entries = list_dir(sub)
            files = sorted([e["name"] for e in entries])
            has_preds = any("preds" in f.lower() for f in files)
            has_trajs = any("traj" in f.lower() for f in files)
            has_logs = any(f.lower() == "logs" for f in files)
            print(f"{sub}: preds={has_preds} trajs={has_trajs} logs={has_logs}")
            out[sub] = {"files": files, "has_preds": has_preds,
                        "has_trajs": has_trajs, "has_logs": has_logs}
        except Exception as e:
            print(f"{sub}: ERROR {e}", file=sys.stderr)
            out[sub] = {"error": str(e)}
    with open("data/raw/submission_probe.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
