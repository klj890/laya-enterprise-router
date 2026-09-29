"""Load the exported checkpoint and calibrated conservative routing policy."""
import argparse
import json
from pathlib import Path

from .runtime import LABELS, apply_policy, load_agent, load_deployment_policy, load_questions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", help="One current user turn")
    inputs.add_argument("--state-json", help="UTF-8 JSON file containing a chronological conversation list")
    args = parser.parse_args(argv)
    model = Path(args.model)
    questions = load_questions(model / "schema.json")
    policy = load_deployment_policy(model / "policy.json")
    state = [{"role": "user", "content": args.text}] if args.text is not None else json.loads(Path(args.state_json).read_text(encoding="utf-8"))
    if not isinstance(state, list) or not state or any(not isinstance(turn, dict) or not isinstance(turn.get("content"), str) or turn.get("role") not in {"system", "user", "assistant"} for turn in state):
        raise ValueError("state-json requires nonempty chronological role/content turns")
    agent = load_agent(model, args.device)
    answer = agent.system_one(state, questions)["answers"]["rag_action"]
    action = apply_policy([answer["probabilities"][label] for label in LABELS], policy, answer["choice"])
    print(json.dumps({"action": action,
                      "model_choice": answer["choice"], "probabilities": answer["probabilities"],
                      "decision_source": "confidence_policy_v3" if policy.get("version") == 3 else "legacy_skip_policy",
                      "abstain": action == "abstain",
                      "fallback_used": (action != answer["choice"] and policy.get("version") != 3),
                      "rag_dispatch_count": 0, "external_rag_call_count": 0,
                      "auto_skip_enabled": policy.get("enabled"), "device": str(agent.device)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
