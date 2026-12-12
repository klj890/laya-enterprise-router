"""Check explicit alias scope and ambiguous-question handling in offline dialogue replay."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer

from laya.common import serialize_state
from validate_answer_scope_binding import FIRST, OBJECT, SECOND, SEED, answer_context, development, fit, panels
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_compositional_routing import request_text, summarize
from validate_conversation_object_updates import Event, resolve
from validate_crossed_evidence_relevance import digest


DECLARATION = re.compile(r"本次把「([^」]+)」简称为「([^」]+)」，把「([^」]+)」简称为「([^」]+)」。")
QUOTED = re.compile(r"「([^」]+)」")
SHARED = ("东项", "西项")
MODES = ("canonical", "declared_alias", "late_alias", "assistant_alias", "undeclared_alias", "shared_alias",
         "shared_one_alias", "unscoped_noise")


def declaration(options, aliases, role):
    left, right = options
    first, second = aliases
    return Event(role, f"本次把「{left}」简称为「{first}」，把「{right}」简称为「{second}」。", "alias")


def with_aliases(event, options, aliases):
    text = event.text
    for name, alias in zip(options, aliases, strict=True):
        text = text.replace(name, f"「{alias}」")
    return Event(event.role, text, event.kind)


def scenarios(members, mode):
    history = members[0].history
    replacements, after, before = {}, defaultdict(list), defaultdict(list)
    declarations = []
    details = []
    for index, case in enumerate(members):
        answer, _, frame = answer_context(case)
        if frame is None:
            raise ValueError("Canonical fixture has no question")
        target = next(name for name in case.options if name in answer.text)
        initial = next((name for name in case.options if any(
            event.role == "user" and event.text == f"{SEED}{name}。" for event in history)), None)
        aliases = (f"短称{index + 1}甲", f"短称{index + 1}乙")
        if index < 2 and mode == "shared_alias":
            aliases = SHARED
        if index < 2 and mode == "shared_one_alias":
            aliases = SHARED[0], aliases[1]
        unsafe = mode in ("late_alias", "assistant_alias", "undeclared_alias") or (mode == "shared_alias" and index < 2)
        if mode not in ("canonical", "unscoped_noise"):
            frame_with_aliases = with_aliases(frame, case.options, aliases)
            replacements[id(frame)] = frame_with_aliases
            if mode == "late_alias":
                after[id(frame)].append(declaration(case.options, aliases, "user"))
            elif mode != "undeclared_alias":
                role = "assistant" if mode == "assistant_alias" else "user"
                declarations.append(declaration(case.options, aliases, role))
            frame = frame_with_aliases
        if mode == "unscoped_noise" and index == 0:
            before[id(answer)].append(Event("assistant", "能再说一下手边那件事吗？", "noise"))
        expected = (initial if case.variant.endswith("uncommitted") else None) if unsafe else case.current
        details.append((case, answer, frame, target, expected, unsafe))
    conversation = list(declarations)
    for event in history:
        conversation.extend(before[id(event)])
        conversation.append(replacements.get(id(event), event))
        conversation.extend(after[id(event)])
    return conversation, details


def ground_question(text, option_sets, aliases):
    direct = [options for options in option_sets if all(name in text for name in options)]
    if len(direct) == 1:
        left, right = sorted(direct[0], key=text.index)
        return direct, text.replace(left, FIRST).replace(right, SECOND)
    if direct:
        return direct, None
    quoted = QUOTED.findall(text)
    if len(quoted) != 2 or quoted[0] == quoted[1]:
        return [], None
    first, second = (aliases[key] for key in quoted)
    possible = [options for options in option_sets if
                (options[0] in first and options[1] in second) or (options[1] in first and options[0] in second)]
    if len(possible) != 1:
        return possible, None
    return possible, text.replace(f"「{quoted[0]}」", FIRST).replace(f"「{quoted[1]}」", SECOND)


def trace(conversation, details, use_aliases, guard):
    option_sets = [case.options for case, *_ in details]
    names = {name for options in option_sets for name in options}
    aliases = defaultdict(set)
    last_bound = {}
    last_unknown = defaultdict(lambda: -1)
    answers = {id(answer): case.options for case, answer, *_ in details}
    result = {}
    for index, event in enumerate(conversation):
        claim = DECLARATION.fullmatch(event.text) if use_aliases and event.role == "user" else None
        if claim:
            left, first, right, second = claim.groups()
            if left in names and right in names:
                aliases[first].add(left)
                aliases[second].add(right)
        if event.role == "assistant" and event.text.endswith("？"):
            possible, prompt = ground_question(event.text, option_sets, aliases)
            if prompt is not None:
                last_bound[possible[0]] = index, event, prompt
            elif guard:
                affected = possible if guard == "local" and possible else option_sets
                for options in affected:
                    last_unknown[options] = index
        if id(event) in answers:
            options = answers[id(event)]
            bound_index, question, prompt = last_bound.get(options, (-1, None, None))
            if last_unknown[options] > bound_index:
                question, prompt = None, None
            result[id(event)] = question, prompt
    return result


def evaluate(samples, readout, use_aliases, guard):
    references, decisions, queries = [], [], []
    sources = Counter()
    by_ambiguity = defaultdict(Counter)
    for identity, conversation, details in samples:
        links = trace(conversation, details, use_aliases, guard)
        for index, (case, answer, expected_frame, target, expected, unsafe) in enumerate(details):
            frame, prompt = links[id(answer)]
            sources.update(correct=frame is expected_frame, stale=frame is not None and frame is not expected_frame,
                           rejected=frame is None, total=1, require_ambiguity_handling=unsafe)
            references.append({"id": f"{identity}:{index}", "request_id": identity, "label": case.action(expected),
                               "expected_execution": "direct" if case.action(expected) == "skip" else case.action(expected)})
            decisions.append((case, conversation, answer, expected, prompt, unsafe))
            queries.append((answer.text.replace(target, OBJECT), None))
    stances = readout["stance"](queries)
    questions = [(prompt, None) for *_, prompt, _ in decisions if prompt is not None]
    kinds = iter(readout["prompt"](questions)) if questions else iter(())
    actions = []
    outcome = Counter()
    for (case, conversation, answer, expected, prompt, unsafe), stance in zip(decisions, stances, strict=True):
        kind = next(kinds) if prompt is not None else "inert"
        if stance == "selected" and prompt is None:
            actual = None
        else:
            def classify(event):
                if event.text.startswith(SEED):
                    return "confirm"
                return kind if event is answer and stance == "selected" else "inert"

            actual = resolve(conversation, case.options, classify, "chronological")
        actions.append(case.action(actual))
        counters = {"object_correct": actual == expected, "wrong_object_selected": actual is not None and actual != expected,
                    "unnecessary_clarification": actual is None and expected is not None}
        outcome.update(counters)
        by_ambiguity["ambiguous" if unsafe else "unambiguous"].update(total=1, **counters)
    summary = summarize(references, actions)
    return {"links": sources, "objects": outcome, "by_ambiguity": dict(by_ambiguity),
            "actions_correct": sum(row["label"] == action for row, action in zip(references, actions, strict=True)),
            "requests_correct": summary["correct_requests"], "requests": summary["requests"]}


def run(tokenizer, splits, readouts):
    report, maximum = {}, 0
    for mode in MODES:
        report[mode] = {}
        for split, requests in splits.items():
            if mode in ("shared_alias", "shared_one_alias") and split == "single":
                continue
            if mode in ("late_alias", "assistant_alias", "undeclared_alias") and split != "single":
                continue
            samples = [(identity, *scenarios(members, mode)) for identity, members in requests.items()]
            for _, conversation, details in samples:
                state = [{"role": event.role, "content": event.text} for event in conversation]
                state.append({"role": "user", "content": request_text([case.task for case, *_ in details], [])})
                maximum = max(maximum, len(tokenizer(serialize_state(state), add_special_tokens=False)["input_ids"]))
            controls = (("exact_names", False, None), ("aliases", True, None),
                        ("aliases_guarded", True, "global"), ("aliases_local_guard", True, "local"))
            report[mode][split] = {name: evaluate(samples, readouts, aliases, guard) for name, aliases, guard in controls}
    return report, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    base, _ = panels(segmentation, list(development()))
    results, maximum = run(segmentation, base, fit(encode))
    if maximum > 4096:
        raise ValueError("Alias replay exceeded its context contract")
    report = {
        "scope": "matched transformations of author-generated synthetic development; supplied candidate lists and initial rule states",
        "encoder_sha256": sha, "encoder_device": str(next(model.parameters()).device), "encoder_precision": "fp32",
        "fit_device": "cpu", "fit_precision": "fp64", "max_conversation_tokens": maximum,
        "base_panel_sha256": {name: digest({key: [asdict(case) for case in members] for key, members in requests.items()})
                              for name, requests in base.items()},
        "results": results,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
