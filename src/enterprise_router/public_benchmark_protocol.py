"""Frozen public screening development data; never a training/test dataset."""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
import hashlib
import importlib
import inspect
import json
import re
import subprocess
import sys
from unittest.mock import patch

VERSION = "public-screen-v1"
COMMITS = {"ifeval": "d36068b845da4c2b24927fee2cea1e6ef98dadda", "gsm8k": "3101c7d5072418e28b9008a6636bde82a006892c", "bbh": "9ee07bd481feebf959a6b59d61ea57bdcf30964d"}
CHECKERS = ("evaluation_lib.py", "instructions.py", "instructions_util.py", "instructions_registry.py")
ARTIFACT_KEYS = frozenset({"requests.jsonl", "rubrics.jsonl", "verifiers.jsonl", "exclusions.jsonl", "sources/ifeval/LICENSE", "sources/gsm8k/LICENSE", "sources/bbh/LICENSE", "sources/ifeval/instruction_following_eval/__init__.py", *["sources/ifeval/instruction_following_eval/" + name for name in CHECKERS]})
EMPTY_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
SCHEMAS = ("request", "rubric", "verifier", "manifest")
REPO = Path(__file__).resolve().parents[2]
FROZEN_ARTIFACTS = {"exclusions.jsonl": "d44054fc798a16108862a595ca946babf55c9ec5cb2985c41f7865437cb560f4", "requests.jsonl": "32d1223a20c06d3eabd156237ae4a094f93a5073eb66309f53b320e8d966c4c6", "rubrics.jsonl": "b317b591c04006631f5fde4afc7611aa15b860ef9e576b580f3ac7bf10e72802", "verifiers.jsonl": "216272047089dfc52a122ed76d3c268607960b1260b4b35da8b887b20e3d102c"}
FROZEN_SOURCE_DIGEST = "ecb5d25b4cc370d1f90f134691eb047e4ea90e0a926c5170a4d9d618f1eb709e"
GSM_SUFFIX = "\nSolve the problem. End your response with a final line exactly in the form #### <number>."
BBH_SUFFIX = "\nOutput only the correct option label in the form (A)."

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def strict_load(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("nonfinite JSON")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)

def sha(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("unsafe or missing file")
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_rows(path):
    sha(path)
    return [strict_load(line) for line in Path(path).read_text().splitlines()]

def family_hash(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()

def rank(source, family):
    return hashlib.sha256(f"{VERSION}|20260929|{source}|{family}".encode()).hexdigest()

def numeric_answer(value):
    if not isinstance(value, str) or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?\d+)?", value):
        raise ValueError("invalid strict numeric answer")
    try:
        if "/" in value:
            numerator, denominator = value.split("/")
            result = Fraction(Decimal(numerator)) / Fraction(int(denominator))
        else:
            result = Fraction(Decimal(value))
    except (InvalidOperation, ZeroDivisionError) as error:
        raise ValueError("invalid numeric answer") from error
    return str(result)

def gsm_expected(answer):
    match = re.search(r"(?:^|\n)#### ([^\n]+)$", answer)
    if not match or answer.count("####") != 1:
        raise ValueError("missing unique final answer")
    # Upstream thousands separators are presentation only.
    raw = match.group(1)
    if "," in raw and not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
        raise ValueError("invalid thousands separator")
    return numeric_answer(raw.replace(",", ""))

def bbh_family(text):
    context = text.split("\nOptions:")[0]
    context = re.split(r"(?:At the end|Who has|What is|Which)", context)[0]
    return family_hash(context)

def official_modules(root):
    # Use a private package namespace to avoid reusing a previously imported checker.
    import types
    package = types.ModuleType("instruction_following_eval")
    package.__path__ = [str(Path(root) / "instruction_following_eval")]
    names = ["instruction_following_eval"] + ["instruction_following_eval." + Path(x).stem for x in CHECKERS]
    for name in names:
        sys.modules.pop(name, None)
    sys.modules["instruction_following_eval"] = package
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return importlib.import_module("instruction_following_eval.evaluation_lib"), importlib.import_module("instruction_following_eval.instructions_registry")
    finally:
        sys.dont_write_bytecode = prior

def ifeval_reason(record, registry):
    ids, kwargs = record["instruction_id_list"], record["kwargs"]
    if len(ids) != len(kwargs) or not ids:
        return "malformed_instructions"
    for identifier, arguments in zip(ids, kwargs):
        if identifier == "language:response_language":
            return "response_language"
        # Sentence checker needs an externally downloaded punkt resource.
        if identifier not in registry.INSTRUCTION_DICT or identifier == "length_constraints:number_sentences":
            return "unsupported_checker"
        checker = registry.INSTRUCTION_DICT[identifier](identifier)
        required = set(inspect.signature(checker.build_description).parameters)
        if not isinstance(arguments, dict) or set(arguments) != required or any(v is None for v in arguments.values()):
            return "missing_or_null_parameters"
        try:
            with patch("random.choice", side_effect=ValueError("random")), patch("random.randint", side_effect=ValueError("random")):
                checker.build_description(**arguments)
                checker.check_following("Deterministic eligibility check.")
        except Exception:
            return "unsupported_or_random_checker"
        for key, value in arguments.items():
            if isinstance(value, int) and key.startswith("num_"):
                if key == "num_words" and arguments.get("relation") == "at least" and value > 600:
                    return "output_lower_bound"
                if key != "num_words" and value > 40:
                    return "output_lower_bound"
        if re.search(r"(?:at least|minimum of|more than)\s+(?:[1-9]\d{3,}|[7-9]\d\d)\s+words", record["prompt"], re.I):
            return "output_lower_bound"
    return None

def _source(root, commit):
    root = Path(root)
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise ValueError("source commit drift")
    return root

def build(ifeval_root, gsm_root, bbh_root, candidate_pool):
    roots = {"ifeval": _source(ifeval_root, COMMITS["ifeval"]), "gsm8k": _source(gsm_root, COMMITS["gsm8k"]), "bbh": _source(bbh_root, COMMITS["bbh"])}
    _, registry = official_modules(roots["ifeval"])
    inputs, copies, exclusions, strata = {}, {}, [], defaultdict(list)
    def input_file(name, path):
        inputs[name] = sha(path)
        return path
    train = input_file("candidate/requests/train.jsonl", Path(candidate_pool) / "requests/train.jsonl")
    train_rows = {x["request_id"]: x for x in read_rows(train) if x["source_id"] == "ifeval"}
    provenance = input_file("candidate/provenance/records.jsonl", Path(candidate_pool) / "provenance/records.jsonl")
    originals = {}
    with provenance.open() as stream:
        for line in stream:
            # Locate identity before parsing; never materialize unrelated partition bodies.
            ids = re.findall(r'"request_id"\s*:\s*"(ifeval:[^"]+)"', line)
            if any(identity in train_rows for identity in ids):
                row = strict_load(line)
                if row["request_id"] in originals:
                    raise ValueError("duplicate provenance")
                originals[row["request_id"]] = row["original_record"]
    if set(originals) != set(train_rows):
        raise ValueError("missing train provenance")
    for identity, original in originals.items():
        request = train_rows[identity]
        if request["split"] != "train" or request["state"] != [{"role": "user", "content": original["prompt"]}]:
            raise ValueError("IFEval provenance mismatch")
        reason = ifeval_reason(original, registry)
        family = family_hash(original["prompt"])
        if reason:
            exclusions.append({"source_id": "ifeval", "source_record_id": identity, "reason": reason})
        else:
            strata[f"ifeval:{min(3, len(original['instruction_id_list']))}"].append((family, original["prompt"], {"kind": "ifeval_strict", "original_record": original}, {"upstream_key": original["key"], "candidate_request_id": identity}))
    gsm_path = input_file("gsm8k/grade_school_math/data/train.jsonl", roots["gsm8k"] / "grade_school_math/data/train.jsonl")
    gsm = []
    for index, original in enumerate(read_rows(gsm_path)):
        try:
            expected = gsm_expected(original["answer"])
        except ValueError:
            exclusions.append({"source_id": "gsm8k", "source_record_id": index, "reason": "invalid_answer"})
            continue
        steps = len(re.findall(r"<<[^<>]*>>", original["answer"]))
        family = family_hash(original["question"])
        gsm.append((steps, family, original, expected, index))
    gsm.sort(key=lambda row: (row[0], row[1]))
    for index, (steps, family, original, expected, source_index) in enumerate(gsm):
        quartile = min(3, index * 4 // len(gsm)) + 1
        strata[f"gsm8k:q{quartile}"].append((family, original["question"] + GSM_SUFFIX, {"kind": "gsm8k_number", "expected": expected}, {"source_row": source_index, "step_count": steps, "original_record": original}))
    for category in ("logical_deduction", "tracking_shuffled_objects"):
        for size in ("three", "five", "seven"):
            filename = f"{category}_{size}_objects.json"
            path = input_file("bbh/bbh/" + filename, roots["bbh"] / "bbh" / filename)
            data = strict_load(path.read_text())
            for index, original in enumerate(data["examples"]):
                target = original["target"]
                options = re.findall(r"^\(([A-Z])\) ", original["input"], re.M)
                if not re.fullmatch(r"\([A-Z]\)", target) or target[1] not in options:
                    raise ValueError("BBH invalid label")
                family = bbh_family(original["input"])
                strata[f"bbh:{category}:{size}"].append((family, original["input"] + BBH_SUFFIX, {"kind": "bbh_label", "expected": target, "options": options}, {"source_file": filename, "source_row": index, "canary": data["canary"], "original_record": original}))
    quotas = {"ifeval:1": 14, "ifeval:2": 13, "ifeval:3": 13, **{f"gsm8k:q{x}": 10 for x in range(1, 5)}, **{f"bbh:{c}:{s}": n for c in ("logical_deduction", "tracking_shuffled_objects") for s, n in (("three", 7), ("five", 7), ("seven", 6))}}
    requests, verifiers, rubrics, selected = [], [], [], set()
    for stratum, quota in quotas.items():
        source = stratum.split(":")[0]
        eligible = {}
        for item in sorted(strata[stratum], key=canonical):
            if item[0] in eligible:
                exclusions.append({"source_id": source, "source_record_id": item[3], "reason": "duplicate_family"})
            else:
                eligible[item[0]] = item
        pool = sorted(eligible.values(), key=lambda row: (rank(source, row[0]), canonical(row)))
        chosen = 0
        for family, prompt, verifier, provenance in pool:
            identity = source + ":" + family
            if identity in selected:
                exclusions.append({"source_id": source, "source_record_id": provenance, "reason": "duplicate_family"})
                continue
            if chosen >= quota:
                continue
            selected.add(identity)
            request_id = VERSION + ":" + identity
            requests.append({"request_id": request_id, "source_id": source, "family_id": identity, "split": "screening_dev", "stratum": stratum, "state": [{"role": "user", "content": prompt}]})
            verifiers.append({"request_id": request_id, **verifier})
            rubrics.append({"request_id": request_id, "provenance": provenance, "license": {"ifeval": "Apache-2.0", "gsm8k": "MIT", "bbh": "MIT"}[source], "usage": "screening development only; never training or independent test"})
            chosen += 1
        if chosen != quota:
            raise ValueError(f"insufficient eligible families for {stratum}: {chosen}/{quota}")
    for source, root in roots.items():
        for filename in (["LICENSE"] + (["instruction_following_eval/" + x for x in CHECKERS] if source == "ifeval" else [])):
            path = input_file(source + "/" + filename, root / filename)
            copies["sources/" + source + "/" + filename] = path.read_bytes()
    copies["sources/ifeval/instruction_following_eval/__init__.py"] = b""
    files = {"requests.jsonl": requests, "verifiers.jsonl": verifiers, "rubrics.jsonl": rubrics, "exclusions.jsonl": exclusions}
    if hashlib.sha256(canonical(inputs).encode()).hexdigest() != FROZEN_SOURCE_DIGEST:
        raise ValueError("source content drift")
    return files, copies, {"source_commits": COMMITS, "source_hashes": inputs, "quotas": quotas, "eligibility_counts": {key: len(value) for key, value in strata.items()}, "exclusion_counts": dict(Counter(row["reason"] for row in exclusions))}

def prepare(output, **kwargs):
    files, copies, metadata = build(**kwargs)
    output = Path(output)
    if output.exists():
        raise ValueError("output must not exist")
    output.mkdir(parents=True)
    for name, rows in files.items():
        (output / name).write_text("".join(canonical(row) + "\n" for row in rows))
    for name, content in copies.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    manifest = {"version": VERSION, "split": "screening_dev", "data_ready": True, "execution_ready": False, "training_ready": False, "outcome_count": 0, "request_count": 120, **metadata,
                "files": {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*")) if path.is_file()},
                "protocol_sha256": sha(__file__), "schema_hashes": {name: sha(REPO / "schemas/candidate-router" / f"public-screen-{name}.schema.json") for name in SCHEMAS}, "dependency_lock_sha256": sha(REPO / "requirements-public-eval.lock.txt")}
    (output / "manifest.json").write_text(canonical(manifest) + "\n")
    return audit(output)

def audit(output):
    output = Path(output)
    if output.is_symlink() or any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("symlink forbidden")
    manifest = strict_load((output / "manifest.json").read_text())
    from .hard_seed_protocol import _check_schema
    _check_schema(manifest, strict_load((REPO / "schemas/candidate-router/public-screen-manifest.schema.json").read_text()))
    paths = {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()}
    if set(manifest["files"]) != ARTIFACT_KEYS or paths != ARTIFACT_KEYS | {"manifest.json"}:
        raise ValueError("extra or missing artifacts")
    if manifest["source_commits"] != COMMITS or manifest["protocol_sha256"] != sha(__file__):
        raise ValueError("source/protocol drift")
    if hashlib.sha256(canonical(manifest["source_hashes"]).encode()).hexdigest() != FROZEN_SOURCE_DIGEST:
        raise ValueError("frozen source drift")
    for name, digest in manifest["files"].items():
        if sha(output / name) != digest:
            raise ValueError("artifact hash drift")
    if any(manifest["files"].get(name) != digest for name, digest in FROZEN_ARTIFACTS.items()):
        raise ValueError("rehashed frozen data drift")
    if manifest["files"]["sources/ifeval/instruction_following_eval/__init__.py"] != EMPTY_INIT_SHA256:
        raise ValueError("frozen checker package init drift")
    if set(manifest["schema_hashes"]) != set(SCHEMAS):
        raise ValueError("schema hash keys drift")
    for name, digest in manifest["schema_hashes"].items():
        if digest != sha(REPO / "schemas/candidate-router" / f"public-screen-{name}.schema.json"):
            raise ValueError("schema drift")
    if manifest["dependency_lock_sha256"] != sha(REPO / "requirements-public-eval.lock.txt"):
        raise ValueError("dependency drift")
    requests = read_rows(output / "requests.jsonl")
    verifiers = read_rows(output / "verifiers.jsonl")
    rubrics = read_rows(output / "rubrics.jsonl")
    for name, rows in (("request", requests), ("verifier", verifiers), ("rubric", rubrics)):
        schema = strict_load((REPO / "schemas/candidate-router" / f"public-screen-{name}.schema.json").read_text())
        for row in rows:
            _check_schema(row, schema)
    if len(requests) != 120 or len({row["family_id"] for row in requests}) != 120 or dict(Counter(row["stratum"] for row in requests)) != manifest["quotas"]:
        raise ValueError("quota or family drift")
    identities = [row["request_id"] for row in requests]
    if any([row["request_id"] for row in rows] != identities for rows in (verifiers, rubrics)):
        raise ValueError("sidecar mismatch")
    if any(row["split"] != "screening_dev" or set(row) != {"request_id", "source_id", "family_id", "split", "stratum", "state"} or len(row["state"]) != 1 or row["state"][0]["role"] != "user" for row in requests):
        raise ValueError("request schema drift")
    for source in COMMITS:
        license_name = "sources/" + source + "/LICENSE"
        if manifest["files"][license_name] != manifest["source_hashes"][source + "/LICENSE"]:
            raise ValueError("license drift")
    for name in CHECKERS:
        logical = "ifeval/instruction_following_eval/" + name
        if manifest["files"]["sources/" + logical] != manifest["source_hashes"][logical]:
            raise ValueError("checker drift")
    for row, verifier, rubric in zip(requests, verifiers, rubrics):
        prompt = row["state"][0]["content"]
        original = rubric["provenance"].get("original_record")
        if row["source_id"] == "gsm8k" and (prompt != original["question"] + GSM_SUFFIX or verifier["expected"] != gsm_expected(original["answer"])):
            raise ValueError("GSM answer/prompt drift")
        if row["source_id"] == "bbh" and (prompt != original["input"] + BBH_SUFFIX or verifier["expected"] != original["target"]):
            raise ValueError("BBH answer/prompt drift")
        if row["source_id"] == "ifeval" and prompt != verifier["original_record"]["prompt"]:
            raise ValueError("IFEval prompt drift")
    return manifest

def verify(verifier, response, checker_root=None):
    if verifier["kind"] == "gsm8k_number":
        try:
            return gsm_expected(response.strip()) == verifier["expected"]
        except ValueError:
            return False
    if verifier["kind"] == "bbh_label":
        return bool(re.fullmatch(r"\([A-Z]\)", response.strip())) and response.strip() == verifier["expected"]
    if verifier["kind"] == "ifeval_strict":
        if checker_root is None:
            raise ValueError("frozen official checker root required")
        library, _ = official_modules(checker_root)
        record = verifier["original_record"]
        example = library.InputExample(**{key: record[key] for key in ("key", "instruction_id_list", "prompt", "kwargs")})
        return library.test_instruction_following_strict(example, {record["prompt"]: response}).follow_all_instructions
    raise ValueError("unsupported verifier")
