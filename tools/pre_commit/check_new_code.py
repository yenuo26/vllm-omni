# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check new uses of repository-specific APIs and test conventions."""

import ast
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import yaml

MODELS = ("vllm_omni/model_executor/models/", "vllm_omni/diffusion/models/")
CONNECTOR_PATHS = {
    "vllm_omni/distributed/omni_connectors/kv_transfer_manager.py",
    "vllm_omni/distributed/omni_connectors/transfer_adapter/chunk_transfer_adapter.py",
}
CONNECTORS = {
    "SharedMemoryConnector",
    "NixlConnector",
    "MooncakeStoreConnector",
    "MooncakeTransferEngineConnector",
    "MoriTransferEngineConnector",
    "YuanrongConnector",
}
ATTENTION = Path("vllm_omni/diffusion/attention/layer.py")
BACKENDS = "vllm_omni.diffusion.attention.backends."
LOADERS = ("vllm_omni/entrypoints/", "vllm_omni/config/")
TEACACHE_HOOK = Path("vllm_omni/diffusion/cache/teacache/hook.py")


def name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{name(node.value)}.{node.attr}"
    return ""


def imports(node: ast.Import | ast.ImportFrom) -> Iterator[str]:
    for alias in node.names:
        if isinstance(node, ast.ImportFrom) and node.module:
            yield f"{node.module}.{alias.name}"
        else:
            yield alias.name


def check_calls(path: str, node: ast.Call) -> Iterator[str]:
    callee = name(node.func)
    keywords = {kw.arg: kw.value for kw in node.keywords}
    if path.startswith(MODELS) and callee in {"torch.device", "torch.autocast"}:
        device = keywords.get("device" if callee == "torch.device" else "device_type")
        if device is None and node.args:
            device = node.args[0]
        if isinstance(device, ast.Constant) and isinstance(device.value, str):
            if device.value.partition(":")[0] == "cuda":
                yield "Use the tensor device or current_omni_platform.device_type in shared models."
    if path.startswith(LOADERS):
        remote = keywords.get("trust_remote_code")
        if isinstance(remote, ast.Constant) and remote.value is True:
            yield "Pass trust_remote_code from user or model configuration."
    if path in CONNECTOR_PATHS and callee.rsplit(".", 1)[-1] in CONNECTORS:
        yield "Construct connectors with OmniConnectorFactory.create_connector(ConnectorSpec(...))."
    if path.startswith("tests/") and not path.startswith(("tests/buildkite/", "tests/helpers/")):
        if not Path(path).name.startswith("test_"):
            return
        if callee.rsplit(".", 1)[-1] in {"hardware_test", "hardware_marks"}:
            cards = keywords.get("num_cards")
            if isinstance(cards, ast.Constant) and isinstance(cards.value, int) and cards.value > 4:
                yield "New CI tests may request at most four accelerator cards per case."


def _model_branch(test: ast.expr) -> bool:
    return any(
        isinstance(node, ast.Compare)
        and any(
            name(expr).rsplit(".", 1)[-1] in {"model", "model_name", "model_type"}
            for expr in (node.left, *node.comparators)
        )
        and any(isinstance(part, ast.Constant) and isinstance(part.value, str) for part in ast.walk(node))
        for node in ast.walk(test)
    )


def python_findings(path: str, source: bytes) -> Iterator[tuple[ast.AST, str]]:
    tree = ast.parse(source, filename=path)
    top_level = set(tree.body)
    top_level_values = {getattr(statement, "value", None) for statement in tree.body}
    test_path = path.startswith("tests/") and Path(path).name.startswith("test_")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (
                test_path
                and node in top_level_values
                and name(node.func)
                in {
                    "subprocess.Popen",
                    "subprocess.run",
                    "os.system",
                }
            ):
                yield node, "Start external processes in a test or fixture, not at module import."
            for message in check_calls(path, node):
                yield node, message
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = tuple(imports(node))
            if node in top_level and path.startswith(MODELS):
                if any(mod.partition(".")[0] in {"torch_npu", "vllm_ascend"} for mod in modules):
                    yield node, "Load vendor dependencies through platform dispatch or a vendor-specific backend."
            if Path(path) == ATTENTION and any(
                mod.startswith(BACKENDS) and mod[len(BACKENDS) :].partition(".")[0] not in {"abstract", "registry"}
                for mod in modules
            ):
                yield node, "Use get_attn_backend_for_role in the shared attention layer."
            if test_path and isinstance(node, ast.ImportFrom) and node.module:
                if node.module.rsplit(".", 1)[-1].startswith("test_") and any(
                    alias.name == "*" or alias.name.startswith(("test_", "Test")) for alias in node.names
                ):
                    yield node, "Move reusable test logic into a helper or fixture."
        if isinstance(node, ast.If) and _model_branch(node.test):
            calls = {
                name(n.func).rsplit(".", 1)[-1] for stmt in node.body for n in ast.walk(stmt) if isinstance(n, ast.Call)
            }
            if path == "vllm_omni/entrypoints/openai/api_server.py" and calls & {
                "HTTPException",
                "create_error_response",
            }:
                yield node.test, "Declare model-specific endpoint restrictions with EndpointRestriction."
            if path == "vllm_omni/config/config_factory.py" and calls & {"StageConfig", "StagePipelineConfig"}:
                yield node.test, "Resolve model-specific stage topology through resolve_pipeline_config."
        if Path(path) == TEACACHE_HOOK and isinstance(node, ast.Compare):
            if any(name(part).endswith(".__class__.__name__") for part in (node.left, *node.comparators)):
                yield node, "Register model-specific context extraction with register_extractor()."


def _mapping(node: yaml.Node | None) -> dict[str, yaml.Node]:
    if not isinstance(node, yaml.MappingNode):
        return {}
    return {key.value: value for key, value in node.value if isinstance(key, yaml.ScalarNode)}


def _items(node: yaml.Node | None) -> list[yaml.Node]:
    return node.value if isinstance(node, yaml.SequenceNode) else []


def _action_refs(doc: dict[str, yaml.Node]) -> Iterator[yaml.Node]:
    for job in _mapping(doc.get("jobs")).values():
        config = _mapping(job)
        if "uses" in config:
            yield config["uses"]
        for step in _items(config.get("steps")):
            if "uses" in (step_config := _mapping(step)):
                yield step_config["uses"]
    for step in _items(_mapping(doc.get("runs")).get("steps")):
        if "uses" in (step_config := _mapping(step)):
            yield step_config["uses"]


def findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    if path.endswith(".py"):
        for node, message in python_findings(path, source):
            yield node.lineno, ast.dump(node), message
        return
    doc = _mapping(yaml.compose(source, Loader=yaml.SafeLoader))
    if path.startswith(".github/"):
        for ref in _action_refs(doc):
            if isinstance(ref, yaml.ScalarNode) and not ref.value.startswith(("./", "docker://")):
                if not re.fullmatch(r"[0-9a-fA-F]{40}", ref.value.rpartition("@")[2]):
                    yield ref.start_mark.line + 1, ref.value, "Pin external GitHub Actions to a full commit SHA."
        return
    for stage in _items(doc.get("stage_args")) + _items(doc.get("stages")):
        runtime = _mapping(_mapping(stage).get("runtime"))
        if "max_batch_size" in runtime:
            stage_id = _mapping(stage).get("stage_id")
            key = stage_id.value if isinstance(stage_id, yaml.ScalarNode) else ""
            yield (
                runtime["max_batch_size"].start_mark.line + 1,
                key,
                ("Move deprecated runtime.max_batch_size to engine_args.max_num_seqs."),
            )


def _renames(base: str) -> dict[str, str]:
    statuses = subprocess.check_output(["git", "diff", "--name-status", "-z", "-M", base]).decode().split("\0")
    fields = iter(statuses[:-1])
    renamed = {}
    for status, path in zip(fields, fields, strict=True):
        if status.startswith("R"):
            renamed[next(fields)] = path
    return renamed


def main(paths: list[str]) -> int:
    from_ref = os.environ.get("PRE_COMMIT_FROM_REF")
    to_ref = os.environ.get("PRE_COMMIT_TO_REF")
    base = (
        subprocess.check_output(["git", "merge-base", from_ref, to_ref], text=True).strip()
        if from_ref and to_ref
        else "HEAD"
    )
    tracked = set(subprocess.check_output(["git", "ls-tree", "-r", "-z", "--name-only", base]).decode().split("\0"))
    renamed = _renames(base)
    failed = False
    for path in paths:
        current = Path(path).read_bytes()
        old_path = renamed.get(path, path)
        previous = subprocess.check_output(["git", "show", f"{base}:{old_path}"]) if old_path in tracked else b""
        if old_path == path and current == previous:
            continue
        try:
            old = Counter((key, msg) for _, key, msg in findings(old_path, previous))
            for line, fingerprint, message in findings(path, current):
                key = (fingerprint, message)
                if old[key]:
                    old[key] -= 1
                else:
                    print(f"{path}:{line}: {message}")
                    failed = True
        except yaml.YAMLError as exc:
            print(f"{path}: {exc}")
            failed = True
        except SyntaxError as exc:
            print(f"{path}:{exc.lineno}: {exc.msg}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
