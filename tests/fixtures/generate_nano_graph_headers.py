#!/usr/bin/env python3
"""Audit the pinned Nano graph weights without downloading tensor payloads."""

import argparse
import hashlib
import json
import pathlib
import struct
import time
import urllib.error
import urllib.request

REVISION = "fe4143e388795a58a92974891b2e45092a53dc1d"
INDEX_SHA256 = "e4f8729dca1df07816a914b620c6c32976c89b74061740507e43d5a0279ff0ad"
CONFIG_SHA256 = "dd9fa380ac107b0477db5a26108db9febe6378e7bb3966a107944853ec4f76f8"
BASE = f"https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/resolve/{REVISION}/"
PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
EXPERTS = 128


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch_index(path):
    if path:
        data = pathlib.Path(path).read_bytes()
    else:
        with urllib.request.urlopen(BASE + "model.safetensors.index.json", timeout=60) as response:
            data = response.read(2 * 1024 * 1024 + 1)
    if len(data) > 2 * 1024 * 1024 or sha256(data) != INDEX_SHA256:
        raise ValueError("unexpected checkpoint index")
    return json.loads(data)["weight_map"]


def fetch_range(shard, start, end):
    request = urllib.request.Request(
        BASE + shard + "?header_range=" + str(end),
        headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                actual = response.headers.get("Content-Range", "")
                if response.status != 206 or not actual.startswith(f"bytes {start}-{end}/"):
                    raise ValueError(f"unexpected ranged response for {shard}: {response.status} {actual}")
                data = response.read(end - start + 2)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if len(data) != end - start + 1:
        raise ValueError(f"unexpected range size for {shard}")
    return data


def fetch_header(shard):
    size = struct.unpack("<Q", fetch_range(shard, 0, 7))[0]
    if size > 16 * 1024 * 1024:
        raise ValueError(f"unexpected header size for {shard}: {size}")
    data = fetch_range(shard, 0, size + 7)[8:]
    return shard, sha256(data), json.loads(data)


def expected_names():
    individual = {"backbone.embeddings.weight", "backbone.norm_f.weight", "lm_head.weight"}
    experts = {}
    for layer, kind in enumerate(PATTERN):
        prefix = f"backbone.layers.{layer}."
        individual.add(prefix + "norm.weight")
        if kind == "*":
            individual.update(prefix + f"mixer.{part}_proj.weight" for part in ("q", "k", "v", "o"))
        elif kind == "E":
            individual.update(
                prefix + name
                for name in (
                    "mixer.gate.weight",
                    "mixer.gate.e_score_correction_bias",
                    "mixer.shared_experts.up_proj.weight",
                    "mixer.shared_experts.down_proj.weight",
                )
            )
            experts[str(layer)] = {
                prefix + f"mixer.experts.{expert}.{part}_proj.weight"
                for expert in range(EXPERTS)
                for part in ("up", "down")
            }
    return individual, experts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", help="use a previously downloaded, hash-verified index")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--index-only", action="store_true", help="audit names without fetching headers")
    mode.add_argument("--sample", action="store_true", help="audit the representative attention and expert headers")
    args = parser.parse_args()
    config = pathlib.Path(__file__).with_name("nano-config.json").read_bytes()
    if sha256(config) != CONFIG_SHA256:
        raise ValueError("unexpected pinned config bytes")
    index = fetch_index(args.index)
    individual, groups = expected_names()
    expected = individual | set().union(*groups.values())
    mamba = {
        f"backbone.layers.{layer}.mixer.{name}"
        for layer, kind in enumerate(PATTERN)
        if kind == "M"
        for name in (
            "in_proj.weight", "conv1d.weight", "dt_bias", "A_log", "D",
            "norm.weight", "out_proj.weight", "conv1d.bias",
        )
    }
    if set(index) != expected | mamba:
        raise ValueError("unexpected checkpoint tensor inventory")
    if args.index_only:
        summary = {
            "revision": REVISION,
            "index_sha256": INDEX_SHA256,
            "config_sha256": CONFIG_SHA256,
            "tensor_count": len(index),
            "names_sha256": sha256("".join(name + "\n" for name in sorted(index)).encode()),
        }
        target = pathlib.Path(__file__).with_name("nano-graph-index.json")
        target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"Audited {len(index)} checkpoint tensor names")
        return
    known_headers = json.loads(
        pathlib.Path(__file__).with_name("nano-mamba2-headers.json").read_text(encoding="utf-8")
    )["sha256_of_raw_headers"]

    def verify_header(shard, digest):
        if shard in known_headers and known_headers[shard] != digest:
            raise ValueError(f"header hash changed for {shard}")

    if args.sample:
        names = {
            name for name in expected
            if name.startswith(("backbone.layers.1.", "backbone.layers.5."))
            and (".experts." not in name or ".experts.0." in name)
        }
        headers = {}
        tensors = {}
        for shard in sorted({index[name] for name in names}):
            shard, digest, entries = fetch_header(shard)
            verify_header(shard, digest)
            headers[shard] = digest
            for name in names & entries.keys():
                if index[name] != shard or name in tensors:
                    raise ValueError(f"wrong or duplicate shard for {name}")
                tensors[name] = {"dtype": entries[name]["dtype"], "shape": entries[name]["shape"]}
        if tensors.keys() != names:
            raise ValueError("sample tensors missing from checkpoint headers")
        result = {"revision": REVISION, "sha256_of_raw_headers": headers, "tensors": tensors}
        target = pathlib.Path(__file__).with_name("nano-graph-header-sample.json")
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"Audited {len(tensors)} representative header entries")
        return
    for layer, kind in enumerate(PATTERN):
        if kind in "E*":
            prefix = f"backbone.layers.{layer}."
            actual = {name for name in index if name.startswith(prefix)}
            if actual != {name for name in expected if name.startswith(prefix)}:
                raise ValueError(f"unexpected checkpoint tensors for layer {layer}")
    if {name for name in index if not name.startswith("backbone.layers.")} != {
        "backbone.embeddings.weight", "backbone.norm_f.weight", "lm_head.weight"
    }:
        raise ValueError("unexpected model-level checkpoint tensors")
    if not expected <= index.keys():
        raise ValueError("checkpoint index is missing graph tensors")
    headers = {}
    tensors = {}
    for shard in sorted(set(index.values())):
        shard, digest, entries = fetch_header(shard)
        verify_header(shard, digest)
        headers[shard] = digest
        for name in expected & entries.keys():
            if index[name] != shard or name in tensors:
                raise ValueError(f"wrong or duplicate shard for {name}")
            tensors[name] = {"dtype": entries[name]["dtype"], "shape": entries[name]["shape"]}
    if tensors.keys() != expected:
        raise ValueError("the checkpoint headers do not contain the expected tensors")
    summaries = {}
    for layer, names in groups.items():
        lines = [
            f"{name}\t{tensors[name]['dtype']}\t{','.join(map(str, tensors[name]['shape']))}\n"
            for name in sorted(names)
        ]
        summaries[layer] = {"count": len(lines), "sha256": sha256("".join(lines).encode())}
    result = {
        "revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "config_sha256": CONFIG_SHA256,
        "sha256_of_raw_headers": headers,
        "tensors": {name: tensors[name] for name in sorted(individual)},
        "expert_groups": summaries,
    }
    target = pathlib.Path(__file__).with_name("nano-graph-headers.json")
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Audited {len(individual)} individual tensors and {sum(map(len, groups.values()))} experts")


if __name__ == "__main__":
    main()
