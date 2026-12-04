"""Deep-merge YAML parameter files (later files win) into one temp file for a launch."""
import os
import tempfile

import yaml


def merge(base, over):
    for k, v in over.items():
        base[k] = merge(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def merged_file(paths, name):
    out = {}
    for p in paths:
        with open(p) as f:
            merge(out, yaml.safe_load(f) or {})
    path = os.path.join(tempfile.gettempdir(), name)
    with open(path, "w") as f:
        yaml.safe_dump(out, f)
    return path


if __name__ == "__main__":
    a = {"x": {"y": 1, "z": 2}, "k": [1]}
    merge(a, {"x": {"z": 3}, "k": [2]})
    assert a == {"x": {"y": 1, "z": 3}, "k": [2]}, a
    print("params.merge ok")
