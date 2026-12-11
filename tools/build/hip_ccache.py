#!/usr/bin/env python3
"""Isolate HIP ccache entries by the ordered device macro options."""

import hashlib
import json
import os
import subprocess
import sys


def main():
    ccache, compiler, *args = sys.argv[1:]
    env = os.environ.copy()
    if any(arg.startswith("@") for arg in args):
        # Clang expands response files before it parses options.
        env["CCACHE_DISABLE"] = "1"
    macro_options = []
    rest = iter(args)
    for arg in rest:
        if arg in ("-D", "-U"):
            macro_options.append((arg, next(rest, "")))
        elif arg.startswith(("-D", "-U")):
            macro_options.append((arg[:2], arg[2:]))
        elif arg in ("-Xclang", "-Xarch_device", "-Xarch_host", "--offload-arch", "--cuda-gpu-arch"):
            macro_options.append((arg, next(rest, "")))
        elif arg.startswith(("-Wp,", "-Xarch_", "--offload-arch=", "--cuda-gpu-arch=")):
            macro_options.append((arg,))
    key = json.dumps([env.get("CCACHE_NAMESPACE", ""), macro_options], separators=(",", ":"))
    env["CCACHE_NAMESPACE"] = "strix-hip-v1-" + hashlib.sha256(key.encode()).hexdigest()
    if os.name == "posix":
        os.execvpe(ccache, [ccache, compiler, *args], env)
    return subprocess.call([ccache, compiler, *args], env=env)


if __name__ == "__main__":
    sys.exit(main())
