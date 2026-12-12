"""Static checks on the container build files; no Docker needed."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
LOCKS = {"requirements-api.lock": "requirements-api.txt",
         "requirements-kb.lock": "requirements-kb.txt"}
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*==[0-9][A-Za-z0-9.+!_-]*")


def lines(name):
    """Non-blank, non-comment lines, with shell continuations joined."""
    text = (ROOT / name).read_text(encoding="utf-8").replace("\\\n", " ")
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")]


def pins(name):
    return {canonicalize_name(pkg): version
            for pkg, version in (line.split("==") for line in lines(name))}


@pytest.mark.parametrize("dockerfile", ["api", "kb", "web"])
def test_base_images_are_pinned_by_digest(dockerfile):
    froms = [l for l in lines(f"docker/Dockerfile.{dockerfile}") if l.startswith("FROM ")]
    assert froms
    for line in froms:
        assert re.search(r"@sha256:[0-9a-f]{64}( |$)", line), line


@pytest.mark.parametrize("dockerfile", ["api", "kb"])
def test_images_contain_the_scripts(dockerfile):
    assert "COPY scripts/ ./scripts/" in lines(f"docker/Dockerfile.{dockerfile}")


def test_api_image_installs_the_lock():
    text = "\n".join(lines("docker/Dockerfile.api"))
    assert "COPY requirements-api.lock ." in text
    assert "pip install --no-cache-dir -r requirements-api.lock" in text


def test_kb_image_installs_the_locked_cpu_torch_then_the_lock():
    runs = [l for l in lines("docker/Dockerfile.kb") if l.startswith("RUN pip ")]
    assert len(runs) == 1
    torch_step, lock_step = runs[0].split("&&")
    assert f"--index-url {CPU_INDEX}" in torch_step
    assert "grep '^torch==' requirements-kb.lock" in torch_step
    assert "-r requirements-kb.lock" in lock_step
    assert "COPY requirements-kb.lock ." in lines("docker/Dockerfile.kb")


def test_kb_image_gets_the_neutral_config():
    steps = lines("docker/Dockerfile.kb")
    neutral = "COPY kb/config.container.yaml ./kb/config.yaml"
    assert steps.index("COPY kb/ ./kb/") < steps.index(neutral)


def test_container_config_is_neutral():
    text = (ROOT / "kb/config.container.yaml").read_text(encoding="utf-8")
    assert "/Users/" not in text
    assert yaml.safe_load(text) == {
        "server": {"host": "0.0.0.0", "port": 8765},
        "index": {"path": "/data/index/mesh-diseases"},
        "adapter": {"path": None, "name": None},
        "lexical": {"enabled": False},
    }


@pytest.mark.parametrize("pattern", [
    "kb/config.yaml", "**/.env", "deploy/hosted/demo-index", "deploy/hosted/mesh"])
def test_local_files_stay_out_of_the_build_context(pattern):
    assert pattern in lines(".dockerignore")


@pytest.mark.parametrize("lock", LOCKS)
def test_lock_lines_are_exact_pins(lock):
    assert lines(lock)
    for line in lines(lock):
        assert PIN.fullmatch(line), line


@pytest.mark.parametrize("lock", LOCKS)
def test_lock_has_no_gpu_builds(lock):
    for line in lines(lock):
        assert "+cu" not in line, line
        assert not line.lower().startswith("nvidia"), line


@pytest.mark.parametrize("lock, requirements", LOCKS.items())
def test_lock_satisfies_its_requirements(lock, requirements):
    locked = pins(lock)
    for line in lines(requirements):
        wanted = Requirement(line)
        name = canonicalize_name(wanted.name)
        assert name in locked, f"{name} missing from {lock}"
        assert wanted.specifier.contains(locked[name]), f"{line} vs {locked[name]}"


def major(lock, name):
    return int(pins(lock)[name].split(".")[0])


def test_tested_major_versions_are_locked():
    # The searcher calls tokenizer.batch_encode_plus, removed in transformers 5.
    assert major("requirements-kb.lock", "transformers") == 4
    assert major("requirements-api.lock", "neo4j") == 6
    # anthropic 2 rejects the temperature argument the re-ranker passes.
    assert major("requirements-api.lock", "anthropic") == 0
    # openai 3 no longer installs httpx, which the re-ranker imports.
    assert major("requirements-api.lock", "openai") < 3
    assert "httpx" in pins("requirements-api.lock")
    # Later releases hide an included router's routes from app.routes, which the
    # tests that every write route is guarded walk.
    assert int(pins("requirements-api.lock")["fastapi"].split(".")[1]) <= 136


def test_nginx_caps_the_request_body_where_it_proxies_the_api():
    """The API reads uploads after Starlette has spooled them, so the size limit
    that protects the disk is nginx's. It must sit on the server block that
    proxies /api/ and be at least the admin context limit (50 MB)."""
    conf = "\n".join(lines("docker/nginx.conf"))
    server = re.search(r"server\s*\{(.*)\}\s*$", conf, re.S).group(1)
    sizes = re.findall(r"^client_max_body_size\s+(\d+)([km]);", server, re.M)
    assert len(sizes) == 1, "one client_max_body_size, at the server level"
    n, unit = sizes[0]
    assert int(n) * {"k": 1 / 1024, "m": 1}[unit] >= 50
    assert re.search(r"location /api/ \{[^}]*proxy_pass http://api:8000;", server, re.S)
    # the web image is what serves that file
    assert "COPY docker/nginx.conf /etc/nginx/conf.d/default.conf" in lines("docker/Dockerfile.web")


# ── the KB kit: the adapter is optional ──────────────────────────────────────

KIT = ROOT / "deploy" / "kb-kit"
KIT_ENV = {"INDEX_HOST_DIR": "/srv/index", "INDEX_PREFIX": "mesh-diseases",
           "KB_AUTH_TOKEN": "t", "CF_TUNNEL_TOKEN": "t"}


def kit_service(adapter_dir):
    """The kit's ``kb`` service as ``docker compose config`` resolves it, with a clean
    environment so that nothing of the developer's shell or kit .env leaks in."""
    docker = shutil.which("docker")
    if docker is None or subprocess.run([docker, "compose", "version"],
                                        capture_output=True).returncode != 0:
        pytest.skip("docker compose is not installed")
    env_file = Path(tempfile.mkdtemp()) / "kit.env"
    values = dict(KIT_ENV, **({"ADAPTER_HOST_DIR": adapter_dir} if adapter_dir is not None else {}))
    env_file.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")
    try:
        done = subprocess.run(
            [docker, "compose", "-f", str(KIT / "docker-compose.yml"), "--env-file", str(env_file),
             "config", "--format", "json"],
            capture_output=True, text=True, timeout=60, env={k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "DOCKER_CONFIG")})
    finally:
        shutil.rmtree(env_file.parent, ignore_errors=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)["services"]["kb"]


@pytest.mark.parametrize("adapter_dir", [None, ""], ids=["unset", "empty"])
def test_kit_without_adapter_does_not_set_the_adapter_path(adapter_dir):
    kb = kit_service(adapter_dir)
    # the variable is empty (or absent), and the search server ignores an empty one
    assert kb["environment"].get("KB_ADAPTER_PATH", "") == ""
    assert not [v for v in kb["volumes"] if v["target"] == "/data/adapter" and v["source"] != str(KIT / "no-adapter")]
    assert (KIT / "no-adapter").is_dir()     # the empty folder mounted in its place


def test_kit_with_an_adapter_sets_the_path_and_mounts_the_folder():
    kb = kit_service("/srv/adapter")
    assert kb["environment"]["KB_ADAPTER_PATH"] == "/data/adapter"
    mounts = {v["target"]: v for v in kb["volumes"]}
    assert mounts["/data/adapter"]["source"] == "/srv/adapter"
    assert mounts["/data/adapter"]["read_only"] is True
    assert kb["environment"]["KB_INDEX_PATH"] == "/data/index/mesh-diseases"


def test_kit_compose_text_makes_the_adapter_depend_on_the_folder_being_set():
    text = (KIT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "KB_ADAPTER_PATH: ${ADAPTER_HOST_DIR:+/data/adapter}" in text
    assert "${ADAPTER_HOST_DIR:-./no-adapter}:/data/adapter:ro" in text
    assert "KB_ADAPTER_PATH: /data/adapter" not in text


def test_kit_does_not_mount_a_local_search_server_config():
    """The image's neutral config (adapter null) is what the kit runs with; the repository's
    kb/config.yaml names the owner's own adapter folder and would bring adapter mode back."""
    for service in yaml.safe_load((KIT / "docker-compose.yml").read_text(encoding="utf-8"))["services"].values():
        assert not [v for v in service.get("volumes", []) if "config.yaml" in str(v)]


def test_search_server_ignores_an_empty_adapter_path(monkeypatch):
    """What the kit sends without an adapter (KB_ADAPTER_PATH set to ""), read the way
    kb/server.py reads it, on top of the image's own config."""
    sys.path.insert(0, str(ROOT / "kb"))
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import server
    finally:
        sys.path.remove(str(ROOT / "kb"))
    args = argparse.Namespace(config=str(ROOT / "kb" / "config.container.yaml"), index_path=None,
                              adapter_path=None, adapter_name=None, host=None, port=None)
    for value in ("", None):
        monkeypatch.setenv("KB_INDEX_PATH", "/data/index/mesh-diseases")
        monkeypatch.delenv("KB_ADAPTER_NAME", raising=False)
        if value is None:
            monkeypatch.delenv("KB_ADAPTER_PATH", raising=False)
        else:
            monkeypatch.setenv("KB_ADAPTER_PATH", value)
        cfg = server._resolve_config(args)
        assert (cfg["adapter_path"], cfg["adapter_name"]) == (None, None)
    monkeypatch.setenv("KB_ADAPTER_PATH", "/data/adapter")        # an explicit one still wins
    assert server._resolve_config(args)["adapter_path"] == "/data/adapter"
