"""seam: the M2 on-site scripts bootstrap the checkout they ship in.

The laptop installs numpy and scipy only (m2_checklist.md), never the package itself, so
a script that imports homebody must first put its own checkout's src on sys.path. The
repo keeps these scripts under tools/m2_bundle/; the bundle unfolds them into tools/ of
a copy whose src/ sits one level up. The bootstrap must find src/homebody from either
place, and it must run before any homebody import."""
import ast
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = (REPO / "tools/m2_bundle/m2_limit_clip_test.py",
           REPO / "tools/m2_bundle/m2_demo_speed_half.py")
IDS = [path.name for path in SCRIPTS]


def load_script(path):
    spec = importlib.util.spec_from_file_location(f"m2_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def restore_sys_path():
    saved = list(sys.path)
    yield
    sys.path[:] = saved


@pytest.mark.parametrize("script", SCRIPTS, ids=IDS)
def test_the_bootstrap_finds_the_repo_source(script):
    """In the repo the script sits two levels below the checkout root."""
    module = load_script(script)
    inserted = module._ensure_source_on_path()
    assert inserted == REPO / "src"
    assert str(REPO / "src") in sys.path


@pytest.mark.parametrize("script", SCRIPTS, ids=IDS)
def test_the_bootstrap_finds_the_bundle_source(script, tmp_path):
    """In the bundle the script sits directly under the copy's tools/."""
    module = load_script(script)
    bundle = tmp_path / "homebody-main"
    (bundle / "src/homebody").mkdir(parents=True)
    (bundle / "src/homebody/__init__.py").write_text("")
    (bundle / "tools").mkdir()
    anchor = bundle / "tools" / script.name
    anchor.write_text(script.read_text())
    inserted = module._ensure_source_on_path(anchor)
    assert inserted == bundle / "src"
    assert str(bundle / "src") in sys.path


def _bootstrap_index(tree):
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                and getattr(node.value.func, "id", None) == "_ensure_source_on_path":
            return index
    return None


def _homebody_import_index(tree):
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "homebody":
            return index
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "homebody"
                                                for alias in node.names):
            return index
    return None


@pytest.mark.parametrize("script", SCRIPTS, ids=IDS)
def test_the_bootstrap_runs_before_homebody_is_imported(script):
    tree = ast.parse(script.read_text())
    bootstrap = _bootstrap_index(tree)
    first_import = _homebody_import_index(tree)
    assert first_import is not None, "the script is expected to import homebody"
    assert bootstrap is not None, "the script must call _ensure_source_on_path() at top level"
    assert bootstrap < first_import
