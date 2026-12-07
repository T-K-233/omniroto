"""The quickstart: examples/synthetic_source.py solves without data, examples/quickstart.py solves the fixture clip on
the test rig; the README and the docs hold both verbatim, the package docstring the second."""
import os
import re
import shutil
import subprocess
import sys
import textwrap

import conftest
import roto
from roto.retarget.problem import REPO_ROOT

QUICKSTART = REPO_ROOT / "examples" / "quickstart.py"
SYNTHETIC = REPO_ROOT / "examples" / "synthetic_source.py"


def test_every_copy_of_the_quickstart_is_the_example():
    for example in (SYNTHETIC, QUICKSTART):
        code = example.read_text()
        for page in ("README.md", "docs/index.md", "docs/quickstart.md"):
            assert code in re.findall(r"```python\n(.*?)```", (REPO_ROOT / page).read_text(), re.S), (example, page)
    assert textwrap.indent(QUICKSTART.read_text(), "    ") in roto.__doc__


def test_the_synthetic_example_solves_without_data():
    run = subprocess.run([sys.executable, str(SYNTHETIC)], capture_output=True, text=True, check=True)
    assert run.stdout.splitlines()[0].startswith("(30, 36) ") and run.stdout.split()[-1] == "stationary"   # README


def test_the_quickstart_writes_the_npz_of_the_fixture_clip(tmp_path):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    out = tmp_path / "clip.npz"
    (tmp_path / "roto").mkdir()
    shutil.copy(conftest.RIG, tmp_path / "roto" / "soma_rig.npz")   # the default rig under XDG_CACHE_HOME=tmp_path
    run = subprocess.run([sys.executable, str(QUICKSTART), str(bvh), str(out)], capture_output=True, text=True,
                         check=True, env={**os.environ, "XDG_CACHE_HOME": str(tmp_path)})
    assert run.stdout.splitlines()[0].startswith(f"{conftest.fixture_frames(conftest.robot())} ")
    conftest.check_fixture_output(out, conftest.robot())
