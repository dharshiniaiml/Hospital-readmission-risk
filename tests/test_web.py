"""The web page must give the same answers as the Python model."""
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from export_web import LIMITS
from readmission.model import Predictor

DOCS = Path(__file__).resolve().parent.parent / "docs"


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_model_matches_python():
    p, rng = Predictor(), random.Random(0)
    patients = [{**{k: rng.randint(*v) for k, v in LIMITS.items()},
                 **{k: rng.choice(v) for k, v in p.options.items()}} for _ in range(500)]
    code = (f"global.window={{}};require({json.dumps(str(DOCS / 'model.js'))});"
            f"require({json.dumps(str(DOCS / 'predict.js'))});"
            "const p=JSON.parse(require('fs').readFileSync(0));"
            "console.log(JSON.stringify(p.map(x=>window.predictRisk(window.MODEL,x))))")
    run = subprocess.run(["node", "-e", code], input=json.dumps(patients), capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == pytest.approx(p.score(patients).tolist(), abs=1e-4)
