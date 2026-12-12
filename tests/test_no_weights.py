"""Tests for the degraded mode: weights file missing -> app still starts,
/health reports 503-degraded, /denoise returns a clear 503 message."""

from __future__ import annotations

import os


def test_app_without_weights(tmp_path):
    import subprocess
    import sys

    code = (
        "import os;"
        f"os.environ['MODEL_WEIGHTS_PATH']={str(tmp_path / 'missing.pt' )!r};"
        "os.environ['DEVICE']='cpu';"
        f"os.environ['LOG_DIR']={str(tmp_path)!r};"
        "from fastapi.testclient import TestClient;"
        "from app.main import app;"
        "c=TestClient(app);"
        "h=c.get('/health');"
        "assert h.status_code==503, (h.status_code, h.text);"
        "assert h.json()['model_loaded'] is False;"
        "d=c.post('/denoise', files={'file': ('x.png', b'garbage', 'image/png')});"
        "assert d.status_code==503, (d.status_code, d.text);"
        "assert 'not loaded' in d.json()['detail'].lower();"
        "print('OK')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file))))
    assert "OK" in r.stdout, r.stdout + "\n" + r.stderr
