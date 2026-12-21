"""Regenerate campus/physics.json from the embedded Three.js scene using Chromium."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent / "campus"


def export(browser):
    html = (ROOT / "campus_map.html").read_text(encoding="utf8")
    before, marker, after = html.partition("\ntrees();")
    if not marker:
        raise ValueError("Campus tree initialization missing")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "export.html"
        page.write_text(before + marker + """
document.body.textContent = JSON.stringify({
  width:CW, boxes:SOLIDS, hall, trees:campusTrees, lamps:campusPoles
}, (_, v) => typeof v === 'number' ? +v.toFixed(5) : v);
return;
""" + after, encoding="utf8")
        dom = subprocess.check_output([
            browser, "--headless", "--enable-unsafe-swiftshader", "--dump-dom",
            f"--user-data-dir={tmp}/profile", page.as_uri()
        ], text=True, timeout=60)
    scene = json.loads(dom.rsplit("<body", 1)[1].split(">", 1)[1].split("</body>")[0])
    for key in ("boxes", "trees", "lamps"):
        print(key, len(scene[key]))
        if not scene[key]:
            raise ValueError(key)
    (ROOT / "physics.json").write_text(json.dumps(scene) + "\n", encoding="utf8")


if __name__ == "__main__":
    export(sys.argv[1])
