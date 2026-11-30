from pathlib import Path
from shutil import copy2, copytree

root = Path(__file__).resolve().parent
out = root / "dist"
out.mkdir(exist_ok=True)
for name in ("index.html", "style.css", "site.js", ".nojekyll"):
    copy2(root / name, out / name)
copytree(root / "assets", out / "assets", dirs_exist_ok=True)
