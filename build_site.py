"""Export the GitHub Pages site into dist/."""
from pathlib import Path
from shutil import copy2, copytree, rmtree

root = Path(__file__).resolve().parent
out = root / "dist"
out.mkdir(exist_ok=True)

# Refresh the generated asset directory so renamed PDFs and clips are not retained.
if (out / "assets").exists():
    rmtree(out / "assets")
copytree(root / "assets", out / "assets")
for name in ("index.html", "style.css", "site.js", ".nojekyll"):
    copy2(root / name, out / name)
