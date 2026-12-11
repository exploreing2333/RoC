# Project website

The root `index.html`, `style.css`, `site.js`, `build_site.py` and research media under `assets/` form the existing static project website. They are independent of model training and controller execution, and are excluded from the Python wheels and code-only archive.

Serve the site with `python3 -m http.server 8000`. `python3 build_site.py` prepares a static export under `dist/`. The existing paper and demonstration assets retain their original attribution and distribution terms. The control-loop figure is adapted from the project paper under CC BY-SA 4.0.
