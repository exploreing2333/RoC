# RoC · Reasoning on Call

[Project website](https://exploreing2333.github.io/RoC/) · [Paper and supplement (PDF)](assets/papers/roc-paper-and-supplement.pdf) · [arXiv record](https://arxiv.org/abs/2611.26341)

Research project website for *Reasoning on Call: Efficient Agentic Robot Control for Long-Horizon Robot Manipulation*. The site opens with a Battery Try rollout from RMBench. Two method videos explain the online task-state monitor and the RoC control loop, and ten silent clips from the authors’ demonstration video show simulation comparisons, execution repair, plan revision, and SO-ARM101 real-robot trials.

Run `python3 -m http.server 8000` from the repository root and open `http://localhost:8000`. GitHub Pages serves the repository root from the `gh-pages` branch. To prepare a standalone static export, run `python3 build.py` and serve `dist/`.

The control-loop diagram and the two animated method videos are based on Figures 2 and 3 of [the paper by Zilang Cen et al.](https://arxiv.org/html/2611.26341v1), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
