# RoC · Reasoning on Call

[Project website](https://exploreing2333.github.io/RoC/) · [Paper and supplement (PDF)](assets/papers/roc-paper-and-supplement.pdf) · [arXiv record](https://arxiv.org/abs/2611.26341)

Research project website for *Reasoning on Call: Efficient Agentic Robot Control for Long-Horizon Robot Manipulation*. The homepage opens with a looping GIF of the Battery Try rollout from RMBench, with a smaller GIF for phones and a still image for reduced motion. The method section features the authors’ original animated RoC control loop and a comparison of reasoning schedules. Both are looping GIFs with still images for readers who prefer reduced motion. The simulation and SO-ARM101 videos show task execution, execution repair, and plan revision.

Run `python3 -m http.server 8000` from the repository root and open `http://localhost:8000`. GitHub Pages serves the repository root from the `gh-pages` branch. To prepare a standalone static export, run `python3 build.py` and serve `dist/`.

The GIFs are excerpts from the authors’ project presentation. The still control-loop diagram (Figure 2) is from [the paper by Zilang Cen et al.](https://arxiv.org/html/2611.26341v1), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
