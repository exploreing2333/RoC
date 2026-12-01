# RoC · Reasoning on Call

[Project website](https://exploreing2333.github.io/RoC/) · [Paper and supplement (PDF)](assets/papers/roc-paper-and-supplement.pdf) · [arXiv record](https://arxiv.org/abs/2611.26341)

Research project website for *Reasoning on Call: Efficient Agentic Robot Control for Long-Horizon Robot Manipulation*. The homepage presents a borderless animation of reasoning schedules in the hero’s dark green palette beside the introduction, with a stacked arrangement on phones. The method section shows a light-background animation of the RoC control loop, adapted from Figure 2. Both are looping GIFs with still images for reduced motion. The simulation gallery plays 12 demonstration clips together in a 2×2 grid of RMBench tasks, each with three methods side by side. On phones, task groups stack in one column. Execution repair and plan revision appear below the gallery, followed by a collapsible event-trigger ablation. The SO-ARM101 gallery shows the three real-robot tasks and both intervention cases.

Run `python3 -m http.server 8000` from the repository root and open `http://localhost:8000`. GitHub Pages serves the repository root from the `gh-pages` branch. To prepare a standalone static export, run `python3 build.py` and serve `dist/`.

The homepage GIF redraws the four control flows and illustrative agent-call timelines from the project presentation in the site’s dark palette. The method GIF redraws the control loop and event-triggered review timeline in the site’s light palette. The still control-loop diagram (Figure 2) is from [the paper](https://arxiv.org/html/2611.26341v1), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
