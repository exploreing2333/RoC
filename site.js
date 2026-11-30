const descriptions = {
  "real-drawer":
    "The arm remembers which drawer matches each color, then puts a new block in the correct drawer. RoC succeeded in 7 of 10 trials.",
  "real-reveal":
    "The arm memorizes the block locations, covers them with cups, then reveals red, blue, and yellow in order. RoC succeeded in 8 of 10 trials.",
  "real-cleanup":
    "The arm packs a power adapter, two rolls of tape, and a handheld fan into the orange box. RoC succeeded in 7 of 10 trials.",
  "real-repair":
    "After the first grasp fails, the agent realigns the gripper with the red block and the arm places it in the bottom drawer.",
  "real-revision":
    "The agent verifies that all drawers are closed and revises the next subtask to waiting for a new block.",
  "real-comparison":
    "The video compares elapsed time and token counts for the three tasks. Supplementary Table 3 reports average token consumption per episode over 10 trials per task.",
  "sim-comparison":
    "The video compares Direct Control, GPT-as-Policy, and RoC on Blocks Ranking Try, Put Back Block, Battery Try, and Swap T.",
  "sim-events":
    "See how removing subtask transition, progress anomaly, and critical contact triggers affects execution.",
};
for (const gallery of document.querySelectorAll("[data-gallery]")) {
  const video = gallery.querySelector("video");
  const caption = gallery.querySelector(".caption");
  const controls = gallery.querySelectorAll("[data-clip]");
  for (const control of controls) {
    control.addEventListener("click", () => {
      const clip = control.dataset.clip;
      if (control.getAttribute("aria-pressed") !== "true") {
        for (const other of controls)
          other.setAttribute("aria-pressed", String(other === control));
        const chapters = video.querySelector('track[kind="chapters"]');
        const revision = chapters ? "?v=annotated" : "";
        if (chapters) chapters.src = "assets/chapters/" + clip + ".vtt";
        video.poster = "assets/media/" + clip + ".webp" + revision;
        video.src = "assets/media/" + clip + ".mp4" + revision;
        video.setAttribute("aria-label", control.textContent);
        caption.textContent = descriptions[clip];
      }
      video.play().catch(() => {
        /* Native controls remain available when autoplay is restricted. */
      });
    });
  }
}

document.addEventListener(
  "play",
  (event) => {
    if (!(event.target instanceof HTMLVideoElement)) return;
    for (const other of document.querySelectorAll("video")) {
      if (other !== event.target && !other.paused) other.pause();
    }
  },
  true,
);

const heroVideo = document.querySelector("#hero-video");
if (
  heroVideo &&
  !location.hash &&
  !matchMedia("(prefers-reduced-motion: reduce)").matches
) {
  heroVideo.play().catch(() => {
    /* The poster and native play button remain visible. */
  });
}

document.getElementById("watch-method").addEventListener("click", () => {
  document
    .getElementById("method-video")
    .play()
    .catch(() => {
      // The native play control also works after navigating to the section.
    });
});
