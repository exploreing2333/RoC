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
        video.setAttribute(
          "aria-label",
          control.querySelector(".clip-name").textContent.trim(),
        );
        caption.textContent = descriptions[clip];
      }
      video.play().catch(() => {
        /* Native controls remain available when autoplay is restricted. */
      });
    });
  }
}

const wall = document.getElementById("rollout-wall");
const clips = [...wall.querySelectorAll("video")];
const toggle = document.querySelector(".wall-toggle");
const motion = matchMedia("(prefers-reduced-motion: reduce)");
let playbackEnabled = !motion.matches;
let wallVisible = false;
let playbackRequest = 0;

function updateWallPlayback() {
  const request = ++playbackRequest;
  toggle.textContent = playbackEnabled ? "Pause all clips" : "Play all clips";
  if (!wallVisible || !playbackEnabled || document.hidden) {
    for (const clip of clips) clip.pause();
    return;
  }

  // Start the muted players in the same turn, including on a mobile tap.
  Promise.allSettled(clips.map((clip) => clip.play())).then((results) => {
    if (
      request === playbackRequest &&
      results.every((r) => r.status === "rejected")
    ) {
      playbackEnabled = false;
      updateWallPlayback();
    }
  });
}

toggle.hidden = false;
toggle.addEventListener("click", () => {
  playbackEnabled = !playbackEnabled;
  updateWallPlayback();
});
motion.addEventListener("change", () => {
  playbackEnabled = !motion.matches;
  updateWallPlayback();
});
document.addEventListener("visibilitychange", updateWallPlayback);
const observer = new IntersectionObserver(([entry]) => {
  wallVisible = entry.isIntersecting;
  updateWallPlayback();
});
observer.observe(wall);

// All twelve files have the same loop length. Correct drift after buffering.
const leader = clips[0];
leader.addEventListener("timeupdate", () => {
  if (leader.paused || leader.seeking || !Number.isFinite(leader.duration))
    return;
  for (const clip of clips.slice(1)) {
    if (
      clip.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      clip.paused ||
      clip.seeking
    )
      continue;
    const offset = Math.abs(clip.currentTime - leader.currentTime);
    if (Math.min(offset, leader.duration - offset) > 0.24)
      clip.currentTime = leader.currentTime;
  }
});

// The case studies and ablations have individual controls and different durations.
for (const examples of document.querySelectorAll(
  ".case-studies, .ablation-clips",
)) {
  const videos = examples.querySelectorAll("video");
  const disclosure = examples.closest("details");
  let inView = false;
  const updateExamples = () => {
    const visible =
      inView && !document.hidden && (!disclosure || disclosure.open);
    for (const video of videos) {
      if (!visible || motion.matches) video.pause();
      else
        video.play().catch(() => {
          /* Native controls also allow manual playback. */
        });
    }
  };
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    updateExamples();
  }).observe(examples);
  disclosure?.addEventListener("toggle", updateExamples);
  document.addEventListener("visibilitychange", updateExamples);
  motion.addEventListener("change", updateExamples);
}
