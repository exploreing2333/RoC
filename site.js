const descriptions = {
  'real-drawer': 'The arm remembers which drawer matches each color, then puts a new block in the correct drawer. RoC succeeded in 7 of 10 trials.',
  'real-reveal': 'The arm memorizes the block locations, covers them with cups, then reveals red, blue, and yellow in order. RoC succeeded in 8 of 10 trials.',
  'real-cleanup': 'The arm packs a power adapter, two rolls of tape, and a handheld fan into the orange box. RoC succeeded in 7 of 10 trials.',
  'real-repair': 'After the first grasp fails, the agent realigns the gripper with the red block and the arm places it in the bottom drawer.',
  'real-revision': 'The agent sees that the drawer is already closed and revises the next subtask to waiting for a new block.',
  'real-comparison': 'Compare representative runs on the three tasks. The time and token counts shown on screen apply to the individual runs.',
  'sim-comparison': 'Compare the actions and reasoning calls of three methods on block ranking, battery handling, and other RMBench tasks.',
  'sim-repair': 'After a misaligned grasp, the agent guides the arm to pick up the red block again from the center tray.',
  'sim-revision': 'The agent notices that the left tray is empty and changes the placement target to match the current scene.',
  'sim-events': 'See how removing subtask transition, progress anomaly, and critical contact triggers affects execution.'
};
for (const gallery of document.querySelectorAll('[data-gallery]')) {
  const video = gallery.querySelector('video');
  const caption = gallery.querySelector('.caption');
  const controls = gallery.querySelectorAll('[data-clip]');
  for (const control of controls) {
    control.addEventListener('click', () => {
      const clip = control.dataset.clip;
      if (control.getAttribute('aria-pressed') !== 'true') {
        for (const other of controls) other.setAttribute('aria-pressed', String(other === control));
        video.poster = 'assets/media/' + clip + '.webp';
        video.src = 'assets/media/' + clip + '.mp4';
        video.setAttribute('aria-label', control.textContent);
        caption.textContent = descriptions[clip];
      }
      video.play().catch(() => { /* Native controls remain available when autoplay is restricted. */ });
    });
  }
  video.addEventListener('play', () => {
    for (const other of document.querySelectorAll('video')) if (other !== video) other.pause();
  });
}
