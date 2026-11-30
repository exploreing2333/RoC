const descriptions = {
  'real-drawer': '记住颜色与抽屉的对应关系，把新出现的积木放回正确层。RoC 成功 7/10 次。',
  'real-reveal': '记住三块积木的随机位置，用杯子依次盖住它们，再按红、蓝、黄的顺序揭开。RoC 成功 8/10 次。',
  'real-cleanup': '将电源适配器、两卷胶带和手持风扇收入橙色盒子。RoC 成功 7/10 次。',
  'real-repair': '第一次抓取失败后，智能体让夹爪重新对齐红色方块，再将它放入下层抽屉。',
  'real-revision': '看到抽屉已经关闭，智能体将下一步改为等待新积木。',
  'real-comparison': '同屏查看两种方法在三项任务中的代表性轨迹。画面标注为该次运行的耗时和 Token 用量。',
  'sim-comparison': '从方块排序到电池任务，对照三种控制方法的动作和推理调用。',
  'sim-repair': '抓取发生偏差后，智能体指导机械臂重抓中间托盘中的红色方块。',
  'sim-revision': '智能体识别到左侧托盘空闲，根据当前状态修改放置目标。',
  'sim-events': '依次查看子任务切换、进度异常、关键接触三类事件对执行的影响。'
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
