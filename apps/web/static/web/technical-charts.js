(function (global) {
  'use strict';

  const { esc } = global.TwpChartTheme;
  const f1 = v => v.toFixed(1);
  const has = v => v !== null && v !== undefined;
  const md = iso => Number(iso.slice(5, 7)) + '/' + Number(iso.slice(8, 10));

  const LEVELS = [
    ['target_ref', '停利參考', 'var(--model)', '6 3'],
    ['resistance', '壓力', 'var(--ink-3)', ''],
    ['entry_price', '進場價', 'var(--ink)', '2 3'],
    ['support', '支撐', 'var(--ink-3)', ''],
    ['stop', '停損', 'var(--warn)', '6 3']
  ];

  function swatch(color, dash) {
    return '<svg class="t-key" aria-hidden="true" width="18" height="8" viewBox="0 0 18 8"><line x1="0" x2="18" y1="4" y2="4" stroke="' + color + '" stroke-width="2"' + (dash ? ' stroke-dasharray="' + dash + '"' : '') + '></line></svg>';
  }

  function candles(row, name) {
    const bars = row.bars || [];
    if (!bars.length) return '<p class="muted small t-nobars">沒有 K 線資料。</p>';
    const levels = LEVELS.filter(level => has(row[level[0]]));
    const values = bars.flatMap(bar => [bar.high, bar.low]).concat(levels.map(level => row[level[0]]));
    const W = 340, H = 150, pad = 6;
    const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
    const y = v => pad + (hi - v) / span * (H - 2 * pad);
    const step = W / bars.length, body = Math.max(2, step * 0.6);
    const lines = levels.map(([field, , color, dash]) => '<line class="lv-' + field + '" x1="0" x2="' + W + '" y1="' + f1(y(row[field])) + '" y2="' + f1(y(row[field])) + '" stroke="' + color + '"' + (dash ? ' stroke-dasharray="' + dash + '"' : '') + '></line>').join('');
    const marks = bars.map((bar, i) => {
      const x = i * step + step / 2, up = bar.close >= bar.open, color = up ? 'var(--up)' : 'var(--down)';
      const top = y(Math.max(bar.open, bar.close)), height = Math.max(1, Math.abs(y(bar.open) - y(bar.close)));
      return '<g class="bar"><title>' + esc(md(bar.date) + '　開 ' + bar.open + '　高 ' + bar.high + '　低 ' + bar.low + '　收 ' + bar.close) + '</title>' +
        '<rect x="' + f1(i * step) + '" y="0" width="' + f1(step) + '" height="' + H + '" fill="transparent"></rect>' +
        '<line x1="' + f1(x) + '" x2="' + f1(x) + '" y1="' + f1(y(bar.high)) + '" y2="' + f1(y(bar.low)) + '" stroke="' + color + '"></line>' +
        '<rect x="' + f1(x - body / 2) + '" y="' + f1(top) + '" width="' + f1(body) + '" height="' + f1(height) + '" fill="' + color + '"></rect></g>';
    }).join('');
    return '<svg class="t-candles" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' + esc(name) + ' 最近 ' + bars.length + ' 根日 K 與價位線">' + lines + marks + '</svg>';
  }

  function ticksOf(lo, hi) {
    const span = hi - lo || 0.02;
    const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5].find(s => span / s <= 5) || 1;
    const first = Math.floor(lo / step + 1e-9), last = Math.max(first + 1, Math.ceil(hi / step - 1e-9));
    return Array.from({ length: last - first + 1 }, (_, k) => Number(((first + k) * step).toFixed(2)));
  }

  function drawLines(host, days, series) {
    const values = series.flatMap(line => line.values).filter(has);
    const W = Math.max(320, host.clientWidth || 1200), H = 280, padL = 44, padR = 12, padT = 14, padB = 28;
    const ticks = ticksOf(Math.min(1, ...values), Math.max(1, ...values));
    const low = ticks[0], high = ticks[ticks.length - 1];
    const x = i => padL + (days.length < 2 ? 0 : i / (days.length - 1)) * (W - padL - padR);
    const y = v => padT + (high - v) / (high - low) * (H - padT - padB);
    const path = line => {
      let open = false;
      return line.values.map((v, i) => {
        if (!has(v)) { open = false; return ''; }
        const move = (open ? 'L' : 'M') + f1(x(i)) + ' ' + f1(y(v));
        open = true;
        return move;
      }).join('');
    };
    const every = Math.max(1, Math.ceil(days.length / Math.max(2, Math.floor(W / 110))));
    host.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' + esc(series.map(line => line.name).join('、')) + ' 的每日淨值，第一個訊號日收盤是 1">' +
      ticks.map(v => '<line x1="' + padL + '" x2="' + (W - padR) + '" y1="' + f1(y(v)) + '" y2="' + f1(y(v)) + '" stroke="' + (v === 1 ? 'var(--svg-zero)' : 'var(--svg-grid)') + '"></line><text x="' + (padL - 8) + '" y="' + f1(y(v) + 4) + '" text-anchor="end" fill="var(--ink-3)" font-size="12">' + v.toFixed(2) + '</text>').join('') +
      days.map((day, i) => i % every === 0 ? '<text x="' + f1(x(i)) + '" y="' + (H - 8) + '" text-anchor="' + (i === 0 ? 'start' : x(i) > W - 40 ? 'end' : 'middle') + '" fill="var(--ink-3)" font-size="12">' + md(day) + '</text>' : '').join('') +
      '<line class="cross" y1="' + padT + '" y2="' + (H - padB) + '" stroke="var(--line-strong)" style="display:none"></line>' +
      series.map(line => '<path class="line-' + line.key + '" d="' + path(line) + '" fill="none" stroke="' + line.color + '" stroke-width="2" stroke-linejoin="round"' + (line.dash ? ' stroke-dasharray="' + line.dash + '"' : '') + '></path>').join('') +
      '<rect class="overlay" x="' + padL + '" y="' + padT + '" width="' + (W - padL - padR) + '" height="' + (H - padT - padB) + '" fill="transparent"></rect></svg>' +
      '<div class="tip" style="display:none"><div class="t"></div><div class="b"></div></div>';
    const svg = host.querySelector('svg'), cross = host.querySelector('.cross'), tip = host.querySelector('.tip'), overlay = host.querySelector('.overlay');
    overlay.addEventListener('pointermove', ev => {
      const rect = svg.getBoundingClientRect();
      const at = ((ev.clientX - rect.left) * (W / rect.width) - padL) / (W - padL - padR);
      const i = Math.max(0, Math.min(days.length - 1, Math.round(at * (days.length - 1))));
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.style.display = '';
      tip.querySelector('.t').textContent = days[i];
      tip.querySelector('.b').innerHTML = series.map(line => '<div>' + esc(line.name) + ' ' + (has(line.values[i]) ? line.values[i].toFixed(4) : '—') + '</div>').join('');
      tip.style.display = ''; tip.style.left = (x(i) / W * 100) + '%';
      tip.style.transform = x(i) > W / 2 ? 'translateX(calc(-100% - 8px))' : 'translateX(8px)';
    });
    overlay.addEventListener('pointerleave', () => { cross.style.display = 'none'; tip.style.display = 'none'; });
  }

  global.TwpTechnicalCharts = { LEVELS: LEVELS, swatch: swatch, candles: candles, drawLines: drawLines, has: has, md: md };
})(window);
