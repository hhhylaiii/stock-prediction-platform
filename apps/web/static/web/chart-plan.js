(function (global) {
  'use strict';

  const { CLEAR, color, alpha, fmt } = global.TwpChartTheme;
  const GROUP = 'twp-plan';
  const RANGE_ID = 'plan-range';
  const NARROW = 480;
  const LABEL_SIZE = 12;
  const LABEL_PAD = 3;
  const LABEL_EDGE = 2;
  const LABEL_STEP = 18;
  const MARK = '訊號日';
  const MARK_RISE = 24;
  const LOOKS = {
    entry: { name: '進場', token: 'model' },
    stop: { name: '停損', token: 'down', fill: true },
    target: { name: '停利參考', token: 'up', fill: true },
    support: { name: '支撐', token: 'ink-2' },
    resistance: { name: '壓力', token: 'ink-2' }
  };

  const priced = v => typeof v === 'number' && Number.isFinite(v);
  const pctText = v => (v > 0 ? '+' : v < 0 ? '−' : '') + (Math.abs(v) * 100).toFixed(1) + '%';

  function labelOf(line, width) {
    const pct = line.pct !== null && width >= NARROW ? '（' + pctText(line.pct) + '）' : '';
    return LOOKS[line.key].name + ' ' + fmt(line.value, 2) + pct;
  }

  const roomFor = (lines, width, measure) => Math.ceil(Math.max(...lines.map(line => measure(labelOf(line, width), LABEL_SIZE)))) + 2 * (LABEL_PAD + LABEL_EDGE);

  function linesOf(source, from, entry) {
    const share = v => (priced(v) && priced(entry) ? v / entry - 1 : null);
    return [
      { key: 'entry', value: entry, pct: null },
      { key: 'stop', value: source.stop, pct: priced(source.stop_pct) ? source.stop_pct : share(source.stop) },
      { key: 'target', value: source.target_ref, pct: priced(source.target_pct) ? source.target_pct : share(source.target_ref) }
    ].map(line => Object.assign(line, { from: from, latest: source.latest_factor }));
  }

  function planOf(data) {
    const signal = data.signal || null;
    const position = data.position || null;
    const day = data.signal_date;
    const trade = position ? linesOf(position, position.entry_date, position.entry_price)
      : signal && signal.listed ? linesOf(signal, day, signal.entry_ref) : [];
    const levels = signal ? ['support', 'resistance'].map(key => ({ key: key, value: signal[key], pct: null, from: signal[key + '_date'], latest: signal.latest_factor })) : [];
    const lines = trade.concat(levels).filter(line => priced(line.value) && line.from);
    if (!lines.length) return null;
    return {
      kind: position ? 'held' : trade.length ? 'listed' : 'levels',
      mark: position ? position.signal_date : trade.length ? day : null,
      bases: [position, signal].filter(Boolean).map(s => ({ date: s.base_date, factor: s.base_factor })),
      lines: lines
    };
  }

  function matches(plan, bars) {
    return plan.bases.every(base => {
      const bar = bars.find(b => b.date === base.date);
      return Boolean(bar) && Math.abs(bar.factor / base.factor - 1) < 1e-9;
    });
  }

  function stepsOf(line, bars, basis, anchor) {
    const steps = [];
    bars.forEach((bar, i) => {
      if (bar.date < line.from) return;
      const factor = basis === 'adjusted' ? anchor : bar.factor;
      if (steps.length && steps[steps.length - 1].factor === factor) return;
      steps.push({ i: i, date: bar.date, factor: factor, value: line.value * (line.latest / factor) });
    });
    return steps;
  }

  function spread(labels, height) {
    const sorted = labels.slice().sort((a, b) => a.y - b.y);
    const half = LABEL_STEP / 2;
    const down = sorted.reduce((out, l) => out.concat(Math.max(l.y, half, out.length ? out[out.length - 1] + LABEL_STEP : half)), []);
    const up = down.reduceRight((out, y) => [Math.min(y, out.length ? out[0] - LABEL_STEP : height - half)].concat(out), []);
    return sorted.map((l, n) => Object.assign({}, l, { y: up[n] }));
  }

  function markY(mark, labels, area) {
    const wide = text => area.measure(text, LABEL_SIZE) + 2 * LABEL_PAD;
    const side = area.x(mark.i) + wide(MARK) / 2;
    const beside = labels.filter(l => side > area.width - LABEL_EDGE - wide(l.text)).sort((a, b) => b.y - a.y);
    const start = Math.max(LABEL_STEP / 2, area.y(mark.high) - MARK_RISE);
    const y = beside.reduce((at, l) => (Math.abs(l.y - at) < LABEL_STEP ? l.y - LABEL_STEP : at), start);
    return y < LABEL_STEP / 2 ? null : y;
  }

  function figures(drawn, area) {
    const right = area.width;
    const left = (steps, n) => area.x(steps[n].i) - (n ? area.half : 0);
    const shown = drawn.lines.map(line => ({ line: line, steps: line.steps.filter((s, n) => left(line.steps, n) < right) })).filter(item => item.steps.length);
    const end = (steps, n) => (n + 1 < steps.length ? left(steps, n + 1) : right);
    const entry = shown.find(item => item.line.key === 'entry');
    const zones = shown.filter(item => LOOKS[item.line.key].fill && entry).flatMap(item => item.steps.map((s, n) => {
      const y = area.y(s.value), y0 = area.y(entry.steps[n].value);
      return { type: 'rect', ignoreEvent: true, attrs: { x: left(item.steps, n), y: Math.min(y, y0), width: end(item.steps, n) - left(item.steps, n), height: Math.abs(y - y0) }, styles: { style: 'fill', color: alpha(LOOKS[item.line.key].token, 0.1) } };
    }));
    const paths = shown.map(item => ({
      type: 'line', ignoreEvent: true,
      attrs: { coordinates: item.steps.flatMap((s, n) => [{ x: left(item.steps, n), y: area.y(s.value) }, { x: end(item.steps, n), y: area.y(s.value) }]) },
      styles: { style: 'dashed', color: color(LOOKS[item.line.key].token), size: 1.5, dashedValue: [5, 3] }
    }));
    const labels = spread(shown.map(item => {
      const last = item.steps[item.steps.length - 1];
      const newest = last === item.line.steps[item.line.steps.length - 1];
      return { y: area.y(last.value), token: LOOKS[item.line.key].token, text: newest ? labelOf(item.line, right) : LOOKS[item.line.key].name };
    }).filter(l => l.y >= 0 && l.y <= area.height), area.height);
    const text = (x, y, value, token, align) => ({
      type: 'text', ignoreEvent: true, attrs: { x: x, y: y, text: value, align: align, baseline: 'middle' },
      styles: { color: color(token), size: LABEL_SIZE, backgroundColor: alpha('bg', 0.85), borderColor: CLEAR, borderRadius: 2, paddingLeft: LABEL_PAD, paddingRight: LABEL_PAD, paddingTop: 1, paddingBottom: 1 }
    });
    const risen = drawn.mark ? markY(drawn.mark, labels, area) : null;
    const mark = risen === null ? [] : [text(area.x(drawn.mark.i), risen, MARK, 'model', 'center')];
    return zones.concat(paths, labels.map(l => text(right - LABEL_EDGE, l.y, l.text, l.token, 'right')), mark);
  }

  let registered = false;
  function register(lib) {
    if (registered) return;
    registered = true;
    lib.registerOverlay({
      name: 'twpPlan',
      totalStep: 2,
      needDefaultPointFigure: false,
      createPointFigures: ({ chart, overlay, bounding, xAxis, yAxis }) => (!xAxis || !yAxis ? [] : figures(overlay.extendData, {
        width: bounding.width, height: bounding.height, half: chart.getBarSpace().bar / 2, measure: lib.utils.calcTextWidth,
        x: i => xAxis.convertToPixel(i), y: v => yAxis.convertToPixel(v)
      }))
    });
    const hidden = () => ({ style: 'solid', color: CLEAR, size: 0 });
    lib.registerIndicator({ name: 'TWP_PLANRANGE', figures: [{ key: 'hi', type: 'line', styles: hidden }, { key: 'lo', type: 'line', styles: hidden }], calc: list => list.map(() => ({})) });
  }

  const toggleHtml = () => '<label><input type="checkbox" data-plan="show" checked> 進出場標示</label>';
  const noteHtml = () => '<p class="note" id="tech-plan-note" role="status" hidden></p>';

  const WORDS = {
    held: (data) => '持有中（折扣加滑價那本帳），' + data.position.entry_date + ' 進場。',
    listed: (data) => data.signal_date + ' 的候選，進場、停損、停利參考用當天收盤估的，成交後改用實際進場價。',
    levels: (data) => '不在 ' + data.signal_date + ' 的候選名單，折扣加滑價那本帳也沒有持有，只畫支撐與壓力。'
  };
  const LATE = { failed: '清單這次沒有產生', running: '今天的清單還在跑', stale: '清單已經過期' };

  function wordsFor(data, plan) {
    const late = LATE[data.state] && data.signal_date ? LATE[data.state] + '，這是 ' + data.signal_date + ' 那一份。' : '';
    if (plan) return late + WORDS[plan.kind](data) + (plan.kind === 'levels' ? '' : '停利參考只畫線，不會自動賣。') + '研究紀錄，不是投資建議。';
    const last = (data.trades || [])[0];
    return late + '目前沒有進出場標示。' + (last ? '最近一筆在 ' + last.exit_date + ' 已出場。' : '');
  }

  function controller(o) {
    const { chart, pane } = o;
    const state = { on: true, data: null, plan: null, fits: true, error: '', loading: false, drawn: null };
    let alive = true;
    let gap = 0;

    const ready = () => state.on && Boolean(state.plan) && state.fits;
    const width = () => (chart.getSize('candle_pane', 'main') || { width: 0 }).width;
    const dayGap = () => (ready() ? Math.min(roomFor(state.plan.lines, width(), o.measure), o.limit()) : 0);

    function settle() {
      if (!alive) return;
      const bars = chart.getDataList().length;
      const wanted = o.period() === 'day' ? dayGap() : 0;
      if (!bars || !width() || wanted === gap || chart.getVisibleRange().to < bars) return;
      gap = wanted;
      o.fitGap();
    }

    function takeGap() {
      gap = dayGap();
      return gap;
    }

    function noteText() {
      if (!state.on) return '';
      if (state.error) return '進出場標示載入失敗：' + state.error + '關掉再打開可以重試。';
      if (!state.data) return '';
      if (!state.plan) return wordsFor(state.data, null);
      if (o.period() !== 'day') return '進出場標示只在日 K 顯示。';
      return state.fits ? wordsFor(state.data, state.plan) : '進出場價位和圖上的 K 棒對不上，這次不畫，請重新整理頁面。';
    }

    function drawnOf(bars) {
      const lines = state.plan.lines.map(line => Object.assign({}, line, { steps: stepsOf(line, bars, o.basis(), o.anchor()) })).filter(line => line.steps.length);
      const at = bars.findIndex(bar => bar.date === state.plan.mark);
      return { lines: lines, mark: at < 0 ? null : { i: at, date: bars[at].date, high: bars[at].high } };
    }

    function rangeRows(rows, drawn) {
      const bars = rows.map(() => ({}));
      (drawn ? drawn.lines : []).forEach(line => line.steps.forEach((s, n) => {
        const stop = n + 1 < line.steps.length ? line.steps[n + 1].i : rows.length;
        for (let i = s.i; i < stop; i += 1) {
          const seen = bars[i];
          bars[i] = { hi: Math.max(s.value, 'hi' in seen ? seen.hi : s.value), lo: Math.min(s.value, 'lo' in seen ? seen.lo : s.value) };
        }
      }));
      return bars;
    }

    function setRange(drawn) {
      const exists = chart.getIndicators({ id: RANGE_ID }).length > 0;
      if (!drawn) { if (exists) chart.removeIndicator({ id: RANGE_ID }); return; }
      const create = { name: 'TWP_PLANRANGE', id: RANGE_ID, paneId: 'candle_pane', calc: rows => rangeRows(rows, drawn) };
      if (exists) chart.overrideIndicator(create);
      else chart.createIndicator(create, true);
    }

    function draw() {
      if (!alive) return;
      const bars = chart.getDataList();
      const day = o.period() === 'day' && bars.length > 0;
      if (day && state.plan) state.fits = matches(state.plan, bars);
      state.drawn = day && ready() ? drawnOf(bars) : null;
      chart.removeOverlay({ groupId: GROUP });
      setRange(state.drawn);
      settle();
      if (state.drawn) chart.createOverlay({ name: 'twpPlan', groupId: GROUP, lock: true, points: [{ timestamp: bars[bars.length - 1].timestamp, value: bars[bars.length - 1].close }], extendData: state.drawn });
      const note = pane.querySelector('#tech-plan-note');
      note.textContent = noteText();
      note.hidden = !note.textContent;
      o.publish();
    }

    async function load() {
      if (state.loading || state.data) return;
      state.loading = true;
      state.error = '';
      try {
        const result = await o.api.get('stocks/' + encodeURIComponent(o.code) + '/technical');
        state.plan = planOf(result.data);
        state.data = result.data;
      } catch (err) {
        state.error = err && err.message ? err.message : '發生錯誤。';
      }
      state.loading = false;
      draw();
    }

    pane.addEventListener('change', e => {
      if (e.target.dataset.plan !== 'show') return;
      state.on = e.target.checked;
      draw();
      if (state.on) load();
    });

    return {
      start: load,
      bars: draw,
      takeGap: takeGap,
      resized: settle,
      destroy: () => { alive = false; },
      dataset: () => ({
        planKind: state.drawn ? state.plan.kind : '',
        planMark: state.drawn && state.drawn.mark ? state.drawn.mark.date : '',
        planSteps: state.drawn ? state.drawn.lines.map(l => l.key + ':' + l.steps.map(s => s.date + '=' + Math.round(s.value * 1e4) / 1e4).join(',')).join(' ') : ''
      })
    };
  }

  global.TwpPlan = { planOf: planOf, stepsOf: stepsOf, matches: matches, figures: figures, register: register, toggleHtml: toggleHtml, noteHtml: noteHtml, controller: controller };
})(window);
