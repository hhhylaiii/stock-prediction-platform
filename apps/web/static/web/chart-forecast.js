(function (global) {
  'use strict';

  const HORIZONS = [5, 20];
  const COMPARES = [['', '不比較'], ['TAIEX', '加權指數'], ['TPEX', '櫃買指數'], ['stock', '其他個股']];
  const STOCK_CODE = /^[0-9A-Za-z]{1,10}$/;
  const BARS_PAGE = 1000;

  function fanOf(entry) {
    const p = entry && entry.prediction;
    if (!p || p.ret_pred === null || p.close === null) return null;
    const band = entry.horizon === 20 && p.interval ? { low: p.interval.ret_low, high: p.interval.ret_high } : null;
    return { h: entry.horizon, day: entry.date, date: p.close_date, ret: p.ret_pred, band: band };
  }

  function fanPoints(fan, anchor, base) {
    const steps = [...Array(fan.h + 1).keys()];
    const at = (t, q) => {
      const share = t / fan.h;
      return { i: anchor + t, v: base * (1 + fan.ret * share + (q - fan.ret) * Math.sqrt(share)) };
    };
    return {
      median: steps.map(t => at(t, fan.ret)),
      top: fan.band ? steps.map(t => at(t, fan.band.high)) : [],
      bottom: fan.band ? steps.map(t => at(t, fan.band.low)) : []
    };
  }

  function fanRange(fan, base) {
    const points = fanPoints(fan, 0, base);
    const values = [...points.median, ...points.top, ...points.bottom].map(p => p.v);
    return { hi: Math.max(...values), lo: Math.min(...values) };
  }

  function alignCloses(bars, series) {
    const out = [];
    let at = 0;
    let last = null;
    const end = series.length ? series[series.length - 1].date : '';
    bars.forEach(bar => {
      while (at < series.length && series[at].date <= bar.last) { last = series[at].close; at += 1; }
      out.push(bar.date > end ? null : last);
    });
    return out;
  }

  function scaled(values, closes, from) {
    let ref = -1;
    for (let i = Math.max(0, from); i < values.length; i += 1) {
      if (values[i] !== null && closes[i] !== null) { ref = i; break; }
    }
    if (ref < 0) return values.map(() => null);
    return values.map(v => (v === null ? null : closes[ref] * v / values[ref]));
  }

  function fanFigures(fan, base, origin, barSpace, toY) {
    const points = fanPoints(fan, 0, base);
    const xy = p => ({ x: origin.x + p.i * barSpace, y: toY(p.v) });
    const band = points.top.length ? [{ type: 'polygon', ignoreEvent: true, attrs: { coordinates: points.top.map(xy).concat(points.bottom.map(xy).reverse()) }, styles: { style: 'fill', color: global.TwpPrefs.alpha('model', 0.16) } }] : [];
    return band.concat([{ type: 'line', ignoreEvent: true, attrs: { coordinates: points.median.map(xy) }, styles: { style: 'dashed', color: global.TwpPrefs.color('model'), size: 1.5, dashedValue: [4, 3] } }]);
  }

  const pastFigures = at => [{
    type: 'text', ignoreEvent: true,
    attrs: { x: at.x, y: at.y + 6, text: '預', align: 'center', baseline: 'top' },
    styles: { color: global.TwpPrefs.color('on-accent'), size: 11, backgroundColor: global.TwpPrefs.color('model'), borderColor: global.TwpPrefs.color('model'), borderRadius: 2, paddingLeft: 3, paddingRight: 3, paddingTop: 1, paddingBottom: 1 }
  }];

  const pct = v => (v > 0 ? '+' : '') + (v * 100).toFixed(2) + '%';
  const historyText = (row, h) => h + ' 日預測 ' + pct(row.ret_pred) + '，實際 ' + pct(row.actual);

  function pastAt(rows, bar, prevLast) {
    return rows.filter(row => row.date <= bar.last && (prevLast === null ? row.date >= bar.date : row.date > prevLast));
  }

  const barHtml = extra => '<div class="tech-bar tech-fc-bar" id="tech-fc-bar">' +
    '<div class="seg" id="tech-fc-h" role="group" aria-label="預測天期">' + HORIZONS.map(h => '<button type="button" data-fc-h="' + h + '" aria-pressed="false" disabled>' + h + ' 日</button>').join('') + '</div>' +
    '<label><input type="checkbox" data-fc="fan" checked> 預測扇形</label>' +
    '<label><input type="checkbox" data-fc="past"> 過去預測</label>' + (extra || '') +
    '<select id="tech-compare" aria-label="比較">' + COMPARES.map(([key, text]) => '<option value="' + key + '">' + text + '</option>').join('') + '</select>' +
    '<input type="text" id="tech-compare-code" maxlength="10" placeholder="股票代號" aria-label="比較的股票代號" hidden>' +
    '<button type="button" class="ghost" data-fc-act="shot">截圖</button>' +
    '<button type="button" class="ghost" data-fc-act="full" aria-pressed="false">全螢幕</button></div>' +
    '<p class="note" id="tech-fc-note" role="status" hidden></p>';

  function controller(o) {
    const state = { entries: [], horizon: null, fan: true, past: false, rows: new Map(), compare: null, shown: false };
    const messages = { predictions: '', past: '', compare: '', full: '' };
    const failure = (what, err) => what + '載入失敗：' + (err && err.message ? err.message : '發生錯誤。');
    const q = selector => o.pane.querySelector(selector);
    let generation = 0;
    let alive = true;
    let extending = null;

    function paint() {
      const ready = new Set(state.entries.filter(entry => fanOf(entry)).map(entry => entry.horizon));
      o.pane.querySelectorAll('[data-fc-h]').forEach(b => {
        const h = Number(b.dataset.fcH);
        b.disabled = !ready.has(h);
        b.setAttribute('aria-pressed', String(h === state.horizon));
      });
      q('[data-fc-act="full"]').setAttribute('aria-pressed', String(global.document.fullscreenElement === o.pane));
      q('[data-fc-act="full"]').textContent = global.document.fullscreenElement === o.pane ? '離開全螢幕' : '全螢幕';
      const wanted = state.fan && state.horizon !== null;
      const c = state.compare;
      const firstShown = c ? o.firstShown() : null;
      const notes = [
        messages.predictions, messages.past, messages.compare, messages.full,
        c && c.kind !== 'stock' && o.basis() === 'adjusted' ? '指數不含股利，還原權息下本股含息，長期會多出約一個殖利率的差距。' : '',
        c && c.rows.length && firstShown && c.rows[0].date > firstShown ? c.name + ' 的資料從 ' + c.rows[0].date + ' 才有，比較線從那天的本股價位起算。' : '',
        wanted && !(o.period() === 'day' && o.basis() === 'adjusted') ? '預測扇形只在日 K、還原權息下顯示（預測是還原後的報酬）。' : '',
        wanted && o.period() === 'day' && o.basis() === 'adjusted' && !state.shown ? '最新的預測對不上圖上的 K 棒，這次不畫扇形。' : '',
        state.loaded && !ready.size && !messages.predictions ? '這檔目前沒有預測。' : ''
      ].filter(Boolean);
      const note = q('#tech-fc-note');
      note.textContent = notes.join(' ');
      note.hidden = !notes.length;
      o.publish();
    }

    function entry() {
      return state.entries.find(item => item.horizon === state.horizon) || null;
    }

    function dayFan() {
      const fan = state.fan && o.basis() === 'adjusted' ? fanOf(entry()) : null;
      return fan ? fan.h : 0;
    }

    function drawFan() {
      const fan = state.fan && o.period() === 'day' && o.basis() === 'adjusted' ? fanOf(entry()) : null;
      state.shown = o.fan(fan);
    }

    async function loadPast(h) {
      if (state.rows.has(h)) return;
      const result = await o.api.getAll('stocks/' + encodeURIComponent(o.code) + '/history', { horizon: h });
      state.rows.set(h, result.data);
    }

    async function drawPast() {
      const h = state.horizon;
      if (!state.past || h === null) { messages.past = ''; o.past([], h); return; }
      try {
        await loadPast(h);
      } catch (err) {
        if (!alive) return;
        messages.past = failure('過去預測', err);
        paint();
        return;
      }
      if (!alive) return;
      messages.past = '';
      if (h === state.horizon && state.past) o.past(state.rows.get(h), h);
      paint();
    }

    function render() {
      drawFan();
      drawPast();
      paint();
    }

    async function seriesOf(kind, code, from, to, oldest) {
      if (kind !== 'stock') {
        const out = [];
        for (const [start, end] of o.chunks(from, to)) {
          const result = await o.api.get('indices/' + kind + '/closes', { start: start, end: end });
          out.push(...result.data);
        }
        return out;
      }
      const rows = [];
      let before = oldest || null;
      for (;;) {
        const params = { limit: BARS_PAGE };
        if (before) params.before = before;
        const result = await o.api.get('stocks/' + encodeURIComponent(code) + '/bars', params);
        rows.push(...result.data);
        before = result.meta.next_before;
        if (!before || !result.data.length || result.data[result.data.length - 1].date <= from) break;
      }
      return rows.reverse();
    }

    function compareSeries() {
      const c = state.compare;
      if (!c) return null;
      if (c.kind !== 'stock') return c.rows;
      return c.rows.map(row => ({ date: row.date, close: o.basis() === 'adjusted' && row.adj_factor !== null ? row.close * row.adj_factor : row.close }));
    }

    async function pickCompare() {
      const kind = q('#tech-compare').value;
      const input = q('#tech-compare-code');
      input.hidden = kind !== 'stock';
      const code = input.value.trim().toUpperCase();
      const mine = ++generation;
      messages.compare = '';
      if (!kind || (kind === 'stock' && !code)) {
        state.compare = null;
        o.compare(null);
        paint();
        return;
      }
      if (kind === 'stock' && (!STOCK_CODE.test(code) || code === o.code.toUpperCase())) {
        messages.compare = '請輸入另一檔股票的代號。';
        paint();
        return;
      }
      const span = o.span();
      state.waiting = !span;
      if (!span) { messages.compare = 'K 棒載入後就會比較。'; paint(); return; }
      try {
        const rows = await seriesOf(kind, code, span[0], span[1]);
        if (!alive || mine !== generation) return;
        const name = kind === 'stock' ? code : COMPARES.find(([key]) => key === kind)[1];
        state.compare = { kind: kind, code: code, name: name, rows: rows, from: span[0] };
        o.compare({ name: name, series: compareSeries() });
      } catch (err) {
        if (!alive || mine !== generation) return;
        state.compare = null;
        o.compare(null);
        messages.compare = err && err.status === 404 ? '比較資料載入失敗：找不到 ' + (code || kind) + '。' : failure('比較資料', err);
      }
      paint();
    }

    async function extendCompare(span) {
      const c = state.compare;
      const mine = generation;
      const oldest = c.rows.length ? c.rows[0].date : c.from;
      try {
        const rows = c.kind === 'stock' ? await seriesOf('stock', c.code, span[0], null, oldest) : await seriesOf(c.kind, '', span[0], oldest);
        if (!alive || mine !== generation || state.compare !== c) return;
        c.rows = rows.filter(row => row.date < oldest).concat(c.rows);
        c.from = span[0];
        messages.compare = '';
        o.compare({ name: c.name, series: compareSeries() });
      } catch (err) {
        if (!alive || mine !== generation) return;
        c.failed = true;
        messages.compare = failure('比較資料', err) + '重新選一次比較可以重試。';
      }
      paint();
    }

    function maybeExtend() {
      const span = o.span();
      const c = state.compare;
      if (!alive || extending || !c || c.failed || !span || span[0] >= c.from) return;
      extending = extendCompare(span).finally(() => { extending = null; maybeExtend(); });
    }

    function snapshot() {
      const link = global.document.createElement('a');
      link.href = o.snapshot();
      link.download = 'twp-' + o.code + '-' + global.TwpChartData.isoOf(Date.now()) + '.png';
      link.click();
    }

    function fullscreen() {
      const doc = global.document;
      const done = () => { messages.full = ''; paint(); };
      const fail = () => { messages.full = '這個瀏覽器不能切換全螢幕。'; paint(); };
      const run = doc.fullscreenElement === o.pane ? doc.exitFullscreen && doc.exitFullscreen() : o.pane.requestFullscreen && o.pane.requestFullscreen();
      if (run && typeof run.then === 'function') run.then(done, fail);
      else if (!run) fail();
    }

    o.pane.addEventListener('click', e => {
      const b = e.target.closest('button');
      if (!b || !o.pane.contains(b)) return;
      if (b.dataset.fcH) { state.horizon = Number(b.dataset.fcH); render(); }
      else if (b.dataset.fcAct === 'shot') snapshot();
      else if (b.dataset.fcAct === 'full') fullscreen();
    });
    o.pane.addEventListener('change', e => {
      const t = e.target;
      if (t.dataset.fc === 'fan') { state.fan = t.checked; render(); }
      else if (t.dataset.fc === 'past') { state.past = t.checked; render(); }
      else if (t.id === 'tech-compare' || t.id === 'tech-compare-code') pickCompare();
    });
    const onFull = () => paint();
    global.document.addEventListener('fullscreenchange', onFull);

    return {
      start: async () => {
        try {
          const result = await o.api.get('stocks/' + encodeURIComponent(o.code) + '/predictions');
          state.entries = (result.data.horizons || []).map(item => Object.assign({}, item, { horizon: Number(item.horizon) }));
        } catch (err) {
          messages.predictions = failure('預測', err);
        }
        if (!alive) return;
        state.loaded = true;
        const ready = state.entries.filter(item => fanOf(item)).map(item => item.horizon);
        state.horizon = ready.includes(20) ? 20 : ready.length ? ready[0] : null;
        render();
      },
      render: render,
      paint: paint,
      bars: () => {
        drawFan();
        drawPast();
        if (state.waiting) { pickCompare(); return; }
        if (state.compare) o.compare({ name: state.compare.name, series: compareSeries() });
        maybeExtend();
        paint();
      },
      pastAt: (bar, prevLast) => (state.past && state.horizon !== null && state.rows.has(state.horizon) ? pastAt(state.rows.get(state.horizon), bar, prevLast).map(row => historyText(row, state.horizon)) : []),
      dayFan: dayFan,
      destroy: () => { alive = false; generation += 1; global.document.removeEventListener('fullscreenchange', onFull); },
      dataset: () => ({
        fcHorizon: state.horizon === null ? '' : String(state.horizon),
        fcFan: String(state.shown),
        compare: state.compare ? state.compare.name : '',
        compareFrom: state.compare ? state.compare.from : ''
      })
    };
  }

  global.TwpForecast = {
    fanOf: fanOf,
    fanPoints: fanPoints,
    fanRange: fanRange,
    fanFigures: fanFigures,
    pastFigures: pastFigures,
    alignCloses: alignCloses,
    scaled: scaled,
    pct: pct,
    historyText: historyText,
    pastAt: pastAt,
    barHtml: barHtml,
    controller: controller
  };
})(window);
