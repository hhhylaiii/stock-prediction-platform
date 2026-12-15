(function (global) {
  'use strict';

  const { LINE_TOKENS, PALETTE_TOKENS, SUB_HEIGHT, SEPARATOR, palette, lineStyle, color, alpha, cssColor, esc, fmt } = global.TwpChartTheme;
  const { isoOf } = global.TwpChartData;
  const CHIPS = global.TwpChips;

  const IND_KEY = 'twp-chart-ind';
  const PARAM_MAX = 250;
  const INDICATORS = [
    { name: 'MA', label: '均線 MA', main: true, params: [5, 10, 20, 60], on: true },
    { name: 'EMA', label: '指數均線 EMA', main: true, params: [12, 26], on: false },
    { name: 'BOLL', label: '布林通道 BOLL', main: true, params: [20, 2], on: false },
    { name: 'VOL', label: '成交量 VOL', main: false, params: [5, 20], on: true },
    { name: 'MACD', label: 'MACD', main: false, params: [12, 26, 9], on: false },
    { name: 'KDJ', label: 'KD', main: false, params: [9, 3, 3], on: false },
    { name: 'RSI', label: 'RSI', main: false, params: [6, 12], on: false }
  ];
  const KD_FIGURES = [{ key: 'k', title: 'K: ', type: 'line' }, { key: 'd', title: 'D: ', type: 'line' }];
  const KDJ_FIGURES = KD_FIGURES.concat([{ key: 'j', title: 'J: ', type: 'line' }]);
  const validParam = (name, i, v) => typeof v === 'number' && (name === 'BOLL' && i === 1 ? v >= 0.5 && v <= 5 : Number.isInteger(v) && v >= 1 && v <= PARAM_MAX);

  const EVENT_GROUP = 'twp-events';
  const EVENT_OVERLAY = 'twpEvent';

  function defaultInd() {
    const ind = { on: {}, params: {}, j: false, chips: {}, events: {} };
    INDICATORS.forEach(d => { ind.on[d.name] = d.on; ind.params[d.name] = d.params.slice(); });
    CHIPS.PANES.forEach(p => { ind.chips[p.key] = false; });
    CHIPS.EVENTS.forEach(e => { ind.events[e.key] = e.on; });
    return ind;
  }

  function loadInd(text) {
    const ind = defaultInd();
    let saved = null;
    try { saved = JSON.parse(text || 'null'); } catch (e) { saved = null; }
    if (!saved || typeof saved !== 'object') return ind;
    INDICATORS.forEach(d => {
      if (saved.on && typeof saved.on[d.name] === 'boolean') ind.on[d.name] = saved.on[d.name];
      const p = saved.params && saved.params[d.name];
      if (Array.isArray(p) && p.length === d.params.length && p.every((v, i) => validParam(d.name, i, v))) ind.params[d.name] = p.slice();
    });
    if (typeof saved.j === 'boolean') ind.j = saved.j;
    const chips = saved.chips || {};
    CHIPS.PANES.filter(p => chips[p.key] === true).slice(0, CHIPS.MAX_PANES).forEach(p => { ind.chips[p.key] = true; });
    CHIPS.EVENTS.forEach(e => { if (saved.events && typeof saved.events[e.key] === 'boolean') ind.events[e.key] = saved.events[e.key]; });
    return ind;
  }

  function chipText(unit, value) {
    if (typeof value !== 'number' || !isFinite(value)) return '—';
    if (unit === 'lot') return fmt(Math.round(value) || 0, 0) + ' 張';
    return fmt(value, 2) + (unit === 'pct' ? '%' : '');
  }

  function eventTag(event) {
    if (event.kind === 'ex_dividend') return event.cash_dividend && !event.stock_dividend ? '息' : '權';
    if (event.kind === 'disposition') return '處';
    return CHIPS.eventGroup(event.kind).tag;
  }

  let registered = false;
  function registerChips(lib) {
    if (registered) return;
    registered = true;
    const signed = key => ({ data }) => {
      const v = data.current ? data.current[key] : undefined;
      const fill = v > 0 ? alpha('up', 0.7) : v < 0 ? alpha('down', 0.7) : color('ink-2');
      return { style: 'fill', color: fill, borderColor: fill };
    };
    CHIPS.PANES.forEach(p => lib.registerIndicator({
      name: 'TWP_' + p.key,
      shortName: p.label,
      precision: p.unit === 'lot' ? 0 : 2,
      figures: p.figures.map(([key, label, type]) => type === 'bar'
        ? { key: key, title: label + ': ', type: 'bar', baseValue: 0, styles: p.key === 'daytrade' ? () => ({ style: 'fill', color: color('ink-4'), borderColor: color('ink-4') }) : signed(key) }
        : { key: key, title: label + ': ', type: 'line' }),
      calc: list => list.map(() => ({}))
    }));
    lib.registerOverlay({
      name: EVENT_OVERLAY,
      totalStep: 2,
      needDefaultPointFigure: false,
      needDefaultXAxisFigure: false,
      needDefaultYAxisFigure: false,
      createPointFigures: ({ overlay, coordinates }) => [{
        type: 'text',
        ignoreEvent: true,
        attrs: { x: coordinates[0].x, y: coordinates[0].y - 6, text: String(overlay.extendData || ''), align: 'center', baseline: 'bottom' },
        styles: { color: color('on-accent'), size: 11, backgroundColor: color('draw'), borderColor: color('draw'), borderRadius: 2, paddingLeft: 3, paddingRight: 3, paddingTop: 1, paddingBottom: 1 }
      }]
    });
  }

  function legendParts(name, params, r, j) {
    const v = (x, d) => typeof x === 'number' && isFinite(x) ? fmt(x, d) : '—';
    const each = (prefix, key, d) => params.map((p, i) => [prefix + p, v(r[key + (i + 1)], d)]);
    if (name === 'MA') return each('MA', 'ma', 2);
    if (name === 'EMA') return each('EMA', 'ema', 2);
    if (name === 'VOL') return each('均量', 'ma', 0);
    if (name === 'RSI') return each('RSI', 'rsi', 2);
    if (name === 'BOLL') return [['上軌', v(r.up, 2)], ['中軌', v(r.mid, 2)], ['下軌', v(r.dn, 2)]];
    if (name === 'MACD') return [['DIF', v(r.dif, 3)], ['MACD', v(r.dea, 3)], ['柱×2', v(r.macd, 3)]];
    return [['K', v(r.k, 2)], ['D', v(r.d, 2)]].concat(j ? [['J', v(r.j, 2)]] : []);
  }

  const paramInput = (d, value, i) => '<input type="number" inputmode="decimal" data-param="' + d.name + '" data-i="' + i + '" value="' + value + '"' +
    (d.name === 'BOLL' && i === 1 ? ' min="0.5" max="5" step="0.1"' : ' min="1" max="' + PARAM_MAX + '" step="1"') + ' aria-label="' + d.label + ' 參數 ' + (i + 1) + '">';
  const indRowHtml = (d, ind) => '<div class="tech-ind-row"><label><input type="checkbox" data-ind="' + d.name + '"' + (ind.on[d.name] ? ' checked' : '') + '> ' + d.label + '</label>' +
    '<span class="tech-ind-params">' + ind.params[d.name].map((value, i) => paramInput(d, value, i)).join('') + '</span>' +
    (d.name === 'KDJ' ? '<label><input type="checkbox" id="tech-kd-j"' + (ind.j ? ' checked' : '') + '> 顯示 J</label>' : '') + '</div>';
  const checkHtml = (attr, key, label, on) => '<label><input type="checkbox" data-' + attr + '="' + key + '"' + (on ? ' checked' : '') + '> ' + label + '</label>';
  const chipPanelHtml = ind => '<div class="tech-ind-row tech-ind-group"><span>籌碼副圖（最多 ' + CHIPS.MAX_PANES + ' 個）</span>' +
    CHIPS.PANES.map(p => checkHtml('chip', p.key, p.label, ind.chips[p.key])).join('') + '</div>' +
    '<div class="tech-ind-row tech-ind-group"><span>事件標記</span>' + CHIPS.EVENTS.map(e => checkHtml('event', e.key, e.label, ind.events[e.key])).join('') + '</div>';
  const indPanelHtml = ind => '<details class="tech-ind" id="tech-ind"><summary>指標設定</summary>' + INDICATORS.map(d => indRowHtml(d, ind)).join('') +
    chipPanelHtml(ind) + '<button type="button" class="ghost" id="tech-ind-reset">恢復預設</button></details>';

  function controller(ctx) {
    const { chart, pane, host, code } = ctx;
    let ind = ctx.ind;
    const store = { chips: new Map(), holders: new Map(), events: new Map(), from: null, to: null, queue: Promise.resolve() };
    const rows = () => ctx.rows();

    function legendHtml(i) {
      return INDICATORS.filter(d => ind.on[d.name]).map(d => {
        const found = chart.getIndicators({ id: 'ind-' + d.name })[0];
        const row = found && found.result && found.result[i] ? found.result[i] : {};
        const parts = legendParts(d.name, ind.params[d.name], row, ind.j);
        const colors = (PALETTE_TOKENS[d.name] || LINE_TOKENS).map(cssColor);
        return '<span data-legend="' + d.name + '"><i>' + esc(d.label) + '</i>' + parts.map(([key, value], n) =>
          '<span data-key="' + esc(key) + '">' + esc(key) + ' <b style="color:' + colors[n % colors.length] + '">' + value + '</b></span>').join('') + '</span>';
      }).join('');
    }

    function firstRowFrom(day) {
      const list = rows();
      let low = 0, high = list.length;
      while (low < high) {
        const mid = (low + high) >> 1;
        if (list[mid].date < day) low = mid + 1; else high = mid;
      }
      return low;
    }

    function daysOf(bar) {
      if (ctx.period() === 'day' || bar.last === bar.date) return [bar.date];
      const list = rows();
      const days = [];
      for (let i = firstRowFrom(bar.date); i < list.length && list[i].date <= bar.last; i += 1) days.push(list[i].date);
      return days;
    }

    const holderWeeks = () => [...store.holders.values()].sort((a, b) => (a.data_date < b.data_date ? -1 : 1));
    const chipStore = () => ({ chips: store.chips, holders: holderWeeks() });

    function chipLegendHtml(i) {
      return CHIPS.PANES.filter(p => ind.chips[p.key]).map(p => {
        const found = chart.getIndicators({ id: 'chip-' + p.key })[0];
        const values = found && found.result && found.result[i] ? found.result[i] : {};
        const week = values.week ? '<span class="faint">集保 ' + esc(values.week.data_date) + '，' + esc(values.week.publish_date) + ' 公布</span>' : '';
        let line = 0;
        const colorOf = type => cssColor(type === 'bar' ? 'ink-2' : LINE_TOKENS[(line++) % LINE_TOKENS.length]);
        return '<span data-legend="chip-' + p.key + '"><i>' + esc(p.label) + '</i>' + p.figures.map(([key, label, type]) =>
          '<span data-key="' + esc(label) + '">' + esc(label) + ' <b style="color:' + colorOf(type) + '">' + chipText(p.unit, values[key]) + '</b></span>').join('') + week + '</span>';
      }).join('');
    }

    function eventsAt(list, i) {
      const bar = list[i];
      const after = i > 0 ? list[i - 1].last : '';
      return [...store.events.values()].filter(event => {
        const group = CHIPS.eventGroup(event.kind);
        return group && ind.events[group.key] && event.date > after && event.date <= bar.last && (i > 0 || event.date >= bar.date);
      });
    }

    const eventsHtml = (list, i) => eventsAt(list, i).map(event => '<span class="tech-ev" data-event-kind="' + esc(event.kind) + '">' + esc(CHIPS.eventText(event)) + '</span>').join('');

    function applyChip(p) {
      const id = 'chip-' + p.key;
      const exists = chart.getIndicators({ id: id }).length > 0;
      if (!ind.chips[p.key]) { if (exists) chart.removeIndicator({ id: id }); return; }
      const paneId = 'tech-chip-' + p.key;
      const source = chipStore();
      const create = { name: 'TWP_' + p.key, id: id, paneId: paneId, calc: list => list.map(bar => CHIPS.paneValues(p, daysOf(bar), source)) };
      if (exists) { chart.overrideIndicator(create); return; }
      chart.createIndicator(create, false);
      chart.setPaneOptions({ id: paneId, height: SUB_HEIGHT, minHeight: SUB_HEIGHT });
    }

    function drawEvents() {
      chart.removeOverlay({ groupId: EVENT_GROUP });
      const list = chart.getDataList();
      const shown = [...store.events.values()].filter(event => {
        const group = CHIPS.eventGroup(event.kind);
        return group && ind.events[group.key];
      }).sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
      let next = 0;
      list.forEach((bar, i) => {
        const tags = new Set();
        while (next < shown.length && shown[next].date <= bar.last) {
          if (i > 0 || shown[next].date >= bar.date) tags.add(eventTag(shown[next]));
          next += 1;
        }
        if (!tags.size) return;
        chart.createOverlay({ name: EVENT_OVERLAY, groupId: EVENT_GROUP, lock: true, points: [{ timestamp: bar.timestamp, value: bar.high }], extendData: [...tags].join('') });
      });
    }

    const chipNote = text => {
      const note = pane.querySelector('#tech-chip-note');
      note.textContent = text;
      note.hidden = !text;
    };

    async function fetchChips(from, to) {
      const path = kind => 'stocks/' + encodeURIComponent(code) + '/' + kind;
      for (const [start, end] of CHIPS.chunks(from, to)) {
        const [chips, holders, events] = await Promise.allSettled([
          global.TwpApi.get(path('chips'), { start: start, end: end }),
          global.TwpApi.get(path('holders'), { start: CHIPS.leadOf(start), end: end }),
          global.TwpApi.get(path('events'), { start: start, end: end })
        ]);
        if (chips.status === 'fulfilled') chips.value.data.forEach(row => store.chips.set(row.date, row));
        if (holders.status === 'fulfilled') holders.value.data.forEach(week => store.holders.set(week.data_date, week));
        if (events.status === 'fulfilled') events.value.data.forEach(event => store.events.set([event.date, event.kind, event.period || ''].join('|'), event));
        const failed = [chips, holders, events].find(result => result.status === 'rejected');
        if (failed) throw failed.reason;
      }
    }

    function ensureChips() {
      const wanted = CHIPS.PANES.some(p => ind.chips[p.key]) || CHIPS.EVENTS.some(e => ind.events[e.key]);
      if (!wanted || !rows().length) return store.queue;
      store.queue = store.queue.then(async () => {
        const list = rows();
        if (ctx.disposed() || !list.length) return;
        const need = [list[0].date, list[list.length - 1].date];
        const gaps = store.from === null ? [need] : [[need[0], store.from], [store.to, need[1]]].filter(([a, b]) => a < b);
        if (!gaps.length) return;
        try {
          for (const [from, to] of gaps) await fetchChips(from, to);
        } catch (err) {
          if (ctx.disposed()) return;
          chipNote('籌碼與事件資料載入失敗：' + (err && err.message ? err.message : '發生錯誤。') + '切換週期或範圍可以重試。');
          CHIPS.PANES.forEach(applyChip);
          drawEvents();
          ctx.publish();
          ctx.refresh();
          return;
        }
        if (ctx.disposed()) return;
        store.from = store.from === null || need[0] < store.from ? need[0] : store.from;
        store.to = store.to === null || need[1] > store.to ? need[1] : store.to;
        chipNote('');
        CHIPS.PANES.forEach(applyChip);
        drawEvents();
        ctx.publish();
        ctx.refresh();
      });
      return store.queue;
    }

    function applyIndicator(d) {
      const id = 'ind-' + d.name;
      const exists = chart.getIndicators({ id: id }).length > 0;
      if (!ind.on[d.name]) { if (exists) chart.removeIndicator({ id: id }); return; }
      const paneId = d.main ? 'candle_pane' : 'tech-' + d.name.toLowerCase();
      const create = { name: d.name, id: id, paneId: paneId, calcParams: ind.params[d.name].slice() };
      if (d.name === 'KDJ') create.figures = ind.j ? KDJ_FIGURES : KD_FIGURES;
      if (PALETTE_TOKENS[d.name]) create.styles = { lines: palette(d.name).map(lineStyle) };
      if (exists) { chart.overrideIndicator(create); return; }
      chart.createIndicator(create, d.main);
      if (!d.main) chart.setPaneOptions({ id: paneId, height: SUB_HEIGHT, minHeight: SUB_HEIGHT });
    }

    function fitPanes() {
      const subs = INDICATORS.filter(d => !d.main && ind.on[d.name]).length + CHIPS.PANES.filter(p => ind.chips[p.key]).length;
      host.style.setProperty('--panes-extra', subs * (SUB_HEIGHT + SEPARATOR) + 'px');
      chart.resize();
    }

    function saveInd() {
      try { global.localStorage.setItem(IND_KEY, JSON.stringify(ind)); } catch (e) { return; }
    }

    function applyAll() {
      INDICATORS.forEach(applyIndicator);
      CHIPS.PANES.forEach(applyChip);
      fitPanes();
    }

    function restyle() {
      INDICATORS.filter(d => ind.on[d.name] && PALETTE_TOKENS[d.name]).forEach(applyIndicator);
    }

    function resetAll() {
      ind = defaultInd();
      saveInd();
      pane.querySelector('#tech-ind').outerHTML = indPanelHtml(ind);
      pane.querySelector('#tech-ind').open = true;
      INDICATORS.forEach(applyIndicator);
      CHIPS.PANES.forEach(applyChip);
      chipNote('');
      drawEvents();
      ensureChips();
      fitPanes();
      ctx.publish();
      ctx.refresh();
    }

    function changed(t) {
      if (t.dataset.chip) {
        const p = CHIPS.PANES.find(item => item.key === t.dataset.chip);
        if (t.checked && CHIPS.PANES.filter(item => ind.chips[item.key]).length >= CHIPS.MAX_PANES) {
          t.checked = false;
          chipNote('籌碼副圖最多同時開 ' + CHIPS.MAX_PANES + ' 個，請先關掉一個。');
          return;
        }
        ind.chips[p.key] = t.checked;
        chipNote('');
        saveInd();
        applyChip(p);
        fitPanes();
        ensureChips();
        ctx.publish();
        ctx.refresh();
        return;
      }
      if (t.dataset.event) {
        ind.events[t.dataset.event] = t.checked;
        saveInd();
        drawEvents();
        ensureChips();
        ctx.publish();
        ctx.refresh();
        return;
      }
      const name = t.dataset.ind || t.dataset.param || (t.id === 'tech-kd-j' ? 'KDJ' : '');
      const d = INDICATORS.find(item => item.name === name);
      if (!d) return;
      if (t.dataset.ind) ind.on[name] = t.checked;
      else if (t.id === 'tech-kd-j') ind.j = t.checked;
      else {
        const i = Number(t.dataset.i), v = Number(t.value);
        if (t.value === '' || !validParam(name, i, v)) { t.value = String(ind.params[name][i]); return; }
        ind.params[name][i] = v;
      }
      saveInd();
      applyIndicator(d);
      fitPanes();
      ctx.publish();
      ctx.refresh();
    }

    function dataset() {
      const kd = chart.getIndicators({ id: 'ind-KDJ' })[0];
      const marks = chart.getOverlays({ groupId: EVENT_GROUP });
      return {
        indicators: chart.getIndicators().filter(i => i.id.indexOf('fc-') !== 0).map(i => i.name + ':' + i.calcParams.join('/')).sort().join(','),
        kdLines: kd ? String(kd.figures.length) : '',
        chipPanes: chart.getIndicators().filter(i => i.id.indexOf('chip-') === 0).map(i => i.id.slice(5)).sort().join(','),
        eventMarks: String(marks.length),
        eventTags: marks.map(mark => mark.extendData).join(','),
        eventDates: marks.map(mark => isoOf(mark.points[0].timestamp)).join(','),
        chipsFrom: store.from || '',
        paletteColors: chart.getIndicators().filter(i => PALETTE_TOKENS[i.name] && i.styles && i.styles.lines).map(i => i.name + ':' + i.styles.lines.map(l => l.color).join('/')).sort().join(',')
      };
    }

    return {
      legendHtml: legendHtml,
      chipLegendHtml: chipLegendHtml,
      eventsHtml: eventsHtml,
      drawEvents: drawEvents,
      ensureChips: ensureChips,
      applyAll: applyAll,
      restyle: restyle,
      resetAll: resetAll,
      changed: changed,
      dataset: dataset
    };
  }

  global.TwpChartInd = {
    IND_KEY: IND_KEY,
    loadInd: loadInd,
    registerChips: registerChips,
    panelHtml: indPanelHtml,
    controller: controller
  };
})(window);
