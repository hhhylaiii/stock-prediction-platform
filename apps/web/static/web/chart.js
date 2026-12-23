(function (global) {
  'use strict';

  const PAGE = 1000;
  const MIN_SPACE = 1;
  const MAX_SPACE = 50;
  const RIGHT_GAP = 16;
  const { PERIODS, KINDS, BASES, RANGES, CANDLE_TYPE, CLEAR, styles, areaFill, esc, segHtml, infoHtml } = global.TwpChartTheme;
  const { isoOf, series, rangeStart } = global.TwpChartData;
  const IND = global.TwpChartInd;
  const VIEW = global.TwpForecastView;
  const DRAW = global.TwpDraw;
  const FC = global.TwpForecast;
  const PLAN = global.TwpPlan;
  const DRAW_GROUP = 'twp-draw';

  let drawRegistered = false;
  function registerDraw(lib) {
    if (drawRegistered) return;
    drawRegistered = true;
    lib.registerOverlay({ name: 'twpRect', totalStep: 3, needDefaultPointFigure: true, createPointFigures: ({ coordinates }) => DRAW.rectFigures(coordinates) });
    lib.registerOverlay({
      name: 'twpMeasure',
      totalStep: 3,
      needDefaultPointFigure: true,
      createPointFigures: ({ chart, overlay, coordinates }) => DRAW.measureFigures(coordinates, overlay.points, chart.getBarSpace().bar)
    });
  }

  const paneHtml = ind => '<div class="tech-bar">' + segHtml('tech-period', '週期', PERIODS, 'period') + segHtml('tech-kind', '圖型', KINDS, 'kind') +
    segHtml('tech-basis', '價格基準', BASES, 'basis') + '<button type="button" class="ghost" id="tech-log" aria-pressed="false">對數座標</button></div>' +
    '<div class="tech-bar">' + segHtml('tech-range', '範圍', RANGES, 'range') + '<button type="button" class="ghost" id="tech-latest">回到最新</button></div>' +
    FC.barHtml(PLAN.toggleHtml()) + PLAN.noteHtml() + DRAW.barHtml() + IND.panelHtml(ind) + '<div class="tech-info" id="tech-info"></div><div class="tech-legend" id="tech-legend"></div><p class="note" id="tech-chip-note" role="status" hidden></p><p class="note" id="tech-status" role="status">載入中…</p>' +
    '<div class="tech-stage">' + DRAW.toolsHtml() + '<div class="tech-chart" id="tech-chart" data-state="loading"></div></div><p class="note" id="tech-basis-note"></p>';

  function mount(pane, code) {
    const lib = global.klinecharts;
    const savedInd = IND.loadInd(readStore(IND.IND_KEY));
    pane.innerHTML = paneHtml(savedInd);
    const host = pane.querySelector('#tech-chart');
    const legend = pane.querySelector('#tech-legend');
    const status = pane.querySelector('#tech-status');
    const info = pane.querySelector('#tech-info');
    const opts = { period: 'day', kind: 'candle', basis: 'raw', log: false, range: '' };
    const data = { rows: [], first: null, anchor: null, adjustedTo: null, next: undefined, pending: null };
    let generation = 0;
    let disposed = false;
    let hover;
    let planLimit = Infinity;

    const show = (text, isError) => { status.textContent = text; status.hidden = !text; status.setAttribute('role', isError ? 'alert' : 'status'); };
    if (!lib) {
      host.dataset.state = 'error';
      show('技術線圖的程式沒有載入，請重新整理頁面。', true);
      return { show: () => {}, destroy: () => {} };
    }

    const chart = lib.init(host, {
      timezone: 'Asia/Taipei',
      styles: styles(),
      layout: { barSpaceLimit: { min: MIN_SPACE, max: MAX_SPACE } },
      formatter: { formatDate: p => p.type === 'xAxis' ? lib.utils.formatDate(p.dateTimeFormat, p.timestamp, p.template) : isoOf(p.timestamp) }
    });
    applyKind();
    chart.setOffsetRightDistance(RIGHT_GAP);

    IND.registerChips(lib);
    registerDraw(lib);
    VIEW.registerForecast(lib);
    PLAN.register(lib);
    const axisName = () => (view.comparing() ? 'percentage' : opts.log ? 'logarithm' : 'normal');
    const applyAxis = () => chart.overrideYAxis({ paneId: 'candle_pane', name: axisName() });
    const view = VIEW.view({
      chart: chart,
      pane: pane,
      code: code,
      rightGap: RIGHT_GAP,
      planGap: () => plan.takeGap(),
      period: () => opts.period,
      basis: () => opts.basis,
      span: () => (data.rows.length ? [data.rows[0].date, data.rows[data.rows.length - 1].date] : null),
      publish: () => publish(),
      refresh: () => refresh(),
      applyAxis: () => applyAxis(),
      disposed: () => disposed
    });
    const fc = view.fc;
    const plan = PLAN.controller({
      chart: chart,
      pane: pane,
      code: code,
      api: global.TwpApi,
      period: () => opts.period,
      basis: () => opts.basis,
      anchor: () => data.anchor,
      measure: lib.utils.calcTextWidth,
      limit: () => (opts.range ? planLimit : Infinity),
      fitGap: () => {
        if (opts.range) fitBars((paneWidth() - chart.getOffsetRightDistance()) / chart.getBarSpace().bar);
        else chart.setOffsetRightDistance(view.gap());
      },
      publish: () => publish()
    });
    const pointsOf = overlay => overlay.points.map(p => ({ t: p.timestamp, v: p.value }));
    const modeOf = s => (s.magnet ? 'strong_magnet' : 'normal');
    const draw = DRAW.controller({
      pane: pane,
      code: code,
      lib: lib.version(),
      basis: () => opts.basis,
      adjustedTo: () => data.adjustedTo || '',
      read: readStore,
      write: (key, text) => global.localStorage.setItem(key, text),
      publish: () => publish(),
      render: (items, s) => {
        chart.removeOverlay({ groupId: DRAW_GROUP });
        items.forEach(item => chart.createOverlay({
          id: item.id, groupId: DRAW_GROUP, name: DRAW.toolOf(item.tool).overlay, lock: s.locked || opts.period !== 'day', visible: !s.hidden, mode: modeOf(s), extendData: item.text,
          points: item.points.map(p => ({ timestamp: p.t, value: p.v })),
          onPressedMoveEnd: e => draw.moved(item.id, pointsOf(e.overlay)),
          onRightClick: e => e.preventDefault(),
          onSelected: () => draw.select(item.id),
          onDeselected: () => draw.select('')
        }));
      },
      start: (tool, s, text) => {
        const id = chart.createOverlay({
          name: tool.overlay, groupId: DRAW_GROUP + '-new', mode: modeOf(s), extendData: text,
          onRightClick: e => e.preventDefault(),
          onDrawEnd: e => {
            const points = pointsOf(e.overlay);
            const onPrice = e.overlay.paneId === 'candle_pane';
            Promise.resolve().then(() => { chart.removeOverlay({ id: id }); draw.drawn(points, onPrice); });
          }
        });
        return () => chart.removeOverlay({ id: id });
      }
    });
    const inds = IND.controller({
      chart: chart,
      pane: pane,
      host: host,
      code: code,
      ind: savedInd,
      rows: () => data.rows,
      period: () => opts.period,
      publish: () => publish(),
      refresh: () => refresh(),
      disposed: () => disposed
    });
    const more = () => data.next !== null;
    const built = () => series(data.rows, { basis: opts.basis, anchor: data.anchor, period: opts.period, more: more() });

    function publish() {
      const list = chart.getDataList();
      const range = chart.getVisibleRange();
      const at = i => list[Math.min(list.length - 1, Math.max(0, i))];
      host.dataset.bars = String(list.length);
      host.dataset.period = opts.period;
      host.dataset.basis = opts.basis;
      host.dataset.kind = opts.kind;
      host.dataset.log = String(opts.log);
      const current = chart.getStyles();
      host.dataset.upColor = current.candle.bar.upColor;
      host.dataset.downColor = current.candle.bar.downColor;
      host.dataset.volumeColors = current.indicator.bars.map(b => b.upColor + ' ' + b.downColor).join('|');
      host.dataset.axisColor = current.xAxis.tickText.color;
      host.dataset.lineColors = current.indicator.lines.map(l => l.color).join(' ');
      host.dataset.drawColor = current.overlay.line.color;
      host.dataset.areaFill = [].concat(current.candle.area.backgroundColor).map(s => s.color || s).join(' ');
      host.dataset.candle = current.candle.type;
      host.dataset.axis = (chart.getYAxes({ paneId: 'candle_pane' })[0] || {}).name || '';
      host.dataset.firstClose = list.length ? String(Math.round(list[0].close * 1e4) / 1e4) : '';
      host.dataset.range = opts.range;
      host.dataset.first = list.length ? list[0].date : '';
      host.dataset.from = list.length ? at(range.from).date : '';
      host.dataset.shownFrom = list.length ? at(Math.max(range.from, range.realFrom)).date : '';
      host.dataset.to = list.length ? at(range.to - 1).last : '';
      Object.assign(host.dataset, inds.dataset(), draw.dataset(), fc.dataset(), plan.dataset(), view.dataset(list, range));
      const drawn = chart.getOverlays({ groupId: DRAW_GROUP });
      host.dataset.drawingsShown = String(drawn.filter(o => o.visible).length);
      host.dataset.drawingsLocked = String(drawn.filter(o => o.lock).length);
      host.dataset.drawingsMagnet = String(drawn.filter(o => o.mode !== 'normal').length);
      const main = chart.getSize('candle_pane', 'main');
      host.dataset.mainHeight = main ? String(Math.round(main.height)) : '';
      pane.querySelectorAll('button[data-period]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.period === opts.period)));
      pane.querySelectorAll('button[data-kind]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.kind === opts.kind)));
      pane.querySelectorAll('button[data-basis]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.basis === opts.basis)));
      pane.querySelectorAll('button[data-range]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.range === opts.range)));
      pane.querySelector('#tech-log').setAttribute('aria-pressed', String(opts.log));
      pane.querySelector('#tech-log').disabled = Boolean(view.comparing());
    }

    function showInfo(index) {
      const list = chart.getDataList();
      const i = index === undefined ? list.length - 1 : index;
      info.innerHTML = infoHtml(list[i], list[i - 1], opts.period, opts.basis) +
        (list[i] ? inds.eventsHtml(list, i) : '') +
        (list[i] ? fc.pastAt(list[i], i > 0 ? list[i - 1].last : null).map(text => '<span class="tech-past">' + esc(text) + '</span>').join('') : '');
      legend.innerHTML = list.length ? inds.legendHtml(i) + (list[i] ? inds.chipLegendHtml(i) + view.legendHtml(list, i) : '') : '';
    }

    function refresh() {
      showInfo(hover);
      setTimeout(() => { if (!disposed) { showInfo(hover); publish(); } }, 0);
    }

    function fetchOlder() {
      if (data.next === null) return Promise.resolve(false);
      if (!data.pending) {
        const params = { limit: PAGE };
        if (data.next) params.before = data.next;
        data.pending = global.TwpApi.get('stocks/' + encodeURIComponent(code) + '/bars', params).then(result => {
          const meta = result.meta;
          if (data.anchor !== null && (meta.anchor_factor !== data.anchor || meta.adjusted_to !== data.adjustedTo)) {
            Object.assign(data, { rows: [], anchor: null, next: undefined });
            return true;
          }
          if (data.anchor === null) { data.anchor = meta.anchor_factor; data.first = meta.first_date; data.adjustedTo = meta.adjusted_to; }
          data.rows = result.data.slice().reverse().concat(data.rows);
          data.next = meta.next_before;
          return false;
        }).finally(() => { data.pending = null; });
      }
      return data.pending;
    }

    async function loadUntil(iso) {
      const mine = generation;
      while (!disposed && mine === generation && more() && (!data.rows.length || data.rows[0].date > iso)) {
        if (await fetchOlder()) return true;
      }
      return false;
    }

    function failed(err) {
      host.dataset.state = 'error';
      show('K 棒載入失敗：' + (err && err.message ? err.message : '發生錯誤。') + '切換週期或範圍可以重試。', true);
    }

    function basisNote() {
      pane.querySelector('#tech-basis-note').textContent = !data.adjustedTo ? '' : opts.basis === 'adjusted'
        ? '還原權息：以 ' + data.adjustedTo + ' 的還原因子為準，往前的價格依除權息調整，最新一根等於原始成交價。週 K、月 K 由日 K 合成。'
        : '原始成交價：實際成交的價格，除權息當天會出現跳空。週 K、月 K 由日 K 合成。';
    }

    async function getBars(params) {
      const mine = generation;
      try {
        if (params.type === 'init') {
          if (!data.rows.length && more()) await fetchOlder();
          if (mine !== generation || disposed) return;
          const bars = data.rows.length ? built() : [];
          params.callback(bars, { forward: more(), backward: false });
          host.dataset.state = 'ready';
          show(bars.length ? '' : '這檔股票沒有成交資料。', false);
          basisNote();
          draw.paint();
          fc.bars();
          plan.bars();
          inds.drawEvents();
          inds.ensureChips();
        } else if (params.type === 'forward') {
          const oldest = chart.getDataList()[0];
          const moved = await fetchOlder();
          if (mine !== generation || disposed) return;
          if (moved) { reset(); return; }
          const bars = built().filter(bar => !oldest || bar.timestamp < oldest.timestamp);
          params.callback(bars, { forward: more(), backward: false });
          if (hover !== undefined) hover += bars.length;
          fc.bars();
          plan.bars();
          inds.drawEvents();
          inds.ensureChips();
        } else {
          params.callback([], false);
          return;
        }
        publish();
        refresh();
      } catch (err) {
        if (mine !== generation || disposed) return;
        params.callback([], { forward: false, backward: false });
        failed(err);
        publish();
      }
    }

    function reset() {
      generation += 1;
      hover = undefined;
      const current = chart.getPeriod();
      if (current && current.type === opts.period) chart.resetData();
      else chart.setPeriod({ type: opts.period, span: 1 });
      draw.render();
    }

    function applyKind() {
      const area = opts.kind === 'area';
      chart.setStyles({ candle: { type: CANDLE_TYPE[opts.kind], area: { backgroundColor: area ? areaFill() : CLEAR } } });
    }

    const paneWidth = () => (chart.getSize('candle_pane', 'main') || { width: host.clientWidth }).width;

    function spaceFor(bars) {
      const room = opts.period === 'day' && fc.dayFan() ? fc.dayFan() + 1 : 0;
      return (paneWidth() - RIGHT_GAP) / (bars + room);
    }

    function fitBars(bars) {
      const day = opts.period === 'day';
      planLimit = Math.max(RIGHT_GAP, paneWidth() - bars * MIN_SPACE);
      const space = Math.min(spaceFor(bars), (paneWidth() - (day ? view.gapFor(0) : RIGHT_GAP)) / bars);
      chart.setBarSpace(Math.min(MAX_SPACE, Math.max(MIN_SPACE, space)));
      chart.setOffsetRightDistance(day ? view.gapFor(fc.dayFan()) : RIGHT_GAP);
    }

    function fitRange(range) {
      const start = rangeStart(range, data.rows[data.rows.length - 1].date, data.first);
      let bars = 1;
      for (const [period] of PERIODS) {
        opts.period = period;
        bars = Math.max(built().filter(bar => bar.last >= start).length, 1);
        if (spaceFor(bars) >= MIN_SPACE) break;
      }
      reset();
      fitBars(bars);
      chart.scrollToRealTime();
    }

    async function pickRange(range) {
      if (!data.rows.length) { opts.range = ''; reset(); return; }
      opts.range = range;
      const start = rangeStart(range, data.rows[data.rows.length - 1].date, data.first);
      host.dataset.state = 'loading';
      show('載入中…', false);
      let moved = false;
      try {
        moved = await loadUntil(start);
      } catch (err) {
        if (!disposed) failed(err);
        return;
      }
      if (disposed || opts.range !== range) return;
      if (moved) { opts.range = ''; reset(); return; }
      fitRange(range);
    }

    pane.addEventListener('click', e => {
      const b = e.target.closest('button');
      if (!b || !pane.contains(b)) return;
      if (b.dataset.period) { opts.period = b.dataset.period; opts.range = ''; reset(); }
      else if (b.dataset.basis) { opts.basis = b.dataset.basis; opts.range = ''; reset(); }
      else if (b.dataset.kind) { opts.kind = b.dataset.kind; applyKind(); publish(); }
      else if (b.dataset.range) pickRange(b.dataset.range);
      else if (b.id === 'tech-log') { opts.log = !opts.log; applyAxis(); publish(); }
      else if (b.id === 'tech-latest') { chart.setOffsetRightDistance(view.gap()); chart.scrollToRealTime(200); }
      else if (b.id === 'tech-ind-reset') inds.resetAll();
    });

    pane.addEventListener('change', e => inds.changed(e.target));

    chart.subscribeAction('onCrosshairChange', c => {
      if (!c || typeof c.x !== 'number') return;
      const point = chart.convertFromPixel([{ x: c.x }], { paneId: 'candle_pane' });
      const index = (Array.isArray(point) ? point[0] : point).dataIndex;
      const last = chart.getDataList().length - 1;
      if (typeof index === 'number') { hover = Math.min(last, Math.max(0, index)); showInfo(hover); }
    });
    chart.subscribeAction('onVisibleRangeChange', publish);
    host.addEventListener('mouseleave', () => { hover = undefined; showInfo(); });
    const watcher = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { chart.resize(); global.requestAnimationFrame(() => plan.resized()); refresh(); }) : null;
    if (watcher) watcher.observe(host);

    inds.applyAll();
    chart.setSymbol({ ticker: code, pricePrecision: 2, volumePrecision: 0 });
    reset();
    chart.setDataLoader({ getBars: getBars });
    publish();
    fc.start();
    plan.start();
    const unwatchPrefs = global.TwpPrefs.onChange(() => { chart.setStyles(styles()); applyKind(); inds.restyle(); publish(); });

    return {
      show: () => chart.resize(),
      destroy: () => { disposed = true; unwatchPrefs(); draw.destroy(); fc.destroy(); plan.destroy(); generation += 1; if (watcher) watcher.disconnect(); lib.dispose(host); }
    };
  }

  function readStore(key) {
    try { return global.localStorage.getItem(key); } catch (e) { return null; }
  }

  global.TwpChart = { mount: mount, series: series, rangeStart: rangeStart, infoHtml: infoHtml, loadInd: IND.loadInd };
})(window);
