(function (global) {
  'use strict';

  const PAGE = 1000;
  const MIN_SPACE = 1;
  const MAX_SPACE = 50;
  const RIGHT_GAP = 16;
  const PERIODS = [['day', '日 K'], ['week', '週 K'], ['month', '月 K']];
  const KINDS = [['candle', 'K 線'], ['hollow', '空心 K'], ['ohlc', '美國線'], ['line', '收盤線'], ['area', '面積']];
  const BASES = [['raw', '原始成交價'], ['adjusted', '還原權息']];
  const RANGES = [['1m', '1 月'], ['3m', '3 月'], ['6m', '6 月'], ['ytd', '今年'], ['1y', '1 年'], ['5y', '5 年'], ['all', '全部']];
  const CANDLE_TYPE = { candle: 'candle_solid', hollow: 'candle_up_stroke', ohlc: 'ohlc', line: 'area', area: 'area' };
  const COLOR = { up: '#E08E8A', down: '#4FAE97', flat: '#A3A19A', ink: '#ECEAE4', ink2: '#A3A19A', ink4: '#6B6A64', grid: '#262625', line: '#2E2E2B', model: '#7FA6D6' };

  const DRAW_COLOR = '#D6B25E';
  const LINE_COLORS = ['#D6B25E', '#B48EAD', '#C9C7C0', '#8FBF9F', '#E3A2C2'];
  const PALETTES = { EMA: ['#E3A2C2', '#6FC2C9'], BOLL: ['#9A9890', '#E3C77F', '#9A9890'] };
  const SUB_HEIGHT = 72;
  const SEPARATOR = 1;
  const lineStyle = color => ({ style: 'solid', smooth: false, size: 1, dashedValue: [2, 2], color: color });

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const { isoOf, series, rangeStart } = global.TwpChartData;

  const STYLES = {
    grid: { horizontal: { color: COLOR.grid }, vertical: { show: false } },
    candle: {
      type: 'candle_solid',
      bar: {
        compareRule: 'current_open',
        upColor: COLOR.up, downColor: COLOR.down, noChangeColor: COLOR.flat,
        upBorderColor: COLOR.up, downBorderColor: COLOR.down, noChangeBorderColor: COLOR.flat,
        upWickColor: COLOR.up, downWickColor: COLOR.down, noChangeWickColor: COLOR.flat
      },
      area: { lineColor: COLOR.model, lineSize: 1.5, backgroundColor: 'rgba(0,0,0,0)', point: { show: false } },
      priceMark: {
        high: { color: COLOR.ink2 }, low: { color: COLOR.ink2 },
        last: { upColor: COLOR.ink4, downColor: COLOR.ink4, noChangeColor: COLOR.ink4 }
      },
      tooltip: { showRule: 'none' }
    },
    indicator: {
      tooltip: { showRule: 'none' },
      lastValueMark: { show: false },
      lines: LINE_COLORS.map(lineStyle),
      bars: [{ style: 'fill', borderStyle: 'solid', borderSize: 1, borderDashedValue: [2, 2], upColor: 'rgba(224,142,138,.7)', downColor: 'rgba(79,174,151,.7)', noChangeColor: COLOR.flat }]
    },
    xAxis: { axisLine: { color: COLOR.line }, tickLine: { color: COLOR.line }, tickText: { color: COLOR.ink2 } },
    yAxis: { axisLine: { color: COLOR.line }, tickLine: { color: COLOR.line }, tickText: { color: COLOR.ink2 } },
    separator: { size: SEPARATOR, color: COLOR.line },
    overlay: {
      point: { color: DRAW_COLOR, borderColor: 'rgba(214,178,94,.35)', activeColor: DRAW_COLOR, activeBorderColor: 'rgba(214,178,94,.35)' },
      line: { color: DRAW_COLOR },
      rect: { color: 'rgba(214,178,94,.12)', borderColor: DRAW_COLOR },
      polygon: { color: 'rgba(214,178,94,.12)', borderColor: DRAW_COLOR },
      text: { color: '#1B1B1A', backgroundColor: DRAW_COLOR, borderColor: DRAW_COLOR }
    },
    crosshair: {
      horizontal: { line: { color: COLOR.ink4 }, text: { backgroundColor: '#33332F', borderColor: '#33332F', color: COLOR.ink } },
      vertical: { line: { color: COLOR.ink4 }, text: { backgroundColor: '#33332F', borderColor: '#33332F', color: COLOR.ink } }
    }
  };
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

  const CHIPS = global.TwpChips;
  const DRAW = global.TwpDraw;
  const FC = global.TwpForecast;
  const FAN_GROUP = 'twp-fan';
  const PAST_GROUP = 'twp-past';
  const COMPARE_COLOR = '#E3A2C2';
  const DRAW_GROUP = 'twp-draw';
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

  let forecastRegistered = false;
  function registerForecast(lib) {
    if (forecastRegistered) return;
    forecastRegistered = true;
    lib.registerOverlay({
      name: 'twpFan',
      totalStep: 2,
      needDefaultPointFigure: false,
      createPointFigures: ({ chart, overlay, coordinates, yAxis }) => {
        if (!coordinates.length || !yAxis) return [];
        return FC.fanFigures(overlay.extendData, overlay.points[0].value, coordinates[0], chart.getBarSpace().bar, v => yAxis.convertToPixel(v));
      }
    });
    lib.registerOverlay({
      name: 'twpPast',
      totalStep: 2,
      needDefaultPointFigure: false,
      createPointFigures: ({ coordinates }) => FC.pastFigures(coordinates[0])
    });
    const hidden = () => ({ style: 'solid', color: 'rgba(0,0,0,0)', size: 0 });
    lib.registerIndicator({ name: 'TWP_FANRANGE', figures: [{ key: 'hi', type: 'line', styles: hidden }, { key: 'lo', type: 'line', styles: hidden }], calc: list => list.map(() => ({})) });
    lib.registerIndicator({ name: 'TWP_COMPARE', precision: 2, figures: [{ key: 'cmp', title: '比較: ', type: 'line', styles: () => ({ style: 'solid', color: COMPARE_COLOR, size: 1.5 }) }], calc: list => list.map(() => ({})) });
  }

  let registered = false;
  function registerChips(lib) {
    if (registered) return;
    registered = true;
    const signed = key => ({ data }) => {
      const v = data.current ? data.current[key] : undefined;
      const color = v > 0 ? 'rgba(224,142,138,.7)' : v < 0 ? 'rgba(79,174,151,.7)' : COLOR.flat;
      return { style: 'fill', color: color, borderColor: color };
    };
    CHIPS.PANES.forEach(p => lib.registerIndicator({
      name: 'TWP_' + p.key,
      shortName: p.label,
      precision: p.unit === 'lot' ? 0 : 2,
      figures: p.figures.map(([key, label, type]) => type === 'bar'
        ? { key: key, title: label + ': ', type: 'bar', baseValue: 0, styles: p.key === 'daytrade' ? () => ({ style: 'fill', color: COLOR.ink4, borderColor: COLOR.ink4 }) : signed(key) }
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
        styles: { color: '#1B1B1A', size: 11, backgroundColor: '#D6B25E', borderColor: '#D6B25E', borderRadius: 2, paddingLeft: 3, paddingRight: 3, paddingTop: 1, paddingBottom: 1 }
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

  const AREA_FILL = [{ offset: 0, color: 'rgba(127,166,214,.02)' }, { offset: 1, color: 'rgba(127,166,214,.26)' }];

  const segHtml = (id, label, items, attr) => '<div class="seg" role="group" aria-label="' + label + '" id="' + id + '">' +
    items.map(([key, text]) => '<button type="button" data-' + attr + '="' + key + '" aria-pressed="false">' + text + '</button>').join('') + '</div>';
  const paneHtml = ind => '<div class="tech-bar">' + segHtml('tech-period', '週期', PERIODS, 'period') + segHtml('tech-kind', '圖型', KINDS, 'kind') +
    segHtml('tech-basis', '價格基準', BASES, 'basis') + '<button type="button" class="ghost" id="tech-log" aria-pressed="false">對數座標</button></div>' +
    '<div class="tech-bar">' + segHtml('tech-range', '範圍', RANGES, 'range') + '<button type="button" class="ghost" id="tech-latest">回到最新</button></div>' +
    FC.barHtml() + DRAW.barHtml() + indPanelHtml(ind) + '<div class="tech-info" id="tech-info"></div><div class="tech-legend" id="tech-legend"></div><p class="note" id="tech-chip-note" role="status" hidden></p><p class="note" id="tech-status" role="status">載入中…</p>' +
    '<div class="tech-stage">' + DRAW.toolsHtml() + '<div class="tech-chart" id="tech-chart" data-state="loading"></div></div><p class="note" id="tech-basis-note"></p>';

  const fmt = (v, d) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const priceText = v => fmt(v, v >= 1000 ? 0 : 2);
  const colorOf = x => x > 0 ? COLOR.up : x < 0 ? COLOR.down : COLOR.flat;

  function infoHtml(bar, prev, period, basis) {
    if (!bar) return '';
    const day = period === 'day' || bar.last === bar.date ? bar.date : bar.date + '～' + bar.last;
    const cells = [['開', bar.open], ['高', bar.high], ['低', bar.low], ['收', bar.close]].map(([k, v]) => '<span>' + k + ' <b>' + priceText(v) + '</b></span>');
    if (prev) {
      const reference = basis === 'raw' ? prev.close * prev.factor / bar.factor : prev.close;
      const change = bar.close - reference, ratio = change / reference * 100;
      const sign = change > 0 ? '+' : change < 0 ? '−' : '';
      cells.push('<span style="color:' + colorOf(change) + '">' + sign + priceText(Math.abs(change)) + '（' + sign + fmt(Math.abs(ratio), 2) + '%）</span>');
    }
    cells.push('<span>量 <b>' + fmt(Math.round(bar.volume), 0) + '</b> 張</span>');
    cells.push('<span>金額 <b>' + fmt(bar.turnover / 1e8, 2) + '</b> 億</span>');
    return '<span class="tech-day">' + esc(day) + '</span>' + cells.join('');
  }

  function mount(pane, code) {
    const lib = global.klinecharts;
    let ind = loadInd(readStore(IND_KEY));
    pane.innerHTML = paneHtml(ind);
    const host = pane.querySelector('#tech-chart');
    const legend = pane.querySelector('#tech-legend');
    const status = pane.querySelector('#tech-status');
    const info = pane.querySelector('#tech-info');
    const opts = { period: 'day', kind: 'candle', basis: 'raw', log: false, range: '' };
    const data = { rows: [], first: null, anchor: null, adjustedTo: null, next: undefined, pending: null };
    const store = { chips: new Map(), holders: new Map(), events: new Map(), from: null, to: null, queue: Promise.resolve() };
    let generation = 0;
    let disposed = false;
    let hover;

    const show = (text, isError) => { status.textContent = text; status.hidden = !text; status.setAttribute('role', isError ? 'alert' : 'status'); };
    if (!lib) {
      host.dataset.state = 'error';
      show('技術線圖的程式沒有載入，請重新整理頁面。', true);
      return { show: () => {}, destroy: () => {} };
    }

    const chart = lib.init(host, {
      timezone: 'Asia/Taipei',
      styles: STYLES,
      layout: { barSpaceLimit: { min: MIN_SPACE, max: MAX_SPACE } },
      formatter: { formatDate: p => p.type === 'xAxis' ? lib.utils.formatDate(p.dateTimeFormat, p.timestamp, p.template) : isoOf(p.timestamp) }
    });
    chart.setOffsetRightDistance(RIGHT_GAP);

    registerChips(lib);
    registerDraw(lib);
    registerForecast(lib);
    let fanKey = '';
    let fanH = 0;
    const gapFor = h => RIGHT_GAP + (h ? (h + 1) * chart.getBarSpace().bar : 0);
    const gap = () => gapFor(fanH);
    let comparing = null;
    let compareFrom = -1;
    const axisName = () => (comparing ? 'percentage' : opts.log ? 'logarithm' : 'normal');
    const applyAxis = () => chart.overrideYAxis({ paneId: 'candle_pane', name: axisName() });
    function applyCompare() {
      const exists = chart.getIndicators({ id: 'fc-compare' }).length > 0;
      if (!comparing) { if (exists) chart.removeIndicator({ id: 'fc-compare' }); return; }
      const series = comparing.series;
      compareFrom = chart.getVisibleRange().from;
      const from = compareFrom;
      const create = {
        name: 'TWP_COMPARE', id: 'fc-compare', paneId: 'candle_pane',
        calc: list => FC.scaled(FC.alignCloses(list, series), list.map(b => b.close), from).map(v => (v === null ? {} : { cmp: v }))
      };
      if (exists) chart.overrideIndicator(create);
      else chart.createIndicator(create, true);
    }
    let compareFrame = 0;
    chart.subscribeAction('onVisibleRangeChange', () => {
      if (!comparing || compareFrame || chart.getVisibleRange().from === compareFrom) return;
      compareFrame = global.requestAnimationFrame(() => { compareFrame = 0; if (!disposed) { applyCompare(); fc.paint(); refresh(); } });
    });
    const fc = FC.controller({
      pane: pane,
      code: code,
      api: global.TwpApi,
      chunks: CHIPS.chunks,
      period: () => opts.period,
      basis: () => opts.basis,
      span: () => (data.rows.length ? [data.rows[0].date, data.rows[data.rows.length - 1].date] : null),
      publish: () => publish(),
      firstShown: () => {
        const list = chart.getDataList();
        return list.length ? list[Math.max(0, chart.getVisibleRange().from)].date : null;
      },
      snapshot: () => chart.getConvertPictureUrl(true, 'png', '#1B1B1A'),
      fan: fan => {
        chart.removeOverlay({ groupId: FAN_GROUP });
        const list = chart.getDataList();
        const anchor = fan ? list.find(b => b.date === fan.day) : null;
        const base = fan ? list.find(b => b.date === fan.date) : null;
        const on = Boolean(anchor && base);
        const range = on ? FC.fanRange(fan, base.close) : null;
        const create = { name: 'TWP_FANRANGE', id: 'fc-range', paneId: 'candle_pane', calc: rows => rows.map((r, i) => (range && i === rows.length - 1 ? range : {})) };
        if (chart.getIndicators({ id: 'fc-range' }).length) chart.overrideIndicator(create);
        else chart.createIndicator(create, true);
        const key = on ? fan.h + '|' + fan.day : '';
        fanH = on ? fan.h : 0;
        if (key !== fanKey) {
          fanKey = key;
          chart.setOffsetRightDistance(gap());
        }
        if (!on) return false;
        chart.createOverlay({ name: 'twpFan', groupId: FAN_GROUP, lock: true, points: [{ timestamp: anchor.timestamp, value: base.close }], extendData: fan });
        return true;
      },
      past: rows => {
        chart.removeOverlay({ groupId: PAST_GROUP });
        const list = chart.getDataList();
        list.forEach((bar, i) => {
          if (!FC.pastAt(rows, bar, i > 0 ? list[i - 1].last : null).length) return;
          chart.createOverlay({ name: 'twpPast', groupId: PAST_GROUP, lock: true, points: [{ timestamp: bar.timestamp, value: bar.low }] });
        });
        publish();
      },
      compare: c => {
        comparing = c;
        applyCompare();
        applyAxis();
        refresh();
      }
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
      host.dataset.candle = chart.getStyles().candle.type;
      host.dataset.axis = (chart.getYAxes({ paneId: 'candle_pane' })[0] || {}).name || '';
      host.dataset.firstClose = list.length ? String(Math.round(list[0].close * 1e4) / 1e4) : '';
      host.dataset.range = opts.range;
      host.dataset.first = list.length ? list[0].date : '';
      host.dataset.from = list.length ? at(range.from).date : '';
      host.dataset.shownFrom = list.length ? at(Math.max(range.from, range.realFrom)).date : '';
      host.dataset.to = list.length ? at(range.to - 1).last : '';
      host.dataset.indicators = chart.getIndicators().filter(i => i.id.indexOf('fc-') !== 0).map(i => i.name + ':' + i.calcParams.join('/')).sort().join(',');
      const kd = chart.getIndicators({ id: 'ind-KDJ' })[0];
      host.dataset.kdLines = kd ? String(kd.figures.length) : '';
      host.dataset.chipPanes = chart.getIndicators().filter(i => i.id.indexOf('chip-') === 0).map(i => i.id.slice(5)).sort().join(',');
      const marks = chart.getOverlays({ groupId: EVENT_GROUP });
      host.dataset.eventMarks = String(marks.length);
      host.dataset.eventTags = marks.map(mark => mark.extendData).join(',');
      host.dataset.eventDates = marks.map(mark => isoOf(mark.points[0].timestamp)).join(',');
      host.dataset.chipsFrom = store.from || '';
      Object.assign(host.dataset, draw.dataset(), fc.dataset());
      const fanMarks = chart.getOverlays({ groupId: FAN_GROUP });
      host.dataset.fanMarks = String(fanMarks.length);
      host.dataset.fanRoom = fanMarks.length ? String(chart.getOffsetRightDistance() + 0.5 >= (fanH + 1) * chart.getBarSpace().bar) : '';
      host.dataset.fanStart = fanMarks.length ? String(fanMarks[0].points[0].value) : '';
      host.dataset.fanDay = fanMarks.length ? fanMarks[0].extendData.day : '';
      host.dataset.pastMarks = String(chart.getOverlays({ groupId: PAST_GROUP }).length);
      const cmp = comparing ? chart.getIndicators({ id: 'fc-compare' })[0] : null;
      const cmpPct = n => {
        const value = cmp && cmp.result[n] ? cmp.result[n].cmp : undefined;
        const base = list[Math.max(0, range.from)];
        return typeof value === 'number' && base ? String(Math.round((value / base.close - 1) * 1e4) / 100) : '';
      };
      host.dataset.compareFirst = cmp ? cmpPct(Math.max(0, range.from)) : '';
      host.dataset.compareLast = cmp ? cmpPct(list.length - 1) : '';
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
      pane.querySelector('#tech-log').disabled = Boolean(comparing);
    }

    function legendHtml(i) {
      return INDICATORS.filter(d => ind.on[d.name]).map(d => {
        const found = chart.getIndicators({ id: 'ind-' + d.name })[0];
        const row = found && found.result && found.result[i] ? found.result[i] : {};
        const parts = legendParts(d.name, ind.params[d.name], row, ind.j);
        const colors = PALETTES[d.name] || LINE_COLORS;
        return '<span data-legend="' + d.name + '"><i>' + esc(d.label) + '</i>' + parts.map(([key, value], n) =>
          '<span data-key="' + esc(key) + '">' + esc(key) + ' <b style="color:' + colors[n % colors.length] + '">' + value + '</b></span>').join('') + '</span>';
      }).join('');
    }

    function firstRowFrom(day) {
      let low = 0, high = data.rows.length;
      while (low < high) {
        const mid = (low + high) >> 1;
        if (data.rows[mid].date < day) low = mid + 1; else high = mid;
      }
      return low;
    }

    function daysOf(bar) {
      if (opts.period === 'day' || bar.last === bar.date) return [bar.date];
      const days = [];
      for (let i = firstRowFrom(bar.date); i < data.rows.length && data.rows[i].date <= bar.last; i += 1) days.push(data.rows[i].date);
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
        const colorOf = type => type === 'bar' ? COLOR.ink2 : LINE_COLORS[(line++) % LINE_COLORS.length];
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

    function compareLegendHtml(list, i) {
      const cmp = comparing ? chart.getIndicators({ id: 'fc-compare' })[0] : null;
      if (!cmp) return '';
      const base = list[Math.max(0, chart.getVisibleRange().from)];
      const value = cmp.result[i] ? cmp.result[i].cmp : undefined;
      const text = v => (typeof v === 'number' && base ? FC.pct(v / base.close - 1) : '—');
      return '<span data-legend="compare"><i>比較（自畫面第一根起）</i><span data-key="本股">本股 <b>' + text(list[i].close) + '</b></span>' +
        '<span data-key="' + esc(comparing.name) + '">' + esc(comparing.name) + ' <b style="color:' + COMPARE_COLOR + '">' + text(value) + '</b></span></span>';
    }

    function showInfo(index) {
      const list = chart.getDataList();
      const i = index === undefined ? list.length - 1 : index;
      const events = list[i] ? eventsAt(list, i) : [];
      info.innerHTML = infoHtml(list[i], list[i - 1], opts.period, opts.basis) +
        events.map(event => '<span class="tech-ev" data-event-kind="' + esc(event.kind) + '">' + esc(CHIPS.eventText(event)) + '</span>').join('') +
        (list[i] ? fc.pastAt(list[i], i > 0 ? list[i - 1].last : null).map(text => '<span class="tech-past">' + esc(text) + '</span>').join('') : '');
      legend.innerHTML = list.length ? legendHtml(i) + (list[i] ? chipLegendHtml(i) + compareLegendHtml(list, i) : '') : '';
    }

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
      if (!wanted || !data.rows.length) return store.queue;
      store.queue = store.queue.then(async () => {
        if (disposed || !data.rows.length) return;
        const need = [data.rows[0].date, data.rows[data.rows.length - 1].date];
        const gaps = store.from === null ? [need] : [[need[0], store.from], [store.to, need[1]]].filter(([a, b]) => a < b);
        if (!gaps.length) return;
        try {
          for (const [from, to] of gaps) await fetchChips(from, to);
        } catch (err) {
          if (disposed) return;
          chipNote('籌碼與事件資料載入失敗：' + (err && err.message ? err.message : '發生錯誤。') + '切換週期或範圍可以重試。');
          CHIPS.PANES.forEach(applyChip);
          drawEvents();
          publish();
          refresh();
          return;
        }
        if (disposed) return;
        store.from = store.from === null || need[0] < store.from ? need[0] : store.from;
        store.to = store.to === null || need[1] > store.to ? need[1] : store.to;
        chipNote('');
        CHIPS.PANES.forEach(applyChip);
        drawEvents();
        publish();
        refresh();
      });
      return store.queue;
    }

    function refresh() {
      showInfo(hover);
      setTimeout(() => { if (!disposed) { showInfo(hover); publish(); } }, 0);
    }

    function applyIndicator(d) {
      const id = 'ind-' + d.name;
      const exists = chart.getIndicators({ id: id }).length > 0;
      if (!ind.on[d.name]) { if (exists) chart.removeIndicator({ id: id }); return; }
      const paneId = d.main ? 'candle_pane' : 'tech-' + d.name.toLowerCase();
      const create = { name: d.name, id: id, paneId: paneId, calcParams: ind.params[d.name].slice() };
      if (d.name === 'KDJ') create.figures = ind.j ? KDJ_FIGURES : KD_FIGURES;
      if (PALETTES[d.name]) create.styles = { lines: PALETTES[d.name].map(lineStyle) };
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
          drawEvents();
          ensureChips();
        } else if (params.type === 'forward') {
          const oldest = chart.getDataList()[0];
          const moved = await fetchOlder();
          if (mine !== generation || disposed) return;
          if (moved) { reset(); return; }
          const bars = built().filter(bar => !oldest || bar.timestamp < oldest.timestamp);
          params.callback(bars, { forward: more(), backward: false });
          if (hover !== undefined) hover += bars.length;
          fc.bars();
          drawEvents();
          ensureChips();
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
      chart.setStyles({ candle: { type: CANDLE_TYPE[opts.kind], area: { backgroundColor: area ? AREA_FILL : 'rgba(0,0,0,0)' } } });
    }

    function fitRange(range) {
      const start = rangeStart(range, data.rows[data.rows.length - 1].date, data.first);
      const width = (chart.getSize('candle_pane', 'main') || { width: host.clientWidth }).width - RIGHT_GAP;
      let space = MIN_SPACE;
      for (const [period] of PERIODS) {
        opts.period = period;
        const room = period === 'day' && fc.dayFan() ? fc.dayFan() + 1 : 0;
        space = width / Math.max(built().filter(bar => bar.last >= start).length + room, 1);
        if (space >= MIN_SPACE) break;
      }
      reset();
      chart.setBarSpace(Math.min(MAX_SPACE, Math.max(MIN_SPACE, space)));
      chart.setOffsetRightDistance(opts.period === 'day' ? gapFor(fc.dayFan()) : RIGHT_GAP);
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
      else if (b.id === 'tech-latest') { chart.setOffsetRightDistance(gap()); chart.scrollToRealTime(200); }
      else if (b.id === 'tech-ind-reset') {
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
        publish();
        refresh();
      }
    });

    pane.addEventListener('change', e => {
      const t = e.target;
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
        publish();
        refresh();
        return;
      }
      if (t.dataset.event) {
        ind.events[t.dataset.event] = t.checked;
        saveInd();
        drawEvents();
        ensureChips();
        publish();
        refresh();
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
      publish();
      refresh();
    });

    chart.subscribeAction('onCrosshairChange', c => {
      if (!c || typeof c.x !== 'number') return;
      const point = chart.convertFromPixel([{ x: c.x }], { paneId: 'candle_pane' });
      const index = (Array.isArray(point) ? point[0] : point).dataIndex;
      const last = chart.getDataList().length - 1;
      if (typeof index === 'number') { hover = Math.min(last, Math.max(0, index)); showInfo(hover); }
    });
    chart.subscribeAction('onVisibleRangeChange', publish);
    host.addEventListener('mouseleave', () => { hover = undefined; showInfo(); });
    const watcher = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { chart.resize(); refresh(); }) : null;
    if (watcher) watcher.observe(host);

    INDICATORS.forEach(applyIndicator);
    CHIPS.PANES.forEach(applyChip);
    fitPanes();
    chart.setSymbol({ ticker: code, pricePrecision: 2, volumePrecision: 0 });
    reset();
    chart.setDataLoader({ getBars: getBars });
    publish();
    fc.start();

    return {
      show: () => chart.resize(),
      destroy: () => { disposed = true; draw.destroy(); fc.destroy(); generation += 1; if (watcher) watcher.disconnect(); lib.dispose(host); }
    };
  }

  function readStore(key) {
    try { return global.localStorage.getItem(key); } catch (e) { return null; }
  }

  global.TwpChart = { mount: mount, series: series, rangeStart: rangeStart, infoHtml: infoHtml, loadInd: loadInd };
})(window);
