(function (global) {
  'use strict';

  const PAGE = 1000;
  const DAY_MS = 86400000;
  const TAIPEI_MS = 8 * 3600000;
  const MIN_SPACE = 1;
  const MAX_SPACE = 50;
  const RIGHT_GAP = 16;
  const PERIODS = [['day', '日 K'], ['week', '週 K'], ['month', '月 K']];
  const KINDS = [['candle', 'K 線'], ['hollow', '空心 K'], ['ohlc', '美國線'], ['line', '收盤線'], ['area', '面積']];
  const BASES = [['raw', '原始成交價'], ['adjusted', '還原權息']];
  const RANGES = [['1m', '1 月'], ['3m', '3 月'], ['6m', '6 月'], ['ytd', '今年'], ['1y', '1 年'], ['5y', '5 年'], ['all', '全部']];
  const CANDLE_TYPE = { candle: 'candle_solid', hollow: 'candle_up_stroke', ohlc: 'ohlc', line: 'area', area: 'area' };
  const COLOR = { up: '#E08E8A', down: '#4FAE97', flat: '#A3A19A', ink: '#ECEAE4', ink2: '#A3A19A', ink4: '#6B6A64', grid: '#262625', line: '#2E2E2B', model: '#7FA6D6' };

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const tsOf = iso => Date.UTC(Number(iso.slice(0, 4)), Number(iso.slice(5, 7)) - 1, Number(iso.slice(8, 10))) - TAIPEI_MS;
  const isoOf = ts => new Date(ts + TAIPEI_MS).toISOString().slice(0, 10);
  const weekOf = iso => { const t = tsOf(iso) + TAIPEI_MS; return isoOf(t - ((new Date(t).getUTCDay() + 6) % 7) * DAY_MS - TAIPEI_MS); };
  const KEY = { day: iso => iso, week: weekOf, month: iso => iso.slice(0, 7) };

  function toBar(row, basis, anchor) {
    const scale = basis === 'adjusted' ? row.adj_factor / anchor : 1;
    const close = row.close * scale;
    const open = (row.open === null ? row.close : row.open) * scale;
    const high = Math.max(row.high === null ? -Infinity : row.high * scale, open, close);
    const low = Math.min(row.low === null ? Infinity : row.low * scale, open, close);
    return { timestamp: tsOf(row.date), date: row.date, last: row.date, open: open, high: high, low: low, close: close, volume: row.volume / 1000, turnover: row.turnover, factor: row.adj_factor };
  }

  function aggregate(bars, period) {
    if (period === 'day') return bars;
    const out = [];
    let key = null;
    bars.forEach(bar => {
      const k = KEY[period](bar.date);
      const top = out[out.length - 1];
      if (k !== key) { out.push(Object.assign({}, bar)); key = k; return; }
      top.high = Math.max(top.high, bar.high);
      top.low = Math.min(top.low, bar.low);
      top.close = bar.close;
      top.last = bar.date;
      top.volume += bar.volume;
      top.turnover += bar.turnover;
      top.factor = bar.factor;
    });
    return out;
  }

  function series(rows, opts) {
    const bars = aggregate(rows.map(row => toBar(row, opts.basis, opts.anchor)), opts.period);
    return opts.more && opts.period !== 'day' ? bars.slice(1) : bars;
  }

  function rangeStart(range, lastIso, firstIso) {
    const [y, m, d] = [Number(lastIso.slice(0, 4)), Number(lastIso.slice(5, 7)), Number(lastIso.slice(8, 10))];
    const back = { '1m': [0, 1], '3m': [0, 3], '6m': [0, 6], '1y': [1, 0], '5y': [5, 0] }[range];
    if (range === 'all') return firstIso;
    if (range === 'ytd') return lastIso.slice(0, 4) + '-01-01';
    const [ty, tm] = [y - back[0], m - 1 - back[1]];
    const days = new Date(Date.UTC(ty, tm + 1, 0)).getUTCDate();
    return isoOf(Date.UTC(ty, tm, Math.min(d, days)) - TAIPEI_MS + DAY_MS);
  }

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
    indicator: { tooltip: { showRule: 'none' } },
    xAxis: { axisLine: { color: COLOR.line }, tickLine: { color: COLOR.line }, tickText: { color: COLOR.ink2 } },
    yAxis: { axisLine: { color: COLOR.line }, tickLine: { color: COLOR.line }, tickText: { color: COLOR.ink2 } },
    separator: { color: COLOR.line },
    crosshair: {
      horizontal: { line: { color: COLOR.ink4 }, text: { backgroundColor: '#33332F', borderColor: '#33332F', color: COLOR.ink } },
      vertical: { line: { color: COLOR.ink4 }, text: { backgroundColor: '#33332F', borderColor: '#33332F', color: COLOR.ink } }
    }
  };
  const AREA_FILL = [{ offset: 0, color: 'rgba(127,166,214,.02)' }, { offset: 1, color: 'rgba(127,166,214,.26)' }];

  const segHtml = (id, label, items, attr) => '<div class="seg" role="group" aria-label="' + label + '" id="' + id + '">' +
    items.map(([key, text]) => '<button type="button" data-' + attr + '="' + key + '" aria-pressed="false">' + text + '</button>').join('') + '</div>';
  const paneHtml = () => '<div class="tech-bar">' + segHtml('tech-period', '週期', PERIODS, 'period') + segHtml('tech-kind', '圖型', KINDS, 'kind') +
    segHtml('tech-basis', '價格基準', BASES, 'basis') + '<button type="button" class="ghost" id="tech-log" aria-pressed="false">對數座標</button></div>' +
    '<div class="tech-bar">' + segHtml('tech-range', '範圍', RANGES, 'range') + '<button type="button" class="ghost" id="tech-latest">回到最新</button></div>' +
    '<div class="tech-info" id="tech-info"></div><p class="note" id="tech-status" role="status">載入中…</p>' +
    '<div class="tech-chart" id="tech-chart" data-state="loading"></div><p class="note" id="tech-basis-note"></p>';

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
    pane.innerHTML = paneHtml();
    const host = pane.querySelector('#tech-chart');
    const status = pane.querySelector('#tech-status');
    const info = pane.querySelector('#tech-info');
    const opts = { period: 'day', kind: 'candle', basis: 'raw', log: false, range: '' };
    const data = { rows: [], first: null, anchor: null, adjustedTo: null, next: undefined, pending: null };
    let generation = 0;
    let disposed = false;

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
      host.dataset.to = list.length ? at(range.to - 1).last : '';
      pane.querySelectorAll('[data-period]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.period === opts.period)));
      pane.querySelectorAll('[data-kind]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.kind === opts.kind)));
      pane.querySelectorAll('[data-basis]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.basis === opts.basis)));
      pane.querySelectorAll('[data-range]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.range === opts.range)));
      pane.querySelector('#tech-log').setAttribute('aria-pressed', String(opts.log));
    }

    function showInfo(index) {
      const list = chart.getDataList();
      const i = index === undefined ? list.length - 1 : index;
      info.innerHTML = infoHtml(list[i], list[i - 1], opts.period, opts.basis);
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
        } else if (params.type === 'forward') {
          const oldest = chart.getDataList()[0];
          const moved = await fetchOlder();
          if (mine !== generation || disposed) return;
          if (moved) { reset(); return; }
          const bars = built().filter(bar => !oldest || bar.timestamp < oldest.timestamp);
          params.callback(bars, { forward: more(), backward: false });
        } else {
          params.callback([], false);
          return;
        }
        publish();
        showInfo();
      } catch (err) {
        if (mine !== generation || disposed) return;
        params.callback([], { forward: false, backward: false });
        failed(err);
        publish();
      }
    }

    function reset() {
      generation += 1;
      const current = chart.getPeriod();
      if (current && current.type === opts.period) chart.resetData();
      else chart.setPeriod({ type: opts.period, span: 1 });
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
        space = width / Math.max(built().filter(bar => bar.last >= start).length, 1);
        if (space >= MIN_SPACE) break;
      }
      reset();
      chart.setBarSpace(Math.min(MAX_SPACE, Math.max(MIN_SPACE, space)));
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
      else if (b.id === 'tech-log') { opts.log = !opts.log; chart.overrideYAxis({ paneId: 'candle_pane', name: opts.log ? 'logarithm' : 'normal' }); publish(); }
      else if (b.id === 'tech-latest') chart.scrollToRealTime(200);
    });

    chart.subscribeAction('onCrosshairChange', c => {
      if (!c || typeof c.x !== 'number') return;
      const point = chart.convertFromPixel([{ x: c.x }], { paneId: 'candle_pane' });
      const index = (Array.isArray(point) ? point[0] : point).dataIndex;
      const last = chart.getDataList().length - 1;
      if (typeof index === 'number') showInfo(Math.min(last, Math.max(0, index)));
    });
    chart.subscribeAction('onVisibleRangeChange', publish);
    host.addEventListener('mouseleave', () => showInfo());
    const watcher = typeof ResizeObserver === 'function' ? new ResizeObserver(() => chart.resize()) : null;
    if (watcher) watcher.observe(host);

    chart.setSymbol({ ticker: code, pricePrecision: 2, volumePrecision: 0 });
    reset();
    chart.setDataLoader({ getBars: getBars });
    publish();

    return {
      show: () => chart.resize(),
      destroy: () => { disposed = true; generation += 1; if (watcher) watcher.disconnect(); lib.dispose(host); }
    };
  }

  global.TwpChart = { mount: mount, series: series, rangeStart: rangeStart, infoHtml: infoHtml };
})(window);
