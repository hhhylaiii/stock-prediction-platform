(function (global) {
  'use strict';

  const PERIODS = [['day', '日 K'], ['week', '週 K'], ['month', '月 K']];
  const KINDS = [['candle', 'K 線'], ['hollow', '空心 K'], ['ohlc', '美國線'], ['line', '收盤線'], ['area', '面積']];
  const BASES = [['raw', '原始成交價'], ['adjusted', '還原權息']];
  const RANGES = [['1m', '1 月'], ['3m', '3 月'], ['6m', '6 月'], ['ytd', '今年'], ['1y', '1 年'], ['5y', '5 年'], ['all', '全部']];
  const CANDLE_TYPE = { candle: 'candle_solid', hollow: 'candle_up_stroke', ohlc: 'ohlc', line: 'area', area: 'area' };
  const PREFS = global.TwpPrefs;
  const color = PREFS.color, alpha = PREFS.alpha;
  const cssColor = token => 'var(--' + token + ')';
  const CLEAR = 'rgba(0,0,0,0)';

  const LINE_TOKENS = ['ind-1', 'ind-2', 'ind-3', 'ind-4', 'ind-5'];
  const PALETTE_TOKENS = { EMA: ['ind-5', 'ind-6'], BOLL: ['ind-7', 'ind-8', 'ind-7'] };
  const COMPARE_TOKEN = 'ind-5';
  const SUB_HEIGHT = 72;
  const SEPARATOR = 1;
  const lineStyle = c => ({ style: 'solid', smooth: false, size: 1, dashedValue: [2, 2], color: c });
  const palette = name => (PALETTE_TOKENS[name] || LINE_TOKENS).map(color);

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function styles() {
    const flat = color('ink-2'), ink = color('ink'), ink2 = color('ink-2'), ink4 = color('ink-4'), line = color('line');
    const up = color('up'), down = color('down'), draw = color('draw'), pressed = color('pressed');
    const axis = { axisLine: { color: line }, tickLine: { color: line }, tickText: { color: ink2 } };
    const cross = { line: { color: ink4 }, text: { backgroundColor: pressed, borderColor: pressed, color: ink } };
    return {
      grid: { horizontal: { color: color('line-soft') }, vertical: { show: false } },
      candle: {
        bar: {
          compareRule: 'current_open',
          upColor: up, downColor: down, noChangeColor: flat,
          upBorderColor: up, downBorderColor: down, noChangeBorderColor: flat,
          upWickColor: up, downWickColor: down, noChangeWickColor: flat
        },
        area: { lineColor: color('model'), lineSize: 1.5, point: { show: false } },
        priceMark: {
          high: { color: ink2 }, low: { color: ink2 },
          last: { upColor: ink4, downColor: ink4, noChangeColor: ink4 }
        },
        tooltip: { showRule: 'none' }
      },
      indicator: {
        tooltip: { showRule: 'none' },
        lastValueMark: { show: false },
        lines: LINE_TOKENS.map(color).map(lineStyle),
        bars: [{ style: 'fill', borderStyle: 'solid', borderSize: 1, borderDashedValue: [2, 2], upColor: alpha('up', 0.7), downColor: alpha('down', 0.7), noChangeColor: flat }]
      },
      xAxis: axis,
      yAxis: axis,
      separator: { size: SEPARATOR, color: line },
      overlay: {
        point: { color: draw, borderColor: alpha('draw', 0.35), activeColor: draw, activeBorderColor: alpha('draw', 0.35) },
        line: { color: draw },
        rect: { color: alpha('draw', 0.12), borderColor: draw },
        polygon: { color: alpha('draw', 0.12), borderColor: draw },
        text: { color: color('on-accent'), backgroundColor: draw, borderColor: draw }
      },
      crosshair: { horizontal: cross, vertical: cross }
    };
  }

  const areaFill = () => [{ offset: 0, color: alpha('model', 0.02) }, { offset: 1, color: alpha('model', 0.26) }];

  const segHtml = (id, label, items, attr) => '<div class="seg" role="group" aria-label="' + label + '" id="' + id + '">' +
    items.map(([key, text]) => '<button type="button" data-' + attr + '="' + key + '" aria-pressed="false">' + text + '</button>').join('') + '</div>';

  const fmt = (v, d) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const priceText = v => fmt(v, v >= 1000 ? 0 : 2);
  const colorOf = x => x > 0 ? 'var(--up)' : x < 0 ? 'var(--down)' : 'var(--ink-2)';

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

  global.TwpChartTheme = {
    PERIODS: PERIODS,
    KINDS: KINDS,
    BASES: BASES,
    RANGES: RANGES,
    CANDLE_TYPE: CANDLE_TYPE,
    CLEAR: CLEAR,
    LINE_TOKENS: LINE_TOKENS,
    PALETTE_TOKENS: PALETTE_TOKENS,
    COMPARE_TOKEN: COMPARE_TOKEN,
    SUB_HEIGHT: SUB_HEIGHT,
    SEPARATOR: SEPARATOR,
    styles: styles,
    areaFill: areaFill,
    palette: palette,
    lineStyle: lineStyle,
    color: color,
    alpha: alpha,
    cssColor: cssColor,
    esc: esc,
    fmt: fmt,
    segHtml: segHtml,
    infoHtml: infoHtml
  };
})(window);
