(function (global) {
  'use strict';

  const PERIODS = [['day', '日 K'], ['week', '週 K'], ['month', '月 K']];
  const KINDS = [['candle', 'K 線'], ['hollow', '空心 K'], ['ohlc', '美國線'], ['line', '收盤線'], ['area', '面積']];
  const BASES = [['raw', '原始成交價'], ['adjusted', '還原權息']];
  const RANGES = [['1m', '1 月'], ['3m', '3 月'], ['6m', '6 月'], ['ytd', '今年'], ['1y', '1 年'], ['5y', '5 年'], ['all', '全部']];
  const CANDLE_TYPE = { candle: 'candle_solid', hollow: 'candle_up_stroke', ohlc: 'ohlc', line: 'area', area: 'area' };
  const PREFS = global.TwpPrefs;
  const COLOR = { flat: '#A3A19A', ink: '#ECEAE4', ink2: '#A3A19A', ink4: '#6B6A64', grid: '#262625', line: '#2E2E2B', model: '#7FA6D6' };

  const DRAW_COLOR = '#D6B25E';
  const LINE_COLORS = ['#D6B25E', '#B48EAD', '#C9C7C0', '#8FBF9F', '#E3A2C2'];
  const PALETTES = { EMA: ['#E3A2C2', '#6FC2C9'], BOLL: ['#9A9890', '#E3C77F', '#9A9890'] };
  const SUB_HEIGHT = 72;
  const SEPARATOR = 1;
  const COMPARE_COLOR = '#E3A2C2';
  const lineStyle = color => ({ style: 'solid', smooth: false, size: 1, dashedValue: [2, 2], color: color });

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const STYLES = {
    grid: { horizontal: { color: COLOR.grid }, vertical: { show: false } },
    candle: {
      type: 'candle_solid',
      bar: { compareRule: 'current_open', noChangeColor: COLOR.flat, noChangeBorderColor: COLOR.flat, noChangeWickColor: COLOR.flat },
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
      lines: LINE_COLORS.map(lineStyle)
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

  function updownStyles() {
    const up = PREFS.color('up'), down = PREFS.color('down');
    return {
      candle: { bar: { upColor: up, downColor: down, upBorderColor: up, downBorderColor: down, upWickColor: up, downWickColor: down } },
      indicator: { bars: [{ style: 'fill', borderStyle: 'solid', borderSize: 1, borderDashedValue: [2, 2], upColor: PREFS.alpha('up', 0.7), downColor: PREFS.alpha('down', 0.7), noChangeColor: COLOR.flat }] }
    };
  }

  const AREA_FILL = [{ offset: 0, color: 'rgba(127,166,214,.02)' }, { offset: 1, color: 'rgba(127,166,214,.26)' }];

  const segHtml = (id, label, items, attr) => '<div class="seg" role="group" aria-label="' + label + '" id="' + id + '">' +
    items.map(([key, text]) => '<button type="button" data-' + attr + '="' + key + '" aria-pressed="false">' + text + '</button>').join('') + '</div>';

  const fmt = (v, d) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  const priceText = v => fmt(v, v >= 1000 ? 0 : 2);
  const colorOf = x => x > 0 ? 'var(--up)' : x < 0 ? 'var(--down)' : COLOR.flat;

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
    COLOR: COLOR,
    LINE_COLORS: LINE_COLORS,
    PALETTES: PALETTES,
    SUB_HEIGHT: SUB_HEIGHT,
    SEPARATOR: SEPARATOR,
    COMPARE_COLOR: COMPARE_COLOR,
    STYLES: STYLES,
    updownStyles: updownStyles,
    AREA_FILL: AREA_FILL,
    lineStyle: lineStyle,
    esc: esc,
    fmt: fmt,
    segHtml: segHtml,
    infoHtml: infoHtml
  };
})(window);
