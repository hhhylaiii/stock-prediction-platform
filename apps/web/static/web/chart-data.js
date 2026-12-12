(function (global) {
  'use strict';

  const DAY_MS = 86400000;
  const TAIPEI_MS = 8 * 3600000;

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

  global.TwpChartData = { tsOf: tsOf, isoOf: isoOf, series: series, rangeStart: rangeStart };
})(window);
