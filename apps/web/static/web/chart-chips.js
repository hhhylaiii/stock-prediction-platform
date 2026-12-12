(function (global) {
  'use strict';

  const MAX_PANES = 3;
  const CHUNK_YEARS = 3;
  const HOLDER_LEAD_DAYS = 14;
  const DAY_MS = 86400000;
  const lots = v => v === null || v === undefined ? null : v / 1000;
  const plus = (a, b) => a === null || a === undefined || b === null || b === undefined ? null : a + b;
  const percent = v => v === null || v === undefined ? null : v * 100;

  const PANES = [
    { key: 'inst', label: '三大法人買賣超', source: 'chips', unit: 'lot', fold: 'sum', figures: [
      ['fi', '外資', 'bar', r => lots(r.fi_net)],
      ['it', '投信', 'line', r => lots(r.it_net)],
      ['dealer', '自營商', 'line', r => lots(plus(r.dealer_self_net, r.dealer_hedge_net))]
    ] },
    { key: 'margin', label: '融資融券餘額', source: 'chips', unit: 'lot', fold: 'last', figures: [
      ['margin', '融資', 'line', r => lots(r.margin_balance)],
      ['short', '融券', 'line', r => lots(r.short_balance)]
    ] },
    { key: 'sbl', label: '借券賣出餘額', source: 'chips', unit: 'lot', fold: 'last', figures: [['sbl', '借券賣出', 'line', r => lots(r.sbl_short_balance)]] },
    { key: 'fi_pct', label: '外資持股比', source: 'chips', unit: 'pct', fold: 'last', figures: [['fi_pct', '外資持股', 'line', r => r.fi_holding_pct]] },
    { key: 'daytrade', label: '當沖量', source: 'chips', unit: 'lot', fold: 'sum', figures: [['daytrade', '當沖', 'bar', r => lots(r.day_trade_volume)]] },
    { key: 'holders', label: '集保大戶持股比（週）', source: 'holders', unit: 'pct', fold: 'last', figures: [
      ['above_400', '400 張以上', 'line', r => r.above_400_pct],
      ['above_1000', '1,000 張以上', 'line', r => r.above_1000_pct]
    ] },
    { key: 'pe', label: '本益比', source: 'chips', unit: 'ratio', fold: 'last', figures: [['pe', '本益比', 'line', r => r.pe]] },
    { key: 'pb', label: '淨值比', source: 'chips', unit: 'ratio', fold: 'last', figures: [['pb', '淨值比', 'line', r => r.pb]] },
    { key: 'yield', label: '殖利率', source: 'chips', unit: 'pct', fold: 'last', figures: [['yield', '殖利率', 'line', r => percent(r.dividend_yield)]] }
  ];

  const EVENTS = [
    { key: 'ex_dividend', label: '除權息／減資', tag: '息', on: true },
    { key: 'revenue', label: '月營收公告', tag: '營', on: false },
    { key: 'statement', label: '財報公告', tag: '財', on: false },
    { key: 'marks', label: '注意／處置', tag: '注', on: false, kinds: ['attention', 'disposition'] }
  ];
  const eventGroup = kind => EVENTS.find(e => e.key === kind || (e.kinds || []).includes(kind));

  function fold(values, how) {
    const known = values.filter(v => v !== null && v !== undefined);
    if (!known.length) return null;
    if (how !== 'sum') return known[known.length - 1];
    return known.length === values.length ? known.reduce((a, b) => a + b, 0) : null;
  }

  function holderAt(weeks, day) {
    let found = null;
    for (const week of weeks) {
      if (week.data_date > day) break;
      found = week;
    }
    return found;
  }

  function paneValues(pane, days, store) {
    const rowsOf = day => pane.source === 'holders' ? holderAt(store.holders, day) : store.chips.get(day);
    const all = days.map(rowsOf);
    const rows = all.filter(Boolean);
    const out = {};
    pane.figures.forEach(([key, , , pick]) => {
      const value = fold(all.map(row => row ? pick(row) : null), pane.fold);
      if (value !== null) out[key] = value;
    });
    if (pane.source === 'holders' && rows.length) out.week = rows[rows.length - 1];
    return out;
  }

  function eventText(event) {
    if (event.kind === 'ex_dividend') {
      const parts = [];
      if (event.cash_dividend) parts.push('現金 ' + event.cash_dividend + ' 元');
      if (event.stock_dividend) parts.push('股票 ' + event.stock_dividend + ' 元');
      const name = event.stock_dividend ? (event.cash_dividend ? '除權息' : '除權') : event.cash_dividend ? '除息' : '除權（減資或分割）';
      return name + (parts.length ? ' ' + parts.join('、') : '');
    }
    if (event.kind === 'revenue') return event.period + ' 月營收公告';
    if (event.kind === 'statement') return event.period + ' 財報公告';
    if (event.kind === 'attention') return '注意股';
    return '處置股' + (event.end_date ? '至 ' + event.end_date : '');
  }

  function chunks(start, end) {
    const out = [];
    let from = start;
    while (from <= end) {
      const limit = Date.UTC(Number(from.slice(0, 4)) + CHUNK_YEARS, Number(from.slice(5, 7)) - 1, Number(from.slice(8, 10)));
      const stop = new Date(limit - DAY_MS).toISOString().slice(0, 10);
      const to = stop < end ? stop : end;
      out.push([from, to]);
      from = new Date(Date.parse(to + 'T00:00:00Z') + DAY_MS).toISOString().slice(0, 10);
    }
    return out;
  }

  const leadOf = iso => new Date(Date.parse(iso + 'T00:00:00Z') - HOLDER_LEAD_DAYS * DAY_MS).toISOString().slice(0, 10);

  global.TwpChips = {
    MAX_PANES: MAX_PANES,
    PANES: PANES,
    EVENTS: EVENTS,
    eventGroup: eventGroup,
    paneValues: paneValues,
    eventText: eventText,
    chunks: chunks,
    leadOf: leadOf
  };
})(window);
