(function (global) {
  'use strict';

  const { CLEAR, COMPARE_TOKEN, color, cssColor, esc } = global.TwpChartTheme;
  const FC = global.TwpForecast;
  const FAN_GROUP = 'twp-fan';
  const PAST_GROUP = 'twp-past';

  let registered = false;
  function registerForecast(lib) {
    if (registered) return;
    registered = true;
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
    const hidden = () => ({ style: 'solid', color: CLEAR, size: 0 });
    lib.registerIndicator({ name: 'TWP_FANRANGE', figures: [{ key: 'hi', type: 'line', styles: hidden }, { key: 'lo', type: 'line', styles: hidden }], calc: list => list.map(() => ({})) });
    lib.registerIndicator({ name: 'TWP_COMPARE', precision: 2, figures: [{ key: 'cmp', title: '比較: ', type: 'line', styles: () => ({ style: 'solid', color: color(COMPARE_TOKEN), size: 1.5 }) }], calc: list => list.map(() => ({})) });
  }

  function view(ctx) {
    const { chart } = ctx;
    let fanKey = '';
    let fanH = 0;
    const gapFor = h => Math.max(ctx.rightGap + (h ? (h + 1) * chart.getBarSpace().bar : 0), ctx.period() === 'day' ? ctx.planGap() : 0);
    const gap = () => gapFor(fanH);
    let comparing = null;
    let compareFrom = -1;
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
      compareFrame = global.requestAnimationFrame(() => { compareFrame = 0; if (!ctx.disposed()) { applyCompare(); fc.paint(); ctx.refresh(); } });
    });
    const fc = FC.controller({
      pane: ctx.pane,
      code: ctx.code,
      api: global.TwpApi,
      chunks: global.TwpChips.chunks,
      period: ctx.period,
      basis: ctx.basis,
      span: ctx.span,
      publish: () => ctx.publish(),
      firstShown: () => {
        const list = chart.getDataList();
        return list.length ? list[Math.max(0, chart.getVisibleRange().from)].date : null;
      },
      snapshot: () => chart.getConvertPictureUrl(true, 'png', color('bg')),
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
        ctx.publish();
      },
      compare: c => {
        comparing = c;
        applyCompare();
        ctx.applyAxis();
        ctx.refresh();
      }
    });

    function legendHtml(list, i) {
      const cmp = comparing ? chart.getIndicators({ id: 'fc-compare' })[0] : null;
      if (!cmp) return '';
      const base = list[Math.max(0, chart.getVisibleRange().from)];
      const value = cmp.result[i] ? cmp.result[i].cmp : undefined;
      const text = v => (typeof v === 'number' && base ? FC.pct(v / base.close - 1) : '—');
      return '<span data-legend="compare"><i>比較（自畫面第一根起）</i><span data-key="本股">本股 <b>' + text(list[i].close) + '</b></span>' +
        '<span data-key="' + esc(comparing.name) + '">' + esc(comparing.name) + ' <b style="color:' + cssColor(COMPARE_TOKEN) + '">' + text(value) + '</b></span></span>';
    }

    function dataset(list, range) {
      const fanMarks = chart.getOverlays({ groupId: FAN_GROUP });
      const cmp = comparing ? chart.getIndicators({ id: 'fc-compare' })[0] : null;
      const cmpPct = n => {
        const value = cmp && cmp.result[n] ? cmp.result[n].cmp : undefined;
        const base = list[Math.max(0, range.from)];
        return typeof value === 'number' && base ? String(Math.round((value / base.close - 1) * 1e4) / 100) : '';
      };
      return {
        fanMarks: String(fanMarks.length),
        fanRoom: fanMarks.length ? String(chart.getOffsetRightDistance() + 0.5 >= (fanH + 1) * chart.getBarSpace().bar) : '',
        fanStart: fanMarks.length ? String(fanMarks[0].points[0].value) : '',
        fanDay: fanMarks.length ? fanMarks[0].extendData.day : '',
        pastMarks: String(chart.getOverlays({ groupId: PAST_GROUP }).length),
        compareFirst: cmp ? cmpPct(Math.max(0, range.from)) : '',
        compareLast: cmp ? cmpPct(list.length - 1) : ''
      };
    }

    return {
      fc: fc,
      gap: gap,
      gapFor: gapFor,
      comparing: () => comparing,
      legendHtml: legendHtml,
      dataset: dataset
    };
  }

  global.TwpForecastView = { registerForecast: registerForecast, view: view };
})(window);
