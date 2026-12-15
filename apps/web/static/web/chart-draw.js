(function (global) {
  'use strict';

  const VERSION = 1;
  const FORMAT = 'twp-draw';
  const KEY_PREFIX = 'twp-draw-';
  const MAX_ITEMS = 500;
  const MAX_POINTS = 2000;
  const MAX_TEXT = 40;
  const MAX_HISTORY = 100;
  const BASES = { raw: '原始成交價', adjusted: '還原權息' };
  const DEFAULT_NOTE = '註記';

  const TOOLS = [
    { key: 'segment', label: '趨勢線', overlay: 'segment', points: 2 },
    { key: 'ray', label: '射線', overlay: 'rayLine', points: 2 },
    { key: 'extended', label: '延長線', overlay: 'straightLine', points: 2 },
    { key: 'horizontal', label: '水平線', overlay: 'horizontalStraightLine', points: 1 },
    { key: 'vertical', label: '垂直線', overlay: 'verticalStraightLine', points: 1 },
    { key: 'channel', label: '平行通道', overlay: 'parallelStraightLine', points: 3 },
    { key: 'fibonacci', label: '費波納契', overlay: 'fibonacciLine', points: 2 },
    { key: 'price', label: '價格線', overlay: 'priceLine', points: 1 },
    { key: 'brush', label: '筆刷', overlay: 'brush', points: 0 },
    { key: 'note', label: '文字註記', overlay: 'simpleAnnotation', points: 1, text: true },
    { key: 'rect', label: '矩形', overlay: 'twpRect', points: 2 },
    { key: 'measure', label: '區間量測', overlay: 'twpMeasure', points: 2 }
  ];
  const ACTIONS = [
    ['magnet', '磁吸'], ['lock', '鎖定'], ['hide', '隱藏'], ['undo', '復原'], ['redo', '重做'],
    ['remove', '刪除選取'], ['clear', '全部刪除'], ['export', '匯出'], ['import', '匯入']
  ];
  const TOGGLES = ['magnet', 'lock', 'hide'];

  const toolOf = key => TOOLS.find(t => t.key === key);
  const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;
  const finite = v => typeof v === 'number' && isFinite(v);
  const newId = () => 'd' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

  function cleanItem(raw) {
    if (!raw || typeof raw !== 'object') return null;
    const tool = toolOf(raw.tool);
    if (!tool || !BASES[raw.basis] || typeof raw.id !== 'string' || !/^[A-Za-z0-9_-]{1,40}$/.test(raw.id) || !Array.isArray(raw.points)) return null;
    const count = raw.points.length;
    if (tool.points ? count !== tool.points : count < 2 || count > MAX_POINTS) return null;
    const points = raw.points.map(p => (p && finite(p.t) && finite(p.v) ? { t: p.t, v: p.v } : null));
    if (points.includes(null)) return null;
    const item = { id: raw.id, tool: tool.key, basis: raw.basis, lib: typeof raw.lib === 'string' ? raw.lib.slice(0, 20) : '', points: points };
    if (tool.text) item.text = typeof raw.text === 'string' && raw.text.trim() ? raw.text.trim().slice(0, MAX_TEXT) : DEFAULT_NOTE;
    if (raw.basis === 'adjusted') item.adjustedTo = typeof raw.adjustedTo === 'string' && ISO_DATE.test(raw.adjustedTo) ? raw.adjustedTo : '';
    return item;
  }

  function cleanItems(list) {
    const seen = new Set();
    const valid = [];
    list.forEach(raw => {
      const item = cleanItem(raw);
      if (!item || seen.has(item.id)) return;
      seen.add(item.id);
      valid.push(item);
    });
    const items = valid.slice(-MAX_ITEMS);
    return { items: items, dropped: list.length - valid.length, over: valid.length - items.length };
  }

  function parseStore(text) {
    const empty = { items: [], locked: false, hidden: false, dropped: 0, over: 0, broken: false };
    if (text === null || text === undefined) return empty;
    let raw;
    try { raw = JSON.parse(text); } catch (e) { return Object.assign(empty, { broken: true }); }
    if (!raw || raw.v !== VERSION || !Array.isArray(raw.items)) return Object.assign(empty, { broken: true });
    const clean = cleanItems(raw.items);
    return { items: clean.items, locked: raw.locked === true, hidden: raw.hidden === true, dropped: clean.dropped, over: clean.over, broken: false };
  }

  const storeText = s => JSON.stringify({ v: VERSION, locked: s.locked, hidden: s.hidden, items: s.items });
  const exportText = (code, items) => JSON.stringify({ format: FORMAT, v: VERSION, code: code, exported_at: new Date().toISOString(), items: items }, null, 2);

  function parseImport(text, code) {
    let raw;
    try { raw = JSON.parse(text); } catch (e) { return { error: '這個檔案不是畫線匯出檔。' }; }
    if (!raw || raw.format !== FORMAT || raw.v !== VERSION || !Array.isArray(raw.items)) return { error: '這個檔案不是畫線匯出檔。' };
    if (raw.code !== code) return { error: '這個檔案是 ' + String(raw.code).slice(0, 12) + ' 的畫線，不是 ' + code + '。' };
    return cleanItems(raw.items);
  }

  function merge(items, incoming) {
    const ids = new Set(incoming.map(item => item.id));
    return items.filter(item => !ids.has(item.id)).concat(incoming).slice(-MAX_ITEMS);
  }

  function thin(points) {
    if (points.length <= MAX_POINTS) return points;
    const every = Math.ceil(points.length / (MAX_POINTS - 1));
    const kept = points.filter((p, i) => i % every === 0);
    return kept[kept.length - 1] === points[points.length - 1] ? kept : kept.concat([points[points.length - 1]]);
  }

  function measureText(from, to, bars) {
    const diff = to - from;
    const sign = diff > 0 ? '+' : '';
    const pct = from ? sign + (diff / from * 100).toFixed(2) + '%' : '—';
    return sign + diff.toFixed(2) + '（' + pct + '）' + bars + ' 根';
  }

  const box = (a, b) => ({ x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), width: Math.abs(b.x - a.x), height: Math.abs(b.y - a.y) });
  const label = (x, y, text) => ({
    type: 'text', ignoreEvent: true,
    attrs: { x: x, y: y, text: text, align: 'center', baseline: 'bottom' },
    styles: { color: global.TwpPrefs.color('on-accent'), size: 12, backgroundColor: global.TwpPrefs.color('draw'), borderColor: global.TwpPrefs.color('draw'), borderRadius: 2, paddingLeft: 4, paddingRight: 4, paddingTop: 2, paddingBottom: 2 }
  });

  function rectFigures(coordinates) {
    if (coordinates.length < 2) return [];
    return [{ type: 'rect', attrs: box(coordinates[0], coordinates[1]), styles: { style: 'stroke_fill', color: global.TwpPrefs.alpha('draw', 0.12), borderColor: global.TwpPrefs.color('draw'), borderSize: 1 } }];
  }

  function measureFigures(coordinates, points, barSpace) {
    if (coordinates.length < 2 || !points[1] || !finite(points[0].value) || !finite(points[1].value)) return [];
    const [a, b] = coordinates;
    const up = points[1].value >= points[0].value;
    const bars = barSpace > 0 ? Math.round(Math.abs(b.x - a.x) / barSpace) : 0;
    return [
      { type: 'rect', attrs: box(a, b), styles: { style: 'fill', color: global.TwpPrefs.alpha(up ? 'up' : 'down', 0.18) } },
      label((a.x + b.x) / 2, Math.min(a.y, b.y) - 4, measureText(points[0].value, points[1].value, bars))
    ];
  }

  const toolsHtml = () => '<div class="tech-draw-tools" id="tech-draw-tools" role="toolbar" aria-label="畫線工具" aria-orientation="vertical">' +
    TOOLS.map(t => '<button type="button" data-draw-tool="' + t.key + '" aria-pressed="false">' + t.label + '</button>').join('') + '</div>';
  const barHtml = () => '<div class="tech-bar tech-draw-bar" id="tech-draw-bar" role="toolbar" aria-label="畫線">' +
    '<button type="button" class="ghost tech-draw-menu" id="tech-draw-menu" aria-expanded="false" aria-controls="tech-draw-tools">畫線工具</button>' +
    ACTIONS.map(([key, text]) => '<button type="button" class="ghost" data-draw-act="' + key + '"' + (TOGGLES.includes(key) ? ' aria-pressed="false"' : '') + '>' + text + '</button>').join('') +
    '<input type="text" id="tech-draw-text" maxlength="' + MAX_TEXT + '" placeholder="註記文字" aria-label="註記文字">' +
    '<input type="file" id="tech-draw-file" accept="application/json,.json" hidden></div>' +
    '<p class="note" id="tech-draw-note" role="status" hidden></p>';

  function controller(o) {
    const key = KEY_PREFIX + o.code;
    const loaded = parseStore(o.read(key));
    const state = { items: loaded.items, locked: loaded.locked, hidden: loaded.hidden, magnet: false, tool: '', selected: '' };
    const past = [];
    const future = [];
    let message = loaded.broken ? '這檔的畫線資料損壞，讀不出來，已從空白開始。' : [
      loaded.dropped ? '有 ' + loaded.dropped + ' 條畫線資料損壞，已略過。' : '',
      loaded.over ? '超過 ' + MAX_ITEMS + ' 條上限，最舊的 ' + loaded.over + ' 條沒有載入。' : ''
    ].join('');
    let cancel = null;

    const shown = () => state.items.filter(item => item.basis === o.basis());
    const q = selector => o.pane.querySelector(selector);

    function paint() {
      o.pane.querySelectorAll('[data-draw-tool]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.drawTool === state.tool)));
      const pressed = { magnet: state.magnet, lock: state.locked, hide: state.hidden };
      Object.keys(pressed).forEach(k => q('[data-draw-act="' + k + '"]').setAttribute('aria-pressed', String(pressed[k])));
      q('[data-draw-act="undo"]').disabled = !past.length;
      q('[data-draw-act="redo"]').disabled = !future.length;
      q('[data-draw-act="remove"]').disabled = !state.selected || state.hidden;
      q('[data-draw-act="clear"]').disabled = !shown().length || state.hidden;
      q('[data-draw-act="export"]').disabled = !state.items.length;
      const others = state.items.length - shown().length;
      const other = o.basis() === 'raw' ? 'adjusted' : 'raw';
      const current = o.adjustedTo();
      const stale = current ? shown().filter(item => item.basis === 'adjusted' && item.adjustedTo !== current).length : 0;
      const text = [
        message,
        others ? '另有 ' + others + ' 條畫線畫在「' + BASES[other] + '」，切回該基準才會顯示。' : '',
        stale ? stale + ' 條還原權息畫線畫在 ' + current + ' 之前的還原基準下，之後又有除權息，位置可能偏移。' : ''
      ].filter(Boolean).join(' ');
      const note = q('#tech-draw-note');
      note.textContent = text;
      note.hidden = !text;
      o.publish();
    }

    function stop() {
      if (cancel) cancel();
      cancel = null;
      state.tool = '';
    }

    function render() {
      stop();
      if (!shown().some(item => item.id === state.selected)) state.selected = '';
      o.render(shown(), { locked: state.locked, hidden: state.hidden, magnet: state.magnet });
      paint();
    }

    function save() {
      try {
        o.write(key, storeText(state));
        return true;
      } catch (e) {
        message = '瀏覽器的儲存空間不夠，這次的畫線沒有存起來。';
        return false;
      }
    }

    function commit(items) {
      past.push(state.items);
      if (past.length > MAX_HISTORY) past.shift();
      future.length = 0;
      state.items = items;
      message = '';
      const saved = save();
      render();
      return saved;
    }

    function step(from, to) {
      if (!from.length) return;
      to.push(state.items);
      state.items = from.pop();
      message = '';
      save();
      render();
    }

    function pick(toolKey) {
      const same = state.tool === toolKey;
      stop();
      if (!same) {
        if (state.hidden) { state.hidden = false; save(); render(); }
        const tool = toolOf(toolKey);
        state.tool = tool.key;
        const text = q('#tech-draw-text').value.trim().slice(0, MAX_TEXT) || DEFAULT_NOTE;
        cancel = o.start(tool, { magnet: state.magnet }, tool.text ? text : undefined);
      }
      paint();
    }

    function drawn(points, onPrice) {
      const tool = toolOf(state.tool);
      cancel = null;
      state.tool = '';
      const item = tool && cleanItem({
        id: newId(), tool: tool.key, basis: o.basis(), adjustedTo: o.adjustedTo(), lib: o.lib, points: thin(points),
        text: tool.text ? q('#tech-draw-text').value : undefined
      });
      if (!onPrice) message = '畫線只能畫在價格圖上，畫在副圖的這條沒有存起來。';
      else if (state.items.length >= MAX_ITEMS) message = '這檔已有 ' + MAX_ITEMS + ' 條畫線，請先刪掉一些再畫。';
      else if (item) { commit(state.items.concat([item])); return; }
      else message = '這條畫線沒有畫完整，沒有存起來。';
      paint();
    }

    function moved(id, points) {
      const at = state.items.findIndex(item => item.id === id);
      if (at < 0) return;
      const item = cleanItem(Object.assign({}, state.items[at], { points: points }));
      if (!item || JSON.stringify(item.points) === JSON.stringify(state.items[at].points)) return;
      commit(state.items.map((old, i) => (i === at ? item : old)));
    }

    function select(id) {
      state.selected = id;
      paint();
    }

    function toggle(name) {
      stop();
      if (name === 'magnet') state.magnet = !state.magnet;
      else if (name === 'lock') state.locked = !state.locked;
      else state.hidden = !state.hidden;
      save();
      render();
    }

    function download() {
      const link = global.document.createElement('a');
      link.href = global.URL.createObjectURL(new global.Blob([exportText(o.code, state.items)], { type: 'application/json' }));
      link.download = 'twp-draw-' + o.code + '.json';
      link.click();
      global.setTimeout(() => global.URL.revokeObjectURL(link.href), 0);
    }

    function receive(text) {
      const result = parseImport(text, o.code);
      if (result.error) { message = result.error; paint(); return; }
      const next = merge(state.items, result.items);
      const cut = state.items.filter(item => !result.items.some(i => i.id === item.id)).length + result.items.length - next.length;
      if (!commit(next)) { paint(); return; }
      message = '匯入 ' + result.items.length + ' 條畫線' + (result.dropped ? '，' + result.dropped + ' 條損壞已略過' : '') +
        (cut ? '，最舊的 ' + cut + ' 條因超過 ' + MAX_ITEMS + ' 條上限被移除' : '') + '。';
      paint();
    }

    function act(name) {
      if (TOGGLES.includes(name)) toggle(name);
      else if (name === 'undo') { stop(); step(past, future); }
      else if (name === 'redo') { stop(); step(future, past); }
      else if (name === 'remove' && state.selected) commit(state.items.filter(item => item.id !== state.selected));
      else if (name === 'clear') commit(state.items.filter(item => item.basis !== o.basis()));
      else if (name === 'export') download();
      else if (name === 'import') q('#tech-draw-file').click();
    }

    o.pane.addEventListener('click', e => {
      const b = e.target.closest('button');
      if (!b || !o.pane.contains(b)) return;
      if (b.dataset.drawTool) pick(b.dataset.drawTool);
      else if (b.dataset.drawAct) act(b.dataset.drawAct);
      else if (b.id === 'tech-draw-menu') {
        const open = q('#tech-draw-tools').classList.toggle('open');
        b.setAttribute('aria-expanded', String(open));
      }
    });
    const onStorage = e => {
      if (e.key !== key) return;
      const fresh = parseStore(e.newValue);
      stop();
      Object.assign(state, { items: fresh.items, locked: fresh.locked, hidden: fresh.hidden });
      past.length = 0;
      future.length = 0;
      message = '另一個分頁改了這檔的畫線，已重新載入；復原紀錄已清空。';
      render();
    };
    global.addEventListener('storage', onStorage);

    o.pane.addEventListener('change', e => {
      if (e.target.id !== 'tech-draw-file' || !e.target.files.length) return;
      const input = e.target;
      input.files[0].text().then(receive, () => { message = '讀不到這個檔案。'; paint(); }).finally(() => { input.value = ''; });
    });

    return {
      render: render,
      paint: paint,
      destroy: () => global.removeEventListener('storage', onStorage),
      drawn: drawn,
      moved: moved,
      select: select,
      dataset: () => ({
        drawings: String(state.items.length),
        drawTool: state.tool,
        drawLocked: String(state.locked),
        drawHidden: String(state.hidden),
        drawMagnet: String(state.magnet)
      })
    };
  }

  global.TwpDraw = {
    VERSION: VERSION,
    TOOLS: TOOLS,
    toolOf: toolOf,
    cleanItem: cleanItem,
    parseStore: parseStore,
    parseImport: parseImport,
    merge: merge,
    measureText: measureText,
    thin: thin,
    rectFigures: rectFigures,
    measureFigures: measureFigures,
    toolsHtml: toolsHtml,
    barHtml: barHtml,
    controller: controller
  };
})(window);
