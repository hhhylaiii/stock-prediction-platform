(function (global) {
  'use strict';

  const { esc } = global.TwpChartTheme;
  const { has, md } = global.TwpTechnicalCharts;

  const MARKS = { buy: '預計買進', backup: '遞補', sell: '預計賣出', skip: '這次不買' };
  const DUE = { check: '檢查沒過，綜合分數不到 90% 或沒有分數', cap: '滿 20 日', stop: '等待賣出，碰到停損但賣不掉', delisted: '下市' };
  const LEFT = { check: '檢查沒過', cap: '滿 20 日', stop: '盤中碰到停損', gap: '開盤跌破停損', delisted: '下市' };
  const WITHOUT_LIST = ['running', 'failed', 'stale'];

  const int = x => Number(x).toLocaleString('en-US');
  const points = x => has(x) ? (Math.floor(Math.round(x * 1000000) / 1000) / 10).toFixed(1) : '—';
  const label = row => esc(row.stock_id + ' ' + (row.name || '—'));
  const nameHtml = row => '<a class="t-name" href="#stock-' + encodeURIComponent(row.stock_id) + '"><span class="muted">' + esc(row.stock_id) + '</span> ' + esc(row.name || '—') + '</a>';
  const note = (text, cls) => '<p class="note' + (cls ? ' ' + cls : '') + '">' + text + '</p>';

  const newHtml = row => row.is_new ? '<span class="t-mark new">新進榜</span>' : '';
  const planHtml = row => MARKS[row.plan] ? '<span class="t-mark ' + row.plan + '">' + MARKS[row.plan] + '</span>' : '';

  function noBuyText(code, limits) {
    switch (code) {
      case 'no_scores': return '不買，這天沒有分數';
      case 'full': return '不買，' + int(limits.slots) + ' 個部位已滿';
      case 'held': return '不買，前 ' + int(limits.looked_at) + ' 名都已持有';
      default: return '不買，沒有排得出名次的候選股';
    }
  }

  const each = (rows, small) => '<ul>' + rows.map(row => '<li>' + nameHtml(row) + '<span class="faint">' + esc(small(row)) + '</span></li>').join('') + '</ul>';
  const line = (cls, title, body) => '<div class="t-do ' + cls + '"><dt>' + title + '</dt><dd>' + body + '</dd></div>';

  const place = row => '候補 ' + int(row.buy_order);
  const again = row => row.same_day ? '，賣出後同一天買回' : '';
  const due = row => (DUE[row.reason] || row.reason) + (row.sell_due_since ? '，' + md(row.sell_due_since) + ' 起待賣' : '');
  function left(row) {
    const why = LEFT[row.reason] || row.reason;
    if (row.reason === 'delisted') return '下市，依最後收盤價結算';
    return row.waited > 0 ? '待賣 ' + int(row.waited) + ' 個交易日後在開盤賣出，原因：' + (row.reason === 'stop' ? '碰到停損' : why) : why;
  }

  function roomText(book, limits) {
    const free = limits.slots - book.kept;
    return '空位 ' + int(free) + ' 個' + (free > limits.entries ? '，每天最多買 ' + int(limits.entries) + ' 檔' : '');
  }

  function backupsHtml(book, limits) {
    const turns = book.backups.map((row, i) => Object.assign({ far: row.after > i + 1 }, row));
    const body = turns.length ? each(turns, row => place(row) + (row.far ? '，前面要有 ' + int(row.after) + ' 檔不能買' : '') + again(row)) : '前 ' + int(limits.shown) + ' 名裡沒有';
    return line('backups', '遞補<span class="faint">前面有股票不能買時才輪到</span>', body);
  }

  const codes = rows => rows.map(row => row.stock_id).join();
  const said = rows => rows.map(label).join('、');

  function fullHtml(books, limits) {
    const main = books.discounted, full = books.full;
    if (codes(main.buys) === codes(full.buys) && codes(main.sells.slice().sort(byCode)) === codes(full.sells.slice().sort(byCode))) return '';
    return note('全額那本預計不同：買進 ' + (full.buys.length ? said(full.buys) : esc(noBuyText(full.no_buy, limits))) + '；賣出 ' + (full.sells.length ? said(full.sells) : '沒有') + '。', 't-full-plan');
  }

  const byCode = (a, b) => a.stock_id < b.stock_id ? -1 : 1;

  function filledHtml(plan) {
    if (!plan.filled) return plan.opened ? note('這個開盤已經過了，實際買賣要等下一個早上記帳。', 't-unbooked') : '';
    const { buys, sells } = plan.filled;
    return '<dl class="t-plan t-filled">' + line('bought', '實際買進<span class="faint">' + md(plan.filled.trade_date) + ' 已記帳</span>', buys.length ? each(buys, () => '') : '沒有') +
      line('sold', '實際賣出', sells.length ? each(sells, left) : '沒有') + '</dl>';
  }

  function planPart(d, limits) {
    if (d.state === 'missing') return '<p class="t-none">這天沒有清單，沒有動作可以列。</p>';
    if (d.state === 'not_started') return '<p class="t-none">第一份清單寫好後會列在這裡。</p>';
    if (!d.plan) return '<p class="t-none">' + md(d.expected_date) + ' 的清單還沒有寫好，還不知道會買賣什麼。</p>';
    const book = d.plan.books.discounted;
    const buys = book.buys.length ? each(book.buys, row => place(row) + again(row)) : esc(noBuyText(book.no_buy, limits));
    return '<p class="sub">照規則推算折扣加滑價那本影子帳本的動作，研究紀錄，不是投資建議。</p>' +
      '<dl class="t-plan">' + line('buys', '預計買進' + (book.buys.length ? '<span class="faint">' + roomText(book, limits) + '</span>' : ''), buys) +
      line('sells', '預計賣出', book.sells.length ? each(book.sells, due) : '沒有') + (book.buys.length ? backupsHtml(book, limits) : '') + '</dl>' +
      filledHtml(d.plan) + fullHtml(d.plan.books, limits) +
      (d.backfilled ? note('這是補記的清單，開盤前沒有這份清單。', 't-late') : '') +
      note('開盤前推算。持股開盤跳空跌破停損時會多出空位，可能多買，每天仍最多 ' + int(limits.entries) + ' 檔；預計賣的賣不掉會少買；停牌或開盤漲停的買不到；持股停牌或開盤漲停時，後面的名次往前移，也可能多買。盤中碰到停損也會賣，不會先列在預計賣出。', 't-caveat');
  }

  function comparedText(d, limits) {
    const always = '前 ' + int(limits.looked_at) + ' 名每天都會有，不代表每天都該買。';
    if (!d.compared) return always + '這是第一份有分數的清單，沒有更早的可以比，不標新進榜。';
    const skipped = d.compared.date === d.compared.previous ? '' : '（' + md(d.compared.previous) + ' 沒有分數，往前找到這一天）';
    return always + '新進榜是和 ' + md(d.compared.date) + ' 收盤的前 ' + int(limits.looked_at) + ' 名比' + skipped + '，只是顯示用的比較，沒有單獨回測過，買賣規則也不用它。';
  }

  function topPart(d, limits) {
    if (!d.signal_date) return '';
    const rows = d.candidates.filter(row => row.buy_order <= limits.looked_at);
    const title = '<h3 class="t-sub t-later">前 ' + int(limits.looked_at) + ' 名（' + md(d.signal_date) + ' 收盤）</h3>';
    if (!rows.length) return title + '<p class="t-none">' + (d.scored_count ? '這天沒有排得出名次的候選股。' : '這天沒有分數，沒有前 ' + int(limits.looked_at) + ' 名。') + '</p>';
    const held = row => row.held ? '<span class="t-mark kept">持有中</span>' : '';
    return title + '<ol class="t-top">' + rows.map(row => '<li data-stock="' + esc(row.stock_id) + '"><span class="t-order">' + int(row.buy_order) + '</span>' + nameHtml(row) + '<span class="t-marks">' + newHtml(row) + planHtml(row) + held(row) + '</span><span class="t-points">' + points(row.rank_pct) + '</span></li>').join('') + '</ol>' +
      note(comparedText(d, limits) + '右邊是綜合分數。', 't-compared');
  }

  function titleText(d, asked) {
    if (d.state === 'missing') return (asked ? md(asked) : '這天') + ' 沒有清單';
    if (d.state === 'not_started') return '下一個交易日的動作';
    if (WITHOUT_LIST.includes(d.state)) return md(d.expected_date) + ' 收盤的清單還沒有寫好';
    const days = md(d.signal_date) + ' 收盤的資料，' + md(d.trade_date) + ' 開盤用';
    if (!d.plan) return days;
    return d.plan.opened ? days + '（這個開盤已經過了）' : '下一個交易日：' + days;
  }

  function html(d, asked, limits) {
    const old = WITHOUT_LIST.includes(d.state) && d.signal_date;
    return '<h2 id="technical-next-title">' + esc(titleText(d, asked)) + '</h2>' + planPart(d, limits) +
      (old ? '<p class="t-old">下面是舊的：' + md(d.signal_date) + ' 收盤的資料，' + md(d.trade_date) + ' 開盤用。</p>' : '') + topPart(d, limits);
  }

  const FILTERS = [['all', '全部', () => true], ['buy', '預計買進', row => row.plan === 'buy'], ['new', '新進榜', row => row.is_new]];

  function filtersHtml(d, chosen) {
    const shown = FILTERS.filter(([key]) => key !== 'buy' || d.plan);
    return '<div class="seg t-filter" role="group" aria-label="篩選候選">' + shown.map(([key, name]) => '<button type="button" data-filter="' + key + '" aria-pressed="' + (key === chosen) + '">' + name + '</button>').join('') + '</div>';
  }

  function filtered(d, chosen, limits) {
    const rows = d.candidates.filter(FILTERS.find(([key]) => key === chosen)[2]);
    if (rows.length) return { rows, empty: '' };
    if (chosen === 'buy') return { rows, empty: noBuyText(d.plan.books.discounted.no_buy, limits) + '。' };
    return { rows, empty: d.compared ? '沒有新進榜。' : '這是第一份有分數的清單，不標新進榜。' };
  }

  global.TwpTechnicalNext = { html, newHtml, planHtml, filtersHtml, filtered, nameHtml, points, int };
})(window);
