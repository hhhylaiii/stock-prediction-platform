(function (global) {
  'use strict';

  const { esc } = global.TwpChartTheme;
  const { LEVELS, swatch, candles, drawLines, has, md } = global.TwpTechnicalCharts;
  const { newHtml, planHtml, filtersHtml, filtered, nameHtml, points, int, html: nextHtml } = global.TwpTechnicalNext;
  const el = id => document.getElementById(id);
  const byId = { state: el('technical-state'), next: el('technical-next'), live: el('technical-live'), backtest: el('technical-backtest'), holdings: el('technical-holdings'), candidates: el('technical-candidates') };
  let token = 0;
  let performanceToken = 0;

  const TAGS = { long_black: '急跌長黑', uptrend_pullback: '多頭回檔', volume_surge: '爆量上漲' };
  const WAITED_FOR = { 'twse.daily_price': '上市日行情', 'twse.dividend_event': '上市除權息', 'tpex.daily_price': '上櫃日行情', 'tpex.dividend_event': '上櫃除權息', 'missing_values.daily_price': '有一個市場過半股票沒有價格' };
  const FAILURES = {
    prices_incomplete: '那天的行情還沒到齊',
    timeout: '跑太久，超過時間上限',
    lock_busy: '其他研究工作正在跑，這次讓開',
    model_missing: '模型檔不見了',
    model_changed: '模型檔和紀錄不符',
    concurrent: '背景工作設定不是單一行程，拒絕執行',
    late: '輪到時已經太晚，沒有開始',
    not_queued: '早上流程沒能排入這項工作',
    error: '發生未預期的錯誤',
    interrupted: '執行中斷',
    morning: '早上流程沒跑完'
  };
  const FIT_ENDED = { refused: '新模型沒通過機械檢查，當月不再試', skipped: '當月前 5 個交易日都沒完成，當月不再試' };
  const STEPS = { features: '特徵', recent_features: '近期特徵', labels: 'label', coverage: '特徵覆蓋率檢查', predict: '產出預測', monitor: '模型監控', shadow: '持有規則影子帳本', promote: '自動換模', rebuild: '研究資料重建', rebuild_covered: '研究資料重建' };
  const SELL_REASONS = { check: '檢查沒過', cap: '滿 20 日', stop: '碰到停損但當天賣不掉', delisted: '下市' };
  const EXIT_REASONS = { check: '檢查沒過', cap: '滿 20 日', stop: '停損', gap: '開盤跌破停損', delisted: '下市' };
  const BOOKS = [['discounted', '折扣加滑價'], ['full', '全額']];

  const signOf = x => x > 0 ? '+' : x < 0 ? '−' : '';
  const pct = (x, digits) => has(x) ? signOf(x) + Math.abs(x * 100).toFixed(digits === undefined ? 1 : digits) + '%' : '—';
  const plain = (x, digits) => has(x) ? (x * 100).toFixed(digits === undefined ? 1 : digits) + '%' : '—';
  const score = x => has(x) ? points(x) + '%' : '—';
  const price = x => has(x) ? x.toLocaleString('en-US', { minimumFractionDigits: x < 500 ? 2 : 0, maximumFractionDigits: 2 }) : '—';
  const colored = x => !has(x) || x === 0 ? pct(x) : '<span style="color:var(--' + (x > 0 ? 'up' : 'down') + ')">' + pct(x) + '</span>';
  const errorBox = err => '<div class="error" role="alert">' + esc(err && err.message ? err.message : '發生錯誤。') + '</div>';
  const note = (text, cls) => '<p class="note' + (cls ? ' ' + cls : '') + '">' + text + '</p>';
  const placeholder = text => '<p class="placeholder">' + text + '</p>';

  function failureText(d) {
    const said = saidOf(d.reason, d.missing);
    const step = d.reason === 'morning' && d.failed_step ? '，停在「' + (STEPS[d.failed_step] || d.failed_step) + '」' : '';
    return md(d.expected_date) + ' 的清單沒有寫成：' + said + step + '。' + stuckText(d.failed_on, d.expected_date) + '下一個早上會再試。';
  }

  function saidOf(reason, missing) {
    const names = (Array.isArray(missing) ? missing : []).map(name => WAITED_FOR[name]).filter(Boolean);
    return (FAILURES[reason] || FAILURES.error) + (names.length ? '（' + names.join('、') + '）' : '');
  }

  function stuckText(failed, day) {
    if (!failed || failed === day) return '';
    return '補跑停在 ' + md(failed) + '，那天寫成後才會接著寫後面的日子。';
  }

  const took = d => typeof d.seconds === 'number' ? '，' + d.seconds.toFixed(1) + ' 秒' : '';

  function runDone(d, fit) {
    if (fit) return '完成' + (d.first_signal ? '，新模型從 ' + d.first_signal + ' 起使用' : '') + took(d);
    const last = (d.notes || []).slice(-1)[0];
    return '完成' + (last ? '，候選池 ' + int(last.pool) + ' 檔，有綜合分數 ' + int(last.scored) + ' 檔' : '') + (d.backfilled ? '，開盤後才補記' : '') + took(d);
  }

  function runState(check, day) {
    const d = check.detail || {}, fit = check.check_name === 'research_technical_fit';
    if (check.severity === 'info') return ['', [runDone(d, fit)]];
    if (d.reason === 'started') {
      if (Date.parse(d.ends_by) >= Date.now()) return ['idle', ['執行中']];
      return ['warn', ['執行中斷，沒有記下結果。' + (fit ? '新模型有沒有換上，看技術選股頁的模型訓練日。' : '清單有沒有寫成，看技術選股頁；下一次執行會更新這筆紀錄。')]];
    }
    if (fit && FIT_ENDED[d.reason]) return ['warn', [FIT_ENDED[d.reason] + '，沿用舊模型。']];
    return ['warn', ['沒有完成：' + saidOf(d.reason, d.missing) + '。' + (fit ? '沿用舊模型；還在當月前 5 個交易日內的話，下一個早上會再試。' : stuckText(d.failed, day) + '下一個早上會再試。')]];
  }

  function stateText(d, asked) {
    switch (d.state) {
      case 'missing': return (asked ? md(asked) : '這天') + ' 沒有清單。';
      case 'not_started': return d.starts_on ? '還沒開始：第一個訊號日是 ' + d.starts_on + '，那天的清單寫好後會出現在這裡。' : '還沒上線：技術分數的模型還沒建立。';
      case 'empty': return md(d.signal_date) + (d.pool_count === 0 ? ' 沒有符合條件的候選股，' : ' 平台沒有 5 日預測，') + md(d.trade_date) + ' 不買也不檢查；停損與滿 20 日照常。';
      case 'running': return md(d.expected_date) + (d.reason === 'started' ? ' 的清單正在產生，完成後會更新。' : ' 的清單還沒開始寫，等今天早上的工作跑到這一步。');
      case 'failed': return failureText(d);
      case 'stale': return d.reason === 'list_missing' ? md(d.expected_date) + ' 有完成紀錄，但找不到清單。' : md(d.expected_date) + ' 的清單過期未寫入，也沒有執行紀錄。';
      default: return '';
    }
  }

  function stateHtml(d, asked) {
    const text = stateText(d, asked);
    const old = ['running', 'failed', 'stale'].includes(d.state);
    const shown = !old ? '' : d.signal_date ? '下面是上一份成功的清單（' + md(d.signal_date) + ' 收盤後，' + md(d.trade_date) + ' 開盤用）。' : '還沒有任何一份清單。';
    const banner = text ? '<div class="t-banner ' + d.state + '" role="status">' + esc(text + shown) + '</div>' : '';
    if (!d.signal_date) return banner;
    const model = d.model ? '；技術分數模型訓練到 ' + esc(d.model.trained_to) : '';
    return banner + '<p class="sub t-list-day">' + esc(d.signal_date) + ' 收盤後的清單，' + md(d.trade_date) + ' 開盤用。候選池 ' + int(d.pool_count) + ' 檔，有綜合分數 ' + int(d.scored_count) + ' 檔' + model + '。</p>' +
      (d.backfilled ? note('這份清單過了原訂的開盤時間才補記，算法相同。', 'backfilled') : '');
  }

  const tagsHtml = tags => (tags || []).map(tag => '<span class="t-tag">' + esc(TAGS[tag] || tag) + '</span>').join('');

  function levelsHtml(row, labels, dates) {
    return '<dl class="t-levels">' + LEVELS.filter(level => level[0] !== 'entry_price' || has(row.entry_price)).map(([field, label, color, dash]) => {
      const day = dates && row[field + '_date'] ? '<span class="faint"> ' + md(row[field + '_date']) + '</span>' : '';
      return '<div><dt>' + swatch(color, dash) + (labels[field] || label) + '</dt><dd>' + price(row[field]) + day + (has(row[field + '_pct']) ? ' <span class="faint">' + pct(row[field + '_pct']) + '</span>' : '') + '</dd></div>';
    }).join('') + '</dl>';
  }

  function candidateHtml(row, d) {
    const own = Object.assign({}, row, { target_ref_pct: row.target_pct });
    return '<article class="t-card" data-stock="' + esc(row.stock_id) + '"><header><span class="t-order">候補 ' + int(row.buy_order) + '</span>' + nameHtml(row) + (row.held ? '<span class="t-tag held">持有中</span>' : '') + newHtml(row) + planHtml(row) + tagsHtml(row.tags) + '<span class="t-score combined">綜合分數 ' + points(row.rank_pct) + '</span></header>' +
      candles(row, row.stock_id) +
      levelsHtml(own, {}, true) +
      '<p class="t-scores faint">進場參考 ' + price(row.entry_ref) + '（' + md(row.base_date) + ' 收盤）。候選池內百分位：技術 ' + score(row.tech_pct) + '、平台 5 日 ' + score(row.platform_pct) + '；平台在全部可交易股票內 ' + score(row.platform_pct_universe) + '。' + (d.first_check_date && !row.held ? md(d.trade_date) + ' 買進的話，第一次檢查 ' + md(d.first_check_date) + '。' : '') + '</p></article>';
  }

  function nextText(row, tradeDate) {
    if (row.next_action === 'sell') {
      const since = row.sell_due_since ? '，' + md(row.sell_due_since) + ' 起待賣' : '';
      return md(tradeDate) + ' 開盤賣：' + (SELL_REASONS[row.reason] || row.reason) + since;
    }
    const day = md(row.next_check_date);
    if (row.next_check_kind === 'cap') return '續抱，' + day + ' 滿 20 日賣出';
    return '續抱，' + '下次檢查' + (row.check_deferred ? '最早 ' : ' ') + day;
  }

  function holdingHtml(row, d) {
    const last = row.next_action !== 'sell' && row.last_exit_date ? '，最晚 ' + md(row.last_exit_date) + ' 賣出' : '';
    return '<article class="t-card" data-stock="' + esc(row.stock_id) + '"><header>' + nameHtml(row) + (row.in_full ? '' : '<span class="t-tag only">全額那本沒有</span>') + tagsHtml(row.tags) + '<span class="t-score">' + colored(row.return_pct) + '</span></header>' +
      '<p class="t-next' + (row.next_action === 'sell' ? ' sell' : '') + '">' + esc(nextText(row, d.trade_date)) + '</p>' +
      candles(row, row.stock_id) + levelsHtml(row, {}, false) +
      '<p class="t-scores faint">' + md(row.entry_date) + ' 進場，已過 ' + int(row.days_held) + ' 個交易日' + last + '。' + (row.last_price_date ? md(row.last_price_date) + ' ' : '') + '收盤 ' + price(row.last_price) + '，' + (has(row.rank_pct) ? '綜合分數 ' + points(row.rank_pct) : '沒有綜合分數') + '。</p></article>';
  }

  function renderHoldings(d) {
    const rows = d.holdings || [], only = d.full_only || [];
    const extra = only.length ? note('全額那本另外持有：' + only.map(row => esc(row.stock_id + ' ' + (row.name || '—'))).join('、') + '。', 'full-only') : '';
    byId.holdings.innerHTML = !d.signal_date ? placeholder('還沒有持有紀錄。') :
      (rows.length ? '<div class="t-cards">' + rows.map(row => holdingHtml(row, d)).join('') + '</div>' : placeholder('目前沒有持有的股票。')) + extra;
  }

  function renderCandidates(d, limits, chosen) {
    if (!d.candidates.length) { byId.candidates.innerHTML = placeholder(d.signal_date ? '這份清單沒有候選股。' : '還沒有清單。'); return; }
    const { rows, empty } = filtered(d, chosen, limits);
    byId.candidates.innerHTML = filtersHtml(d, chosen) + (empty ? placeholder(esc(empty)) : '<div class="t-cards">' + rows.map(row => candidateHtml(row, d)).join('') + '</div>');
    byId.candidates.querySelectorAll('[data-filter]').forEach(button => button.addEventListener('click', () => {
      renderCandidates(d, limits, button.dataset.filter);
      byId.candidates.querySelector('[data-filter="' + button.dataset.filter + '"]').focus();
    }));
  }

  const RESULT_ROWS = [['報酬', book => colored(book.return)], ['最大回撤', book => pct(book.max_drawdown)]];
  const DETAIL_ROWS = [['一年換手率（一年 245 天）', book => has(book.turnover) ? book.turnover.toFixed(1) + ' 倍' : '—'], ['勝率（已出場）', book => plain(book.win_rate)],
    ['平均每筆損益（已扣成本）', book => pct(book.avg_net, 2)], ['已出場／還沒出場', book => has(book.closed) ? int(book.closed) + '／' + int(book.open) + ' 檔' : '—'], ['停損次數', book => has(book.stops) ? int(book.stops) : '—']];

  function table(cls, columns, rows) {
    return '<div class="scroll"><table class="t-table ' + cls + '"><thead><tr><th></th>' + columns.map(([name]) => '<th>' + name + '</th>').join('') + '</tr></thead><tbody>' +
      rows.map(([label, cell]) => '<tr><th>' + label + '</th>' + columns.map(([, book]) => '<td>' + cell(book) + '</td>').join('') + '</tr>').join('') + '</tbody></table></div>';
  }

  const folded = (id, title, body) => '<details class="history" id="' + id + '"><summary>' + title + '</summary>' + body + '</details>';

  function dailyTable(days, series) {
    return '<details class="history"><summary>每日淨值</summary><div class="scroll"><table class="t-table"><thead><tr><th>日期</th>' + series.map(line => '<th>' + line.name + '</th>').join('') + '</tr></thead><tbody>' +
      days.map((day, i) => '<tr><th>' + day + '</th>' + series.map(line => '<td>' + (has(line.values[i]) ? line.values[i].toFixed(4) : '—') + '</td>').join('') + '</tr>').reverse().join('') + '</tbody></table></div></details>';
  }

  function indexNote(points) {
    const first = points[0], last = points[points.length - 1];
    if (!has(first.value)) return '大盤含息在 ' + md(first.date) + ' 沒有收盤，沒有起點可以比，這一欄先不顯示。';
    return has(last.value) ? '' : '大盤含息 ' + md(last.date) + ' 的收盤還沒進來，報酬與回撤先不顯示，免得和帳本比到不同天。';
  }

  function renderLive(live) {
    if (!live.start) { byId.live.innerHTML = placeholder('還沒有上線後的成績，從第一個訊號日開始累積。'); return; }
    const days = live.index.points.map(point => point.date);
    const series = [
      { key: 'index', name: '大盤含息', color: 'var(--ink-3)', dash: '5 4', values: live.index.points.map(point => point.value) },
      { key: 'full', name: '全額', color: 'var(--draw)', values: live.books.full.points.map(point => point.value) },
      { key: 'discounted', name: '折扣加滑價', color: 'var(--model)', values: live.books.discounted.points.map(point => point.value) }
    ];
    const goal = int(live.target_days), short = live.signal_days < live.target_days, over = live.signal_days > live.target_days;
    const progress = (over ? '已滿 ' + goal + ' 個訊號日，目前第 ' + int(live.signal_days) + ' 個' : '第 ' + int(live.signal_days) + '／' + goal + ' 個訊號日') + '，從 ' + live.start + ' 起。' + (short ? '還不到 ' + goal + ' 天，數字不能下結論。' : '');
    const missing = indexNote(live.index.points);
    const moved = days.length > 1;
    const columns = [...BOOKS.map(([key, name]) => [name, live.books[key]]), ['大盤含息', live.index]];
    const chart = moved ? '<div class="legend">' + series.slice().reverse().map(line => '<span>' + swatch(line.color, line.dash) + line.name + '</span>').join('') + '</div><div class="chart" id="technical-lines"></div>' : '';
    byId.live.innerHTML = '<p class="sub t-progress">' + progress + (moved ? '' : '還沒有成交日，下一個交易日收盤後開始有淨值。') + '</p>' + table('t-results', columns, RESULT_ROWS) + (missing ? note(missing, 't-index-note') : '') +
      folded('technical-live-more', '上線後的明細', chart + table('t-more', columns, DETAIL_ROWS) + note('勝率與平均每筆損益只算已出場的，還沒出場的檔數列在旁邊。') + (moved ? dailyTable(days, series.slice().reverse()) : ''));
    const more = el('technical-live-more');
    more.addEventListener('toggle', () => { if (moved && more.open && !el('technical-lines').firstChild) drawLines(el('technical-lines'), days, series); });
  }

  const RUN_NAMES = { first: '第一次', second: '第二次' };

  function headlineText(b) {
    const run = b.runs.find(entry => entry.run === b.headline), book = run.books.discounted;
    const lost = book.behind.length ? '；' + book.behind.join('、') + ' 年輸給大盤' : '';
    return '折扣加滑價那本年化 ' + pct(book.annual) + '，最大回撤 ' + pct(book.max_drawdown) + '；同期大盤含息 ' + pct(b.index.annual) + '，最大回撤 ' + pct(b.index.max_drawdown) + lost + '。（' + RUN_NAMES[run.run] + '，兩次裡年化較低的那次）';
  }

  function backtestTable(b) {
    const columns = b.runs.flatMap(run => BOOKS.map(([key, name]) => [RUN_NAMES[run.run] + '<br>' + name, run.books[key]])).concat([['<br>大盤含息', b.index]]);
    const years = Object.keys(b.index.years).map(year => [year, book => pct(book.years[year]) + ((book.behind || []).includes(year) ? '<span class="t-behind">輸</span>' : '')]);
    return table('t-backtest', columns, [['年化', book => pct(book.annual)], ['最大回撤', book => pct(book.max_drawdown)], ...years,
      ['勝率', book => plain(book.win_rate)], ['賣出筆數', book => has(book.sales) ? int(book.sales) : '—'], ['停損次數', book => has(book.stops) ? int(book.stops) : '—']]);
  }

  function tagTable(b) {
    return '<div class="scroll"><table class="t-table t-tagstats"><thead><tr><th>標籤</th><th>筆數</th><th>天數</th><th>勝率</th><th>平均每筆損益</th><th>比候選池多</th><th>比同樣排名的股票多</th></tr></thead><tbody>' +
      b.tags.map(tag => '<tr><th>' + esc(TAGS[tag.tag] || tag.tag) + '</th><td>' + int(tag.trades) + '</td><td>' + int(tag.days) + '</td><td>' + plain(tag.net.discounted.win_rate) + '</td><td>' + pct(tag.net.discounted.mean, 2) + '</td><td>' + pct(tag.excess_pool, 2) + '</td><td>' + pct(tag.excess_rank, 2) + '</td></tr>').join('') + '</tbody></table></div>';
  }

  function sourceText(b) {
    return b.sources.map(source => RUN_NAMES[source.run] + '：' + source.folder + '，commit ' + source.commit.slice(0, 8) + '，prereg ' + source.prereg.slice(0, 8) + '，SHA256SUMS ' + source.sha256.SHA256SUMS.slice(0, 12)).join('；') + '。';
  }

  function renderBacktest(b) {
    const higher = b.runs.find(run => run.run !== b.headline);
    const scores = b.runs.map(run => RUN_NAMES[run.run] + '用' + run.scores + '的技術分數').join('，');
    const period = '訊號日 ' + b.period.first_signal + ' 到 ' + b.period.last_signal + '，估值到 ' + b.period.priced_to + '。「輸」是那年報酬低於大盤含息。' + scores + '，其餘完全相同；兩次用的是同一段行情，不是兩份獨立的證據。' + RUN_NAMES[higher.run] + '較高的原因沒有拆開，不能說平台的分數比較好。';
    const tags = '候選池裡有標籤的股票，隔天開盤買、固定抱 5 日的成績，不是清單或帳本的成績。訊號日 ' + b.tag_period.first_signal + ' 到 ' + b.tag_period.last_signal + '。勝率與平均每筆損益用折扣加滑價，已扣成本、逐筆平均；兩欄「多」未扣成本、逐日平均。「比同樣排名的股票多」才是標籤自己的貢獻：和同一天、平台排名也達到同樣門檻的股票比。兩次回測的標籤成績相同，因為標籤不用技術分數。';
    byId.backtest.innerHTML = '<p class="t-headline">' + esc(headlineText(b)) + '</p>' +
      folded('technical-runs', '回測對照表（兩次、兩本帳、逐年）', backtestTable(b) + note(esc(period))) +
      folded('technical-tags', '標籤的成績', tagTable(b) + note(esc(tags))) +
      folded('technical-sources', '回測的來源', note(esc(sourceText(b))));
  }

  async function loadSignals(mine, asked) {
    try {
      const { data, meta } = await global.TwpApi.get('technical/signals', { date: asked });
      if (mine !== token) return;
      byId.state.innerHTML = stateHtml(data, asked);
      byId.next.innerHTML = nextHtml(data, asked, meta);
      renderHoldings(data);
      renderCandidates(data, meta, 'all');
    } catch (err) {
      if (mine !== token) return;
      byId.state.innerHTML = errorBox(err);
      byId.next.innerHTML = '';
      byId.holdings.innerHTML = '';
      byId.candidates.innerHTML = '';
    }
  }

  async function loadPerformance(mine) {
    try {
      const { data } = await global.TwpApi.get('technical/performance');
      if (mine !== performanceToken) return;
      renderLive(data.live);
      renderBacktest(data.backtest);
    } catch (err) {
      if (mine === performanceToken) { byId.live.innerHTML = errorBox(err); byId.backtest.innerHTML = ''; }
    }
  }

  function exitText(trade) {
    const why = EXIT_REASONS[trade.exit_reason] || trade.exit_reason;
    if (trade.exit_reason === 'delisted') return '下市，依最後收盤價結算，沒有出場價';
    return trade.waited > 0 ? '待賣 ' + int(trade.waited) + ' 個交易日後賣出（原因：' + why + '），用當天開盤價，不是停損價' : why;
  }

  function tradesHtml(trades) {
    if (!trades.length) return '';
    const net = x => has(x) ? pct(x, 2) : '沒有買';
    return '<div class="scroll"><table class="t-table"><thead><tr><th>進場</th><th>進場價</th><th>出場</th><th>出場價</th><th>出場原因</th><th>報酬（折扣加滑價）</th><th>報酬（全額）</th></tr></thead><tbody>' +
      trades.map(t => '<tr><th>' + esc(t.entry_date) + '</th><td>' + price(t.entry_price) + '</td><td>' + esc(t.exit_date) + '</td><td>' + price(t.exit_price) + '</td><td>' + esc(exitText(t)) + '</td><td>' + net(t.net_discounted) + '</td><td>' + net(t.net_full) + '</td></tr>').join('') + '</tbody></table></div>' +
      note('報酬已扣成本。進出場價是各自當天的原始價，中間差除權息、費用與滑價，不能直接相除。');
  }

  function stockHtml(d) {
    const lines = [];
    if (d.position) lines.push('折扣加滑價那本持有中（' + md(d.position.entry_date) + ' 進場，未扣成本報酬 ' + pct(d.position.return_pct) + '）：' + nextText(d.position, d.trade_date) + '。');
    if (d.signal && d.signal.listed) lines.push('在 ' + md(d.signal_date) + ' 的候選清單，候補 ' + int(d.signal.buy_order) + '，綜合分數 ' + points(d.signal.rank_pct) + '。');
    const old = ['running', 'failed', 'stale'].includes(d.state) ? '清單是 ' + md(d.signal_date) + ' 的，不是最新一天。' : '';
    return '<h2>技術選股紀錄</h2><p class="sub">研究紀錄，不是投資建議。<a href="#technical">查看技術選股</a></p>' +
      (lines.length ? '<p class="t-stock-now">' + esc(lines.join('') + old) + '</p>' : '') + tradesHtml(d.trades);
  }

  async function stock(host, code) {
    try {
      const { data } = await global.TwpApi.get('stocks/' + encodeURIComponent(code) + '/technical');
      if (!host.isConnected || !(data.position || data.trades.length || (data.signal && data.signal.listed))) return;
      host.innerHTML = stockHtml(data);
      host.hidden = false;
    } catch (err) {
      if (host.isConnected) { host.innerHTML = '<h2>技術選股紀錄</h2>' + errorBox(err); host.hidden = false; }
    }
  }

  function load() {
    const mine = ++token;
    return Promise.all([loadSignals(mine, el('technical-date').value), loadPerformance(++performanceToken)]);
  }

  el('technical-date').addEventListener('change', event => loadSignals(++token, event.target.value));
  el('technical-latest').addEventListener('click', () => { el('technical-date').value = ''; loadSignals(++token, ''); });

  document.querySelectorAll('[data-jump]').forEach(button => button.addEventListener('click', () => {
    const title = el(button.dataset.jump);
    title.focus({ preventScroll: true });
    title.scrollIntoView();
  }));

  global.TwpTechnical = { load: load, stock: stock, runState: runState, saidOf: saidOf };
})(window);
