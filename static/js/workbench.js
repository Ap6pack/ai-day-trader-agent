/**
 * The desk's workspaces: scanner, backtester, options, alerts, results, the copilot with its
 * proposals, and the halt switch. The server side is trader/workbench.py.
 *
 * Text from the server can contain words an agent or a news source wrote, so everything goes
 * through esc() before it becomes HTML, the copilot's Markdown included.
 */
(() => {
  'use strict';

  const { S, $, store, esc, num, px, money, signed, dir, etTime, ago, toast, isLive, loadSymbol, setTimeframe, setStudy,
    refreshAccountSoon, refreshPortfolioSoon } = window.Desk;

  const TF = { '1Min': '1 minute', '5Min': '5 minutes', '15Min': '15 minutes', '1Hour': '1 hour', '1Day': '1 day' };
  const words = (s) => String(s).replace(/_/g, ' ');
  const pc = (v, d = 1) => (num(v) === null ? '—' : `${(+v).toFixed(d)}%`);
  const bps = (v) => (num(v) === null ? '—' : `${v > 0 ? '+' : ''}${(+v).toFixed(1)} bps`);
  const list = (text) => text.split(/[\s,;]+/).map((x) => x.trim().toUpperCase()).filter(Boolean);
  const tile = (label, value, cls = '') => `<div class="tile"><span>${label}</span><b class="${cls}">${value}</b></div>`;

  let ref = null;          // the study language, ready-made strategies and universes
  let current = 'desk';

  /* ═══ Workspaces ═══ */
  const opened = new Set();
  const onOpen = { options: () => openChain(), alerts: () => renderAlerts(), results: () => loadResults() };

  function show(ws) {
    current = ws;
    document.querySelectorAll('.ws').forEach((el) => { el.hidden = el.dataset.ws !== ws; });
    document.querySelectorAll('#ws-tabs button').forEach((b) => {
      b.classList.toggle('on', b.dataset.ws === ws);
      b.setAttribute('aria-selected', b.dataset.ws === ws);
    });
    if (ws !== 'desk') loadLanguage();
    if (ws === 'results' || !opened.has(ws)) onOpen[ws]?.();
    opened.add(ws);
    if (ws === 'desk') window.dispatchEvent(new Event('resize'));
  }
  $('ws-tabs').addEventListener('click', (e) => { const b = e.target.closest('[data-ws]'); if (b) show(b.dataset.ws); });

  /* ═══ The study language: help, examples, ready-made rules ═══ */
  async function loadLanguage() {
    if (ref) return ref;
    try { ref = await API.getStudies(); } catch (err) { toast(`Studies: ${err.message}`); return null; }
    const rows = (o) => Object.entries(o).map(([k, v]) => `<dt><button type="button" data-insert="${esc(k)}">${esc(k)}</button></dt><dd>${esc(v)}</dd>`).join('');
    const help = `<div class="ph"><h2>WHAT YOU CAN WRITE</h2></div><div class="pb scroll grow small">
      <p class="muted">The same language runs the scanner, alerts, backtests, chart studies and the copilot. Click a name to insert it.</p>
      <h3>Values</h3><dl>${rows(ref.fields)}</dl><h3>Functions</h3><dl>${rows(ref.functions)}</dl>
      <h3>Combining</h3><ul>${ref.operators.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>`;
    document.querySelectorAll('.lang').forEach((el) => { el.innerHTML = help; });
    const names = Object.keys(ref.strategies);
    $('bt-preset').innerHTML = '<option value="">My own rule</option>' + names.map((n) => `<option value="${esc(n)}">${esc(words(n))}</option>`).join('');
    $('scan-preset').innerHTML = '<option value="">Choose one…</option>' + Object.keys(ref.examples).map((n) => `<option>${esc(n)}</option>`).join('');
    $('ob-strategy').innerHTML = ref.option_strategies.map((n) => `<option value="${esc(n)}">${esc(words(n))}</option>`).join('');
    $('ob-strategy').value = 'call_spread';
    if (!$('scan-cond').value) $('scan-cond').value = Object.values(ref.examples)[0];
    if (!$('bt-entry').value) { $('bt-preset').value = 'desk'; usePreset(); }
    return ref;
  }

  document.querySelectorAll('select.tf').forEach((el) => {
    el.innerHTML = Object.entries(TF).map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
    el.value = '15Min';
  });

  // Remember the last expression box, so a click in the reference goes there.
  let lastBox = null;
  document.addEventListener('focusin', (e) => { if (e.target.matches?.('#scan-cond, #scan-cols, #bt-entry, #bt-exit, #al-value')) lastBox = e.target; });
  document.addEventListener('click', (e) => {
    const b = e.target.closest('[data-insert]');
    if (!b) return;
    const box = lastBox && !lastBox.closest('.ws').hidden ? lastBox : { scan: $('scan-cond'), test: $('bt-entry'), alerts: $('al-value') }[current];
    if (!box) return;
    box.setRangeText(b.dataset.insert, box.selectionStart, box.selectionEnd, 'end');
    box.focus();
  });

  /* ═══ A small line chart: one x axis, one y axis, crosshair and readout ═══ */
  const LINES = ['#c98500', '#3987e5'];      // told apart by colour-blind readers on this background
  function lineChart(el, { rows, x, series, format, xFormat = (v) => v, marks = [], label, zero = false }) {
    if (rows.length < 2) { el.innerHTML = '<div class="empty">Not enough points to draw.</div>'; return; }
    const W = Math.max(320, el.clientWidth || 640), H = 210, L = 64, R = 12, T = 10, B = 22;
    const values = rows.flatMap((r) => series.map((s) => r[s.key])).filter((v) => num(v) !== null);
    let lo = Math.min(...values, ...(zero ? [0] : [])), hi = Math.max(...values, ...(zero ? [0] : []));
    if (hi === lo) { hi += 1; lo -= 1; }
    const rough = (hi - lo) / 4, ten = 10 ** Math.floor(Math.log10(rough));
    const stepBy = [1, 2, 2.5, 5, 10].map((m) => m * ten).find((v) => v >= rough);
    lo = Math.floor(lo / stepBy) * stepBy; hi = Math.ceil(hi / stepBy) * stepBy;
    const numeric = typeof rows[0][x] === 'number';
    const x0 = numeric ? rows[0][x] : 0, x1 = numeric ? rows[rows.length - 1][x] : rows.length - 1;
    const X = (v) => L + (W - L - R) * (v - x0) / (x1 - x0);
    const at = (i) => X(numeric ? rows[i][x] : i);
    const Y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
    const path = (key) => rows.map((r, i) => (num(r[key]) === null ? '' : `${i ? 'L' : 'M'}${at(i).toFixed(1)},${Y(r[key]).toFixed(1)}`)).join('');
    const grid = Array.from({ length: Math.round((hi - lo) / stepBy) + 1 }, (_, i) => lo + i * stepBy);
    const axis = (v) => format(v).replace(/\.00$/, '');
    const ends = [0, Math.floor((rows.length - 1) / 2), rows.length - 1];
    el.innerHTML = `${series.length > 1 ? `<div class="legend">${series.map((s, i) => `<span><i class="key" style="background:${LINES[i]}"></i>${esc(s.name)}</span>`).join('')}</div>` : ''}
      <div class="plot"><svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(label)}">
        ${grid.map((v) => `<line class="g" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 6}" y="${Y(v) + 3}" text-anchor="end">${esc(axis(v))}</text>`).join('')}
        ${lo < 0 && hi > 0 ? `<line class="zero" x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}"/>` : ''}
        ${ends.map((i, n) => `<text x="${at(i)}" y="${H - 6}" text-anchor="${['start', 'middle', 'end'][n]}">${esc(xFormat(rows[i][x]))}</text>`).join('')}
        ${marks.filter((m) => m.x >= x0 && m.x <= x1).map((m) => `<line class="mark" x1="${X(m.x)}" x2="${X(m.x)}" y1="${T}" y2="${H - B}"/><text x="${X(m.x) + 4}" y="${H - B - 5}">${esc(m.name)}</text>`).join('')}
        ${series.map((s, i) => `<path d="${path(s.key)}" stroke="${LINES[i]}"/>`).join('')}
        <line class="cross" y1="${T}" y2="${H - B}" hidden/></svg><div class="tip" hidden></div></div>`;
    const plot = el.querySelector('.plot'), svg = el.querySelector('svg'), cross = el.querySelector('.cross'), tip = el.querySelector('.tip');
    plot.onpointerleave = () => { cross.setAttribute('hidden', ''); tip.hidden = true; };
    plot.onpointermove = (e) => {
      const box = svg.getBoundingClientRect(), px0 = (e.clientX - box.left) * W / box.width;
      let best = 0;
      for (let i = 1; i < rows.length; i++) if (Math.abs(at(i) - px0) < Math.abs(at(best) - px0)) best = i;
      cross.removeAttribute('hidden');
      cross.setAttribute('x1', at(best)); cross.setAttribute('x2', at(best));
      tip.hidden = false;
      tip.innerHTML = series.map((s, i) => `<div><i class="key" style="background:${LINES[i]}"></i><b>${esc(format(rows[best][s.key]))}</b> ${esc(s.name)}</div>`).join('')
        + `<div class="muted">${esc(xFormat(rows[best][x]))}</div>`;
      const left = at(best) * box.width / W;
      tip.style.left = `${left > box.width / 2 ? left - tip.offsetWidth - 10 : left + 10}px`;
    };
  }

  /* ═══ Scanner ═══ */
  let scanTimer = null, scanning = false;
  $('scan-cond').value = store.get('adt_scan', '');
  $('scan-preset').addEventListener('change', () => { if (ref?.examples[$('scan-preset').value]) $('scan-cond').value = ref.examples[$('scan-preset').value]; });

  async function runScan() {
    const condition = $('scan-cond').value.trim();
    if (!condition || scanning) return;
    scanning = true;
    store.set('adt_scan', condition);
    $('scan-go').disabled = true;
    $('scan-note').textContent = 'Scanning…';
    try {
      const got = await API.screen({ condition, universe: $('scan-uni').value, timeframe: $('scan-tf').value,
        columns: $('scan-cols').value.split(';').map((x) => x.trim()).filter(Boolean) });
      const extra = Object.keys(got.matches[0] || {}).filter((k) => !['symbol', 'last', 'bar_time', 'bars_true'].includes(k));
      const percent = new Set(['change', 'atr_pct']);
      const cell = (k, v) => (num(v) === null ? '—' : k === 'change' ? signed(v, 2, '%') : percent.has(k) ? pc(v, 2) : (+v).toFixed(2));
      $('scan-note').textContent = `${got.matches.length} of ${got.scanned} match${got.not_enough_data.length ? ` · too little data: ${got.not_enough_data.join(', ')}` : ''} · ${got.source} · ${etTime(new Date())} ET`;
      $('scan-table').innerHTML = `<thead><tr><th>SYMBOL</th><th class="r">LAST</th>${extra.map((k) => `<th class="r">${esc(k === 'atr_pct' ? 'ATR %' : words(k)).toUpperCase()}</th>`).join('')}<th class="r">BARS TRUE</th><th></th></tr></thead><tbody>${
        got.matches.map((m) => `<tr data-sym="${esc(m.symbol)}"><td><button type="button" class="link" data-act="chart">${esc(m.symbol)}</button></td><td class="r">${px(m.last)}</td>${
          extra.map((k) => `<td class="r ${k === 'change' ? dir(m[k]) : ''}">${cell(k, m[k])}</td>`).join('')}<td class="r">${esc(m.bars_true ?? '—')}</td>
          <td class="r"><button type="button" class="btn btn-ghost btn-xs" data-act="ask">ASK COPILOT</button></td></tr>`).join('')
          || `<tr><td colspan="${extra.length + 4}" class="empty">Nothing matches right now.</td></tr>`}</tbody>`;
    } catch (err) {
      $('scan-note').innerHTML = `<span class="down">${esc(err.message)}</span>`;
    } finally {
      scanning = false;
      $('scan-go').disabled = false;
    }
  }
  $('scan-form').addEventListener('submit', (e) => { e.preventDefault(); runScan(); });
  $('scan-auto').addEventListener('change', () => { clearInterval(scanTimer); if ($('scan-auto').checked) { runScan(); scanTimer = setInterval(runScan, 60000); } });
  $('scan-table').addEventListener('click', (e) => {
    const act = e.target.closest('[data-act]'); if (!act) return;
    const sym = act.closest('tr').dataset.sym;
    if (act.dataset.act === 'chart') { show('desk'); loadSymbol(sym); setTimeframe($('scan-tf').value); setStudy($('scan-cond').value); return; }
    ask(`${sym} just matched my scan "${$('scan-cond').value}" on ${TF[$('scan-tf').value]} bars. Is there a trade here?`, sym);
  });
  $('scan-test').addEventListener('click', async () => {
    await loadLanguage();
    $('bt-preset').value = ''; $('bt-entry').value = $('scan-cond').value; $('bt-exit').value = '';
    $('bt-tf').value = $('scan-tf').value; $('bt-stop').value = 2; $('bt-target').value = 3; $('bt-trail').value = ''; $('bt-max').value = '';
    $('bt-day').checked = $('scan-tf').value !== '1Day';
    show('test'); runTest(false);
  });

  /* ═══ Backtest ═══ */
  function usePreset() {
    const p = ref?.strategies[$('bt-preset').value];
    if (!p) return;
    $('bt-entry').value = p.entry; $('bt-exit').value = p.exit || ''; $('bt-side').value = p.side; $('bt-tf').value = p.timeframe;
    $('bt-stop').value = p.stop_atr ?? ''; $('bt-target').value = p.target_atr ?? ''; $('bt-trail').value = p.trail_atr ?? '';
    $('bt-max').value = p.max_bars ?? ''; $('bt-day').checked = p.day_trade; $('bt-days').value = '';
  }
  $('bt-preset').addEventListener('change', usePreset);

  const optional = (id) => (num($(id).value) ? +$(id).value : null);
  async function runTest(sweep) {
    const entry = $('bt-entry').value.trim();
    if (!entry) return;
    const body = { entry, exit: $('bt-exit').value.trim(), side: $('bt-side').value, timeframe: $('bt-tf').value, name: $('bt-preset').value || 'custom',
      stop_atr: optional('bt-stop'), target_atr: optional('bt-target'), trail_atr: optional('bt-trail'), max_bars: optional('bt-max'),
      days: optional('bt-days'), slippage_bps: +$('bt-slip').value || 0, day_trade: $('bt-day').checked, symbols: list($('bt-syms').value), sweep };
    for (const id of ['bt-go', 'bt-sweep']) $(id).disabled = true;
    $('bt-sub').textContent = sweep ? 'Loading prices and trying 12 variants…' : 'Loading prices and running…';
    $('bt-out').classList.add('stale');
    try {
      const got = await API.backtest(body);
      if (got.sweep) renderSweep(got.sweep); else renderTest(got);
    } catch (err) {
      $('bt-sub').textContent = '';
      $('bt-out').innerHTML = `<div class="empty down">${esc(err.message)}</div>`;
    } finally {
      $('bt-out').classList.remove('stale');
      for (const id of ['bt-go', 'bt-sweep']) $(id).disabled = false;
    }
  }
  $('bt-form').addEventListener('submit', (e) => { e.preventDefault(); runTest(false); });
  $('bt-sweep').addEventListener('click', () => runTest(true));

  const VERDICT = { none: ['✕', 'down'], weak: ['!', 'warn'], promising: ['✓', 'up'] };
  const demoNote = (source) => (source === 'demo' ? '<div class="warn">! Simulated prices (demo mode): this says nothing about a real market.</div>' : '');

  function renderTest(r) {
    const s = r.stats, h = r.buy_and_hold, base = r.random_entries, [icon, cls] = VERDICT[r.verdict.grade] || VERDICT.weak;
    $('bt-sub').textContent = `${r.symbols.length} symbols · ${r.start} to ${r.end} · ${r.sessions} days · ${r.source}`;
    const table = (title, rows) => `<div><h3>${title}</h3><table class="tbl"><tbody>${rows}</tbody></table></div>`;
    const part = (name, p) => `<tr><td>${name}</td><td class="r">${p.trades} trades</td><td class="r ${dir(p.mean_bps)}">${bps(p.mean_bps)}</td></tr>`;
    const cut = (rows) => rows.map(([name, v]) => `<tr><td>${esc(words(name))}</td><td class="r">${v.trades}</td><td class="r ${dir(v.mean_bps)}">${bps(v.mean_bps)}</td></tr>`).join('');
    const groups = (g) => (Array.isArray(g) ? g.map((x) => [x.symbol ?? x.reason, x]) : Object.entries(g || {}));
    $('bt-out').innerHTML = `
      <div class="verdict ${cls}"><b>${icon} ${esc(r.verdict.headline)}</b><ul>${r.verdict.reasons.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>
      ${(r.warnings || []).map((w) => `<div class="warn">! ${esc(w)}</div>`).join('')}
      <div class="tiles">
        ${tile('AVERAGE TRADE, AFTER COSTS', bps(s.mean_bps), dir(s.mean_bps))}${tile('BEFORE COSTS', bps(s.gross_mean_bps))}
        ${tile('95% RANGE', s.low_bps === null ? '—' : `${(+s.low_bps).toFixed(0)} to ${(+s.high_bps).toFixed(0)}`)}
        ${tile('TRADES', s.trades)}${tile('WON', num(s.win_rate) === null ? '—' : pc(s.win_rate * 100, 0))}
        ${tile('PROFIT FACTOR', num(s.profit_factor) === null ? '—' : (+s.profit_factor).toFixed(2))}
        ${tile('WORST DROP', pc(s.max_drawdown_pct))}${tile('SHARPE', num(s.sharpe) === null ? '—' : (+s.sharpe).toFixed(2))}
      </div>
      <h3>Account value, starting at ${money(r.capital)}</h3><div class="chart" id="bt-curve"></div>
      <div class="cols">
        ${table('Compared with', `<tr><td>This rule</td><td class="r">Sharpe ${num(s.sharpe) === null ? '—' : (+s.sharpe).toFixed(2)}</td><td class="r ${dir(s.return_pct)}">${pc(s.return_pct)}</td></tr>
          <tr><td>Holding the same symbols</td><td class="r">Sharpe ${num(h?.sharpe) === null ? '—' : (+h.sharpe).toFixed(2)}</td><td class="r ${dir(h?.return_pct)}">${pc(h?.return_pct)}</td></tr>
          ${base ? `<tr><td>Random entries, same exits</td><td class="r">beat ${Math.round(base.beaten * 100)}% of ${base.runs}</td><td class="r ${dir(base.mean_bps)}">${bps(base.mean_bps)}</td></tr>` : ''}`)}
        ${table('Does it hold up?', part('First 70% of the days', r.first_part) + part('Last 30%', r.last_part))}
        ${table('By exit', cut(groups(r.by_exit)))}
        ${table('By symbol', cut(groups(r.by_symbol)))}
      </div>
      <h3>Last ${Math.min(r.trades.length, 300)} trades</h3>
      <table class="tbl"><thead><tr><th>SYMBOL</th><th>IN</th><th class="r">PRICE</th><th>OUT</th><th class="r">PRICE</th><th>EXIT</th><th class="r">NET</th></tr></thead><tbody>${
        r.trades.slice().reverse().map((t) => `<tr><td>${esc(t.symbol)}</td><td>${when(t.entry_time)}</td><td class="r">${px(t.entry)}</td><td>${when(t.exit_time)}</td><td class="r">${px(t.exit)}</td><td>${esc(words(t.reason))}</td><td class="r ${dir(t.ret)}">${bps(t.ret * 1e4)}</td></tr>`).join('')
        || '<tr><td colspan="7" class="empty">No trades.</td></tr>'}</tbody></table>`;
    if (r.equity.length) lineChart($('bt-curve'), { rows: r.equity, x: 'day', label: 'Account value of the rule and of holding the same symbols',
      series: [{ key: 'equity', name: 'This rule' }, { key: 'hold', name: 'Holding the same symbols' }], format: (v) => money(v) });
  }
  function when(t) {
    if (!t) return '—';
    const d = new Date(typeof t === 'number' ? t * 1000 : t);
    return Number.isNaN(+d) ? esc(t) : d.toLocaleString('en-US', { timeZone: 'America/New_York', year: '2-digit', month: 'numeric', day: 'numeric', hour: 'numeric', minute: '2-digit', hour12: false });
  }

  function renderSweep(r) {
    $('bt-sub').textContent = `${r.tried} variants tried · ${r.source ?? ''}`;
    const name = (v) => Object.entries(v).map(([k, x]) => `${words(k)} ${x}`).join(', ');
    $('bt-out').innerHTML = `<div class="verdict warn"><b>${r.best ? `Best on the first 70%: ${esc(name(r.best.values))}` : 'No usable variant'}</b><ul><li>${esc(r.note)}</li></ul></div>
      ${demoNote(r.source)}${r.best ? '<div class="row"><button type="button" class="btn btn-ghost" id="bt-use">USE THESE SETTINGS</button></div>' : ''}
      <h3>All variants, on the first 70% of the days</h3><table class="tbl"><thead><tr><th>SETTINGS</th><th class="r">TRADES</th><th class="r">AVERAGE</th><th class="r">SHARPE</th><th class="r">RETURN</th></tr></thead><tbody>${
        r.variants.map((v) => `<tr><td>${esc(name(v.values))}</td><td class="r">${v.trades}</td><td class="r ${dir(v.mean_bps)}">${bps(v.mean_bps)}</td><td class="r">${num(v.sharpe) === null ? '—' : (+v.sharpe).toFixed(2)}</td><td class="r ${dir(v.return_pct)}">${pc(v.return_pct)}</td></tr>`).join('')}</tbody></table>`;
    if (r.best) $('bt-use').onclick = () => { $('bt-stop').value = r.best.values.stop_atr; $('bt-target').value = r.best.values.target_atr; runTest(false); };
  }

  /* ═══ Options ═══ */
  let chain = null, legs = [], chainReq = 0, legsReq = 0;
  const openChain = () => { $('oc-sym').value = S.symbol || 'SPY'; loadChain(); };

  async function loadChain(expiry) {
    const sym = $('oc-sym').value.trim().toUpperCase();
    if (!sym) return;
    const req = ++chainReq;
    if (chain?.symbol !== sym) { legs = []; $('ob-out').innerHTML = ''; renderLegs(); }
    $('oc-sub').textContent = 'Loading…';
    try {
      const got = await API.getChain(sym, expiry);
      if (req !== chainReq) return;
      chain = got;
      $('oc-exp').innerHTML = chain.expirations.map((x) => `<option ${x === chain.expiry ? 'selected' : ''}>${esc(x)}</option>`).join('');
      $('oc-sub').textContent = `${chain.symbol} ${px(chain.spot)} · ${Math.round(chain.days)} days · expected move ±${px(chain.expected_move)} · IV ${pc((chain.atm_iv ?? NaN) * 100)} · ${chain.source}`;
      renderChain();
    } catch (err) {
      if (req !== chainReq) return;
      chain = null; $('oc-sub').textContent = '';
      $('oc-table').innerHTML = `<tbody><tr><td class="empty down">${esc(err.message)}</td></tr></tbody>`;
    }
  }
  $('oc-form').addEventListener('submit', (e) => { e.preventDefault(); loadChain(chain?.symbol === $('oc-sym').value.trim().toUpperCase() ? $('oc-exp').value : undefined); });
  $('oc-exp').addEventListener('change', () => loadChain($('oc-exp').value));

  function renderChain() {
    const by = {};
    chain.contracts.forEach((c, i) => { (by[c.strike] ??= {})[c.kind] = { ...c, i }; });
    const strikes = Object.keys(by).map(Number).sort((a, b) => a - b);
    const price = (c, side) => (c && num(c[side]) ? `<button type="button" class="link" data-leg="${c.i}" data-side="${side === 'bid' ? 'sell' : 'buy'}">${(+c[side]).toFixed(2)}</button>` : '—');
    const d = (c) => (num(c?.delta) === null ? '—' : (+c.delta).toFixed(2));
    const iv = (c) => (num(c?.iv) === null ? '—' : (c.iv * 100).toFixed(0));
    const split = strikes.findIndex((k) => k > chain.spot);
    $('oc-table').innerHTML = `<thead><tr><th class="r">IV</th><th class="r">DELTA</th><th class="r">CALL BID</th><th class="r">CALL ASK</th><th class="c">STRIKE</th><th class="r">PUT BID</th><th class="r">PUT ASK</th><th class="r">DELTA</th><th class="r">IV</th></tr></thead><tbody>${
      strikes.map((k, i) => {
        const { call, put } = by[k];
        const itm = (yes) => (yes ? 'itm' : '');
        return `<tr class="${i === split ? 'spot' : ''}"><td class="r muted">${iv(call)}</td><td class="r muted">${d(call)}</td><td class="r ${itm(k < chain.spot)}">${price(call, 'bid')}</td><td class="r ${itm(k < chain.spot)}">${price(call, 'ask')}</td><td class="c strike">${k}</td><td class="r ${itm(k > chain.spot)}">${price(put, 'bid')}</td><td class="r ${itm(k > chain.spot)}">${price(put, 'ask')}</td><td class="r muted">${d(put)}</td><td class="r muted">${iv(put)}</td></tr>`;
      }).join('')}</tbody>`;
    $('oc-table').querySelector('.spot')?.scrollIntoView({ block: 'center' });
  }
  $('oc-table').addEventListener('click', (e) => {
    const b = e.target.closest('[data-leg]'); if (!b) return;
    const c = chain.contracts[+b.dataset.leg];
    const old = legs.find((l) => l.symbol === c.symbol);
    if (old && old.side === b.dataset.side) old.qty += 1;
    else {
      legs = legs.filter((l) => l !== old);
      legs.push({ symbol: c.symbol, kind: c.kind, strike: c.strike, expiry: c.expiry, side: b.dataset.side, qty: Math.max(1, parseInt($('ob-qty').value, 10) || 1), price: c.mid, bid: c.bid, ask: c.ask, iv: c.iv });
    }
    analyzeLegs();
  });

  $('ob-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    $('ob-note').textContent = 'Building…';
    try {
      const got = await API.analyzeOptions({ symbol: $('oc-sym').value.trim().toUpperCase() || S.symbol, strategy: $('ob-strategy').value, expiry: $('oc-exp').value || null,
        qty: parseInt($('ob-qty').value, 10) || 1, delta: +$('ob-delta').value || 0.3 });
      legsReq += 1;
      legs = got.legs; $('ob-note').textContent = '';
      renderLegs(); renderRisk(got);
    } catch (err) { $('ob-note').innerHTML = `<span class="down">${esc(err.message)}</span>`; }
  });
  $('ob-clear').addEventListener('click', () => { legsReq += 1; legs = []; $('ob-out').innerHTML = ''; $('ob-note').textContent = ''; renderLegs(); });
  $('ob-legs').addEventListener('click', (e) => { const b = e.target.closest('[data-drop]'); if (b) { legs.splice(+b.dataset.drop, 1); analyzeLegs(); } });

  function renderLegs() {
    $('ob-legs').innerHTML = legs.length ? `<table class="tbl"><tbody>${legs.map((l, i) => `<tr><td class="side-${l.side}">${l.side.toUpperCase()}</td><td>${l.qty} × ${esc(l.expiry)} ${l.strike} ${l.kind}</td><td class="r">${px(l.price)}</td><td class="r"><button type="button" class="cancel link" data-drop="${i}" aria-label="Remove this leg">✕</button></td></tr>`).join('')}</tbody></table>`
      : '<div class="empty">No legs yet. Build a strategy, or click prices in the chain.</div>';
  }
  async function analyzeLegs() {
    const req = ++legsReq;
    renderLegs();
    if (!legs.length) { $('ob-out').innerHTML = ''; return; }
    try {
      const got = await API.analyzeOptions({ symbol: chain.symbol, legs });
      if (req === legsReq) renderRisk(got);
    } catch (err) { if (req === legsReq) $('ob-out').innerHTML = `<div class="empty down">${esc(err.message)}</div>`; }
  }

  const gcd = (a, b) => (b ? gcd(b, a % b) : a);
  function renderRisk(r) {
    const units = legs.map((l) => l.qty).reduce(gcd);
    const limit = legs.reduce((sum, l) => sum + (l.side === 'buy' ? 1 : -1) * l.qty * l.price, 0) / units;
    const g = r.greeks;
    $('ob-out').innerHTML = `<div class="tiles">
        ${tile(r.kind === 'credit' ? 'YOU RECEIVE' : 'YOU PAY', money(Math.abs(r.cost)))}
        ${tile('MOST YOU CAN LOSE', r.max_loss === null ? 'NO LIMIT' : money(-r.max_loss), 'down')}
        ${tile('MOST YOU CAN MAKE', r.max_profit === null ? 'No limit' : money(r.max_profit))}
        ${tile('CHANCE OF ANY PROFIT', `about ${pc(r.chance_of_profit * 100, 0)}`)}
        ${tile('BREAK EVEN AT', r.breakevens.length ? r.breakevens.map((x) => px(x)).join(' / ') : '—')}
        ${tile('TIME DECAY A DAY', money(g.theta))}
      </div>
      <h3>Profit or loss by share price</h3><div class="chart" id="ob-curve"></div>
      <div class="muted small">Delta ${g.delta} · gamma ${g.gamma} · vega ${g.vega} · volatility ${pc(r.volatility * 100)}. The chance is what option prices imply, not a forecast.</div>
      ${r.warnings.map((w) => `<div class="warn">! ${esc(w)}</div>`).join('')}
      <form class="row" id="ob-order"><label class="inline">LIMIT PER SHARE <input id="ob-limit" type="number" step="0.01" value="${limit.toFixed(2)}" size="7"></label>
        <button class="btn btn-amber" ${S.config?.demo_mode || isLive() || !S.config?.alpaca_configured ? 'disabled' : ''}>SEND PAPER ORDER</button>
        <button class="btn btn-ghost" type="button" id="ob-ask">ASK COPILOT</button><span class="small" id="ob-msg" role="status">${S.config?.demo_mode ? '<span class="muted">No orders in demo mode</span>'
          : !S.config?.alpaca_configured ? '<span class="muted">Needs Alpaca paper keys</span>' : isLive() ? '<span class="muted">Options orders are paper only</span>' : ''}</span></form>
      <div class="muted small">Limit: positive to pay, negative to receive.</div>`;
    lineChart($('ob-curve'), { rows: r.curve, x: 'price', zero: true, label: 'Profit or loss at expiry and today by share price',
      series: [{ key: 'expiry', name: 'At expiry' }, { key: 'today', name: 'Today' }], format: (v) => money(v), xFormat: (v) => px(v), marks: [{ x: r.spot, name: `now ${px(r.spot)}` }] });
    $('ob-order').onsubmit = async (e) => {
      e.preventDefault();
      const at = +$('ob-limit').value;
      if (!at || !confirm(`Send this PAPER options order at ${at < 0 ? `a credit of ${-at}` : `a cost of ${at}`} per share?`)) return;
      $('ob-msg').textContent = 'Sending…';
      try { const done = await API.orderOptions(legs, at); $('ob-msg').innerHTML = `<span class="up">✓ Sent. It can lose at most ${money(-done.max_loss)}</span>`; refreshAccountSoon(); }
      catch (err) { $('ob-msg').innerHTML = `<span class="down">${esc(err.message)}</span>`; }
    };
    $('ob-ask').onclick = () => ask(`Judge this options position on ${chain?.symbol || S.symbol}: ${legs.map((l) => `${l.side} ${l.qty} ${l.expiry} ${l.strike} ${l.kind}`).join(', ')}. What has to happen for it to pay, and is there a better way to express the same view?`, chain?.symbol);
  }
  renderLegs();

  /* ═══ Alerts ═══ */
  let alerts = [];
  function setAlerts(rows) {
    alerts = rows;
    const live = rows.filter((a) => a.active).length;
    $('n-alerts').hidden = !live; $('n-alerts').textContent = live;
    if (current === 'alerts') renderAlerts();
  }
  function renderAlerts() {
    if (!$('al-sym').value) $('al-sym').value = S.symbol || '';
    $('al-notify').hidden = !('Notification' in window) || Notification.permission !== 'default';
    $('al-table').innerHTML = `<thead><tr><th>SYMBOL</th><th>WHEN</th><th>NOTE</th><th>STATE</th><th>LAST FIRED</th><th></th></tr></thead><tbody>${
      alerts.map((a) => `<tr class="${a.active ? '' : 'off'}"><td><b>${esc(a.symbol)}</b></td><td class="wrap">${esc(a.what)}${a.investigate ? ' <span class="st">COPILOT</span>' : ''}</td><td class="wrap muted">${esc(a.note || '')}</td>
        <td>${a.error ? `<span class="down">${esc(a.error)}</span>` : a.active ? '<span class="up">● waiting</span>' : '<span class="muted">done</span>'}</td><td>${a.fired_at ? `${esc(ago(a.fired_at))} ago${a.fired_count > 1 ? ` · ${a.fired_count} times` : ''}` : '—'}</td>
        <td class="r"><button type="button" class="cancel link" data-del="${a.id}" aria-label="Delete this alert">✕</button></td></tr>`).join('')
      || '<tr><td colspan="6" class="empty">No alerts yet.</td></tr>'}</tbody>`;
  }
  $('al-kind').addEventListener('change', () => { document.querySelector('#al-form [data-kind]').hidden = $('al-kind').value !== 'when'; });
  $('al-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const kind = $('al-kind').value, value = $('al-value').value.trim();
    if (kind !== 'when' && !num(value)) { toast('Give a price'); return; }
    if (await addAlert({ symbol: $('al-sym').value.trim().toUpperCase(), [kind]: kind === 'when' ? value : +value, timeframe: $('al-tf').value,
      note: $('al-note').value.trim(), repeats: $('al-repeat').checked, investigate: $('al-ask').checked })) { $('al-value').value = ''; $('al-note').value = ''; }
  });
  async function addAlert(body) {
    try { const a = await API.addAlert(body); toast(`Alert set: ${a.symbol} ${a.what}`); return true; } catch (err) { toast(err.message, 6000); return false; }
  }
  $('al-table').addEventListener('click', async (e) => {
    const b = e.target.closest('[data-del]'); if (!b) return;
    try { await API.deleteAlert(b.dataset.del); } catch (err) { toast(err.message); }
  });
  $('al-notify').addEventListener('click', async () => { await Notification.requestPermission(); renderAlerts(); });

  function alertFired(a) {
    toast(`🔔 ${a.message}`, 10000);
    if ('Notification' in window && Notification.permission === 'granted') new Notification('ADT Desk alert', { body: a.message, tag: `alert-${a.id}` });
  }

  /* ═══ Results ═══ */
  const SOURCE = { 'newsbot-off': 'News bot, signals only', 'newsbot-paper': 'News bot, paper orders', 'newsbot-live': 'News bot, live orders', 'autopilot-signals': 'Autopilot, signals only', 'autopilot-record': 'Autopilot, local portfolio',
    'autopilot-paper': 'Autopilot, paper orders', 'autopilot-live': 'Autopilot, live orders', copilot: 'Copilot proposals', review: 'Claude Code, review only', live: 'Claude Code, live' };
  let resultsReq = 0;
  async function loadResults() {
    const req = ++resultsReq;
    $('rs-sub').textContent = 'Loading…';
    try {
      const r = await API.getResults($('rs-days').value);
      if (req !== resultsReq) return;
      $('rs-sub').textContent = `${r.pending} decisions not scored yet · costs assumed: ${r.cost_bps} bps a round trip`;
      $('rs-out').innerHTML = r.sources.length ? r.sources.map((s, i) => {
        const t = s.stats, name = SOURCE[s.source] || words(s.source || 'claude');
        const cut = (title, rows) => (rows?.length ? `<div><h3>${title}</h3><table class="tbl"><tbody>${rows.map((g) => `<tr><td>${esc(words(g.group))}</td><td class="r">${g.trades}</td><td class="r">${pc(g.win_rate * 100, 0)} won</td><td class="r ${dir(g.mean_bps)}">${bps(g.mean_bps)}</td></tr>`).join('')}</tbody></table></div>` : '');
        return `<section class="result"><h2>${esc(name)}</h2><p>${esc(s.verdict)}</p>${t ? `<div class="tiles">
            ${tile('AVERAGE TRADE, AFTER COSTS', bps(t.mean_bps), dir(t.mean_bps))}${tile('AGAINST SPY', bps(s.vs_spy_bps), dir(s.vs_spy_bps))}
            ${tile('TRADES', `${t.trades} on ${t.days} days`)}${tile('WON', `${pc(s.win_rate * 100, 0)} (${pc(s.win_rate_range[0] * 100, 0)} to ${pc(s.win_rate_range[1] * 100, 0)})`)}
            ${tile('CHANCE IT IS LUCK', num(t.p_value) === null ? '—' : pc(t.p_value * 100, 0))}${tile('EXITS THAT WERE RIGHT', s.exit_signals.n ? `${s.exit_signals.right} of ${s.exit_signals.n}` : '—')}</div>
          <h3>Sum of the trades' results, in basis points</h3><div class="chart" data-curve="${i}"></div>
          <div class="cols">${cut('By confidence', s.by_confidence)}${cut('By exit', s.by_exit)}${cut('By hour, New York', s.by_hour)}</div>` : ''}</section>`;
      }).join('') + `<p class="muted small">${esc(r.note)}</p>` : `<div class="empty">Nothing scored yet. Each decision is replayed against real prices once its trading day is over.${
        S.config?.demo_mode ? ' Demo mode is never scored: its prices are simulated.' : ''}</div>`;
      $('rs-out').querySelectorAll('[data-curve]').forEach((el) => lineChart(el, { rows: r.sources[+el.dataset.curve].curve, x: 'day', zero: true, label: 'Running total of results',
        series: [{ key: 'bps', name: 'Total' }], format: (v) => `${Math.round(v)} bps` }));
    } catch (err) { if (req === resultsReq) $('rs-sub').innerHTML = `<span class="down">${esc(err.message)}</span>`; }
  }
  $('rs-days').addEventListener('change', loadResults);
  $('rs-score').addEventListener('click', async () => {
    $('rs-score').disabled = true; $('rs-sub').textContent = 'Replaying finished days…';
    try { const d = await API.scoreNow(); await loadResults(); toast(`Scored ${d.scored} decisions`); } catch (err) { $('rs-sub').textContent = err.message; } finally { $('rs-score').disabled = false; }
  });

  /* ═══ Proposals ═══ */
  let proposals = [];
  const seenProposals = new Set();
  function setProposals(rows, first) {
    rows.filter((p) => p.status === 'pending' && !seenProposals.has(p.id)).forEach((p) => { if (!first) toast(`${p.author} proposes: ${propose(p)}`, 8000); });
    rows.forEach((p) => seenProposals.add(p.id));
    proposals = rows;
    const waiting = rows.filter((p) => p.status === 'pending');
    $('n-proposals').hidden = !waiting.length; $('n-proposals').textContent = waiting.length;
    $('cp-proposals').innerHTML = waiting.map((p) => {
      const v = p.preview || {}, live = p.destination === 'alpaca live';
      const facts = p.kind === 'options'
        ? [`${v.cost < 0 ? 'receives' : 'costs'} ${money(Math.abs(v.cost))}`, `can lose ${v.max_loss === null ? 'without limit' : money(-v.max_loss)}`, v.max_profit === null ? 'no limit on the gain' : `can make ${money(v.max_profit)}`]
        : [money(v.notional), num(v.risk) !== null ? `risks ${money(v.risk)} (${v.risk_pct}% of the account)` : 'no stop', num(v.reward_risk) !== null ? `${v.reward_risk} to 1` : ''];
      return `<article class="prop ${live ? 'live' : ''}"><header><b>${esc(propose(p))}</b><span class="st">${esc(p.destination.toUpperCase())}</span></header>
        <div class="small">${facts.filter(Boolean).map(esc).join(' · ')}</div><p>${esc(p.thesis)}</p>
        ${(v.warnings || []).map((w) => `<div class="warn small">! ${esc(w)}</div>`).join('')}
        <div class="row"><button type="button" class="btn ${live ? 'btn-sell' : 'btn-amber'}" data-ok="${p.id}">${live ? 'APPROVE, REAL MONEY' : 'APPROVE'}</button>
          <button type="button" class="btn btn-ghost" data-no="${p.id}">REJECT</button><span class="muted small">by ${esc(p.author)} · expires ${etTime(p.expires_at)}</span></div></article>`;
    }).join('');
  }
  function propose(p) {
    const r = p.request || {};
    if (p.kind === 'options') return `${p.symbol} ${(r.legs || []).map((l) => `${l.side} ${l.qty} ${l.strike} ${l.kind}`).join(', ')}${num(r.limit) !== null ? ` at ${r.limit}` : ''}`;
    return `${String(r.side).toUpperCase()} ${r.qty} ${p.symbol} ${words(r.type || 'market')}${r.limit_price ? ` ${r.limit_price}` : ''}${r.stop_loss ? ` · stop ${r.stop_loss}` : ''}${r.take_profit ? ` · target ${r.take_profit}` : ''}`;
  }
  $('cp-proposals').addEventListener('click', async (e) => {
    const b = e.target.closest('[data-ok], [data-no]'); if (!b) return;
    const p = proposals.find((x) => x.id === +(b.dataset.ok || b.dataset.no));
    const live = p.destination === 'alpaca live';
    if (b.dataset.ok && live && (prompt(`REAL MONEY: ${propose(p)} on your LIVE Alpaca account.\n\nType LIVE to send it.`) || '').trim().toUpperCase() !== 'LIVE') return;
    b.closest('.prop').querySelectorAll('button').forEach((x) => { x.disabled = true; });
    try {
      if (b.dataset.ok) { await API.approveProposal(p.id, live); toast(`Sent: ${propose(p)}`); refreshAccountSoon(); refreshPortfolioSoon(); } else await API.rejectProposal(p.id);
    } catch (err) { toast(err.message, 8000); setProposals(proposals); }
  });

  /* ═══ Copilot ═══ */
  let cp = { transcript: [], busy: false };
  function openCopilot(open) {
    $('copilot').hidden = !open;
    $('cp-toggle').setAttribute('aria-expanded', open);
    document.querySelector('.stage').classList.toggle('with-copilot', open);
    store.set('adt_copilot', open);
    if (open) $('cp-text').focus();
    window.dispatchEvent(new Event('resize'));
  }
  $('cp-toggle').addEventListener('click', () => openCopilot($('copilot').hidden));
  $('cp-close').addEventListener('click', () => openCopilot(false));

  // A small, safe part of Markdown: the text is escaped first, so only these tags can appear.
  function markdown(text) {
    const inline = (s) => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/(^|[\s(])\*([^*\s][^*]*)\*(?=[\s).,;:!?]|$)/g, '$1<i>$2</i>')
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)&"'<>]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    const out = [];
    let block = null;       // [tag, rows]
    const flush = () => { if (block) out.push(block[0] === 'table' ? `<table class="tbl">${block[1].join('')}</table>` : `<${block[0]}>${block[1].join('')}</${block[0]}>`); block = null; };
    const add = (tag, row) => { if (block?.[0] !== tag) { flush(); block = [tag, []]; } block[1].push(row); };
    let code = null;
    for (const line of String(text).split('\n')) {
      if (/^```/.test(line)) { flush(); if (code) { out.push(`<pre>${code.join('\n')}</pre>`); code = null; } else code = []; continue; }
      if (code) { code.push(esc(line)); continue; }
      let m;
      if ((m = line.match(/^\s*[-*]\s+(.*)/))) add('ul', `<li>${inline(m[1])}</li>`);
      else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) add('ol', `<li>${inline(m[1])}</li>`);
      else if (/^\s*\|/.test(line)) { if (!/^[\s|:-]+$/.test(line)) add('table', `<tr>${line.trim().replace(/^\||\|$/g, '').split('|').map((c) => `<td>${inline(c.trim())}</td>`).join('')}</tr>`); }
      else if ((m = line.match(/^#{1,6}\s+(.*)/))) { flush(); out.push(`<h3>${inline(m[1])}</h3>`); }
      else if (!line.trim()) flush();
      else add('p', `${inline(line)}<br>`);
    }
    if (code) out.push(`<pre>${code.join('\n')}</pre>`);
    flush();
    return out.join('');
  }

  function stepHtml(s) {
    if (s.note) return `<div class="note">${esc(s.note)}</div>`;
    const input = Object.entries(s.input || {}).filter(([, v]) => v !== null && v !== '').map(([k, v]) => `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join(', ');
    const mark = { running: '…', failed: '✕' }[s.status] || '✓';
    return `<details class="step ${s.status === 'failed' ? 'down' : ''}"><summary>${mark} ${esc(words(s.tool))} <span class="muted">${esc(input.slice(0, 140))}</span></summary><pre>${esc(typeof s.result === 'string' ? s.result : JSON.stringify(s.result ?? '', null, 1)).slice(0, 6000)}</pre></details>`;
  }
  const IDEAS = ['What is worth trading right now, and why?', 'Backtest this chart\'s last pattern before I trust it', 'How have the agents done? Be blunt'];
  function renderCopilot() {
    const log = $('cp-log');
    const pinned = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
    const open = new Set([...log.querySelectorAll('details')].map((d, i) => (d.open ? i : -1)));
    log.innerHTML = cp.transcript.map((m) => (m.role === 'user' ? `<div class="msg user">${esc(m.text)}</div>`
      : `<div class="msg">${(m.steps || []).map(stepHtml).join('')}${markdown(m.text || '')}${m.error ? `<div class="down">✕ ${esc(m.error)}</div>` : ''}</div>`)).join('')
      + (cp.busy ? '<div class="note"><span class="spin"></span> Working…</div>' : '')
      || `<div class="intro">${cp.unavailable ? `<p class="warn">! ${esc(cp.unavailable)}</p>` : ''}<p>It can read quotes, charts, news, your account and the agents' results, scan, backtest and price options.
        It cannot trade: it files proposals, which appear here for you to approve or reject.</p>${IDEAS.map((x) => `<button type="button" class="btn btn-ghost idea">${esc(x)}</button>`).join('')}</div>`;
    log.querySelectorAll('details').forEach((d, i) => { if (open.has(i)) d.open = true; });
    if (pinned) log.scrollTop = log.scrollHeight;
    $('cp-send').textContent = cp.busy ? 'STOP' : 'ASK';
    $('cp-send').classList.toggle('btn-stop', cp.busy);
    $('cp-sub').textContent = num(cp.today_usd) === null ? '' : `$${(+cp.today_usd).toFixed(2)} of $${(+cp.daily_limit_usd).toFixed(2)} today`;
    $('cp-sub').title = `Model: ${cp.model || ''}. Limit: COPILOT_MAX_USD_PER_DAY`;
  }
  let painting = false;
  const paint = () => { if (!painting) { painting = true; requestAnimationFrame(() => { painting = false; renderCopilot(); }); } };

  function copilotEvent(ev) {
    let last = cp.transcript[cp.transcript.length - 1];
    if (ev.type === 'start') { cp.transcript.push({ role: 'user', text: ev.text }, { role: 'assistant', text: '', steps: [] }); cp.busy = true; return paint(); }
    if (ev.type === 'done') { cp.busy = false; cp.today_usd = (num(cp.today_usd) ?? 0) + Math.max(0, ev.cost_usd - (num(cp.cost_usd) ?? 0)); cp.cost_usd = ev.cost_usd; return paint(); }
    if (last?.role !== 'assistant') { last = { role: 'assistant', text: '', steps: [] }; cp.transcript.push(last); }
    if (ev.type === 'text') last.text += ev.text;
    else if (ev.type === 'rewind') last.text = ev.text;
    else if (ev.type === 'note') last.steps.push({ note: ev.text });
    else if (ev.type === 'error') last.error = ev.text;
    else if (ev.type === 'tool') last.steps.push({ ...ev });
    else if (ev.type === 'tool_result') { const s = last.steps.find((x) => x.id === ev.id); if (s) Object.assign(s, ev); else last.steps.push({ ...ev }); }
    paint();
  }

  async function ask(text, symbol) {
    openCopilot(true);
    if (!text.trim()) return;
    try { await API.askCopilot(text, symbol || S.symbol, S.tf); $('cp-text').value = ''; } catch (err) { $('cp-text').value = text; toast(err.message, 8000); }
  }
  $('cp-form').addEventListener('submit', (e) => { e.preventDefault(); if (cp.busy) API.stopCopilot().catch((err) => toast(err.message)); else ask($('cp-text').value); });
  $('cp-text').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!cp.busy) ask($('cp-text').value); } });
  $('cp-log').addEventListener('click', (e) => { const b = e.target.closest('.idea'); if (b) ask(b.textContent); });
  $('cp-new').addEventListener('click', async () => { try { await API.resetCopilot(); } catch (err) { toast(err.message); } });

  /* ═══ Halt ═══ */
  let halted = { halted: false };
  function setHalt(state) {
    halted = state;
    $('halt-bar').hidden = !state.halted;
    $('halt-btn').textContent = state.halted ? 'RESUME TRADING' : 'HALT TRADING';
    $('halt-btn').classList.toggle('on', state.halted);
    if (state.halted) $('halt-bar').textContent = `TRADING HALTED${state.reason ? `: ${state.reason}` : ''}. Nothing can open a position, by any agent or by hand. You can still sell.`;
  }
  async function toggleHalt(want) {
    if (want === halted.halted) return toast(want ? 'Trading is already halted' : 'Trading is not halted');
    let reason = '', close = false;
    if (want) {
      reason = prompt('Halt trading now? No agent, and no ticket, can open a position until you resume.\n\nReason (optional):');
      if (reason === null) return;
      if (S.config?.alpaca_configured && !S.config.demo_mode) close = confirm('Also SELL everything the news bot and the autopilot hold on Alpaca?\n\nOK: halt and sell. Cancel: halt only.');
    } else if (!confirm('Resume trading? The agents can open positions again.')) return;
    try {
      const got = await API.setHalt(want, reason, close);
      setHalt(got);
      if (got.errors.length) toast(got.errors.join(' · '), 12000);
      refreshAccountSoon();
    } catch (err) { toast(`Not ${want ? 'halted' : 'resumed'}: ${err.message}`, 12000); }
  }
  $('halt-btn').addEventListener('click', () => toggleHalt(!halted.halted));

  /* ═══ Messages and commands ═══ */
  function message({ type, data }) {
    if (type === 'hello' && data.workbench) {
      const w = data.workbench;
      setHalt(w.halt); setAlerts(w.alerts); setProposals(w.proposals, true);
      cp = { ...w.copilot }; renderCopilot();
    } else if (type === 'halt') setHalt(data);
    else if (type === 'alerts') setAlerts(data);
    else if (type === 'alert') alertFired(data);
    else if (type === 'proposals') setProposals(data);
    else if (type === 'copilot') copilotEvent(data);
    else if (type === 'copilot_status') { cp = { ...data }; renderCopilot(); }
  }

  // Returns true when it handled the line. The desk's own commands come after these.
  function command(line) {
    const [, word = '', rest = ''] = line.match(/^(\S+)\s*(.*)$/s) || [];
    switch (word.toUpperCase()) {
      case 'SCAN': show('scan'); if (rest) { $('scan-cond').value = rest; runScan(); } return true;
      case 'BT': case 'BACKTEST': loadLanguage().then(() => { if (rest) { $('bt-preset').value = ''; $('bt-entry').value = rest; $('bt-exit').value = ''; runTest(false); } }); show('test'); return true;
      case 'OC': case 'OPTIONS': opened.add('options'); show('options'); $('oc-sym').value = (rest || S.symbol || 'SPY').toUpperCase(); loadChain(); return true;
      case 'PERF': case 'RESULTS': show('results'); return true;
      case 'ASK': ask(rest); return true;
      case 'HALT': toggleHalt(true); return true;
      case 'UNHALT': toggleHalt(false); return true;
      case 'ALERT': case 'ALERTS': {
        if (!rest) { show('alerts'); return true; }
        const m = rest.match(/^([A-Za-z.]{1,10})\s*([<>])=?\s*\$?([\d.]+)$/);
        if (m) addAlert({ symbol: m[1].toUpperCase(), [m[2] === '>' ? 'above' : 'below']: +m[3] }); else toast('Try: ALERT AAPL > 200. For a condition, use the ALERTS tab', 6000);
        return true;
      }
      default: return false;
    }
  }

  window.Workbench = { show, message, command };
  if (store.get('adt_copilot', false)) openCopilot(true);
  renderCopilot();
})();
