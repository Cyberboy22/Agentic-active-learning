/*
 * Browser test for the decisions panel.
 *
 * A Python test can assert that the numbers are right. It cannot assert that
 * anyone will ever see them. The existing browser test exists because of
 * exactly that gap: Python wrote `Infinity` into a JSON file, every Python
 * test passed, and the entire campaign panel was blank in every browser.
 *
 * So this renders the real page in real Chrome against the real data file and
 * asserts the panel actually drew: the shortlist table has rows, the curve
 * chart has a path per policy, the allocator tabs switch, and nothing threw.
 * It also re-checks the injection property on the new panel, because the
 * compound identifiers it displays come from the same external-score-table
 * path that produced a live XSS once already.
 *
 * Serve the site first:   cd site && python3 -m http.server 8777
 * Then:                   node tools/decisions_browser_test.js
 */
const puppeteer = require('puppeteer-core');

const PORT = process.env.PORT || 8777;
const results = [];
const check = (name, ok, detail) => {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ' — ' + detail : ''}`);
};

(async () => {
  const browser = await puppeteer.launch({
    executablePath: '/usr/bin/google-chrome',
    headless: 'new',
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu',
           '--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--window-size=1280,1400'],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 1400 });

  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));

  await page.goto(`http://127.0.0.1:${PORT}/index.html`, {
    waitUntil: 'networkidle2', timeout: 60000,
  });
  await new Promise((r) => setTimeout(r, 2500));

  // -- the panel exists and filled ----------------------------------------
  check('panel is present',
    await page.$('#decisionsPanel') !== null);

  const recallBoxes = await page.$$eval('#slRecalls .metric', (n) => n.length);
  check('shortlist policy metrics rendered', recallBoxes >= 4,
    `${recallBoxes} metric boxes`);

  const slRows = await page.$$eval('#slBody tr', (n) => n.length);
  check('shortlist comparison table has rows', slRows >= 1, `${slRows} rows`);

  const slNote = await page.$eval('#slNote', (n) => n.textContent.trim());
  check('shortlist reading is written', slNote.length > 40,
    `${slNote.length} chars`);

  // -- the curve chart drew -----------------------------------------------
  const paths = await page.$$eval('#slCurves svg path', (n) => n.length);
  check('budget curve drew one line per policy', paths >= 4, `${paths} paths`);

  const circles = await page.$$eval('#slCurves svg circle', (n) => n.length);
  check('budget curve drew its data points', circles >= 8, `${circles} points`);

  const curveNote = await page.$eval('#curveNote', (n) => n.textContent.trim());
  check('curve caption names the worst inversion',
    /worst drop/i.test(curveNote), curveNote.slice(0, 60) + '…');

  // -- the tabs actually switch -------------------------------------------
  const curveTabs = await page.$$('#curveTabs button');
  check('curve tabs rendered', curveTabs.length >= 2, `${curveTabs.length} tabs`);
  if (curveTabs.length >= 2) {
    const before = await page.$eval('#curveNote', (n) => n.textContent);
    await curveTabs[1].click();
    await new Promise((r) => setTimeout(r, 300));
    const after = await page.$eval('#curveNote', (n) => n.textContent);
    check('switching curve tab redraws', before !== after);
  }

  // -- the portfolio panel -------------------------------------------------
  const pfBars = await page.$$eval('#pfChart i', (n) => n.length);
  check('portfolio drew a bar per target', pfBars >= 4, `${pfBars} bars`);

  const pfTabs = await page.$$('#pfTabs button');
  check('allocator tabs rendered', pfTabs.length >= 3, `${pfTabs.length} tabs`);
  if (pfTabs.length >= 2) {
    const before = await page.$eval('#pfNote', (n) => n.textContent);
    const greedy = await page.$$eval('#pfTabs button',
      (ns) => ns.findIndex((n) => n.textContent.includes('greedy')));
    if (greedy >= 0) {
      await pfTabs[greedy].click();
      await new Promise((r) => setTimeout(r, 300));
      const after = await page.$eval('#pfNote', (n) => n.textContent);
      check('switching allocator redraws', before !== after);
      const metrics = await page.$eval('#pfMetrics', (n) => n.textContent);
      check('greedy_prior visibly concentrates', /1\//.test(metrics),
        'targets with a hit: ' + (metrics.match(/\d+\/\d+/) || ['?'])[0]);
    }
  }

  // -- nothing from the data may become markup -----------------------------
  const injected = await page.$$eval('#decisionsPanel img, #decisionsPanel script',
    (n) => n.length);
  check('no elements injected from data strings', injected === 0,
    `${injected} found`);

  // -- the page is clean ---------------------------------------------------
  const real = errors.filter((e) => !/favicon|fonts\.g|ERR_BLOCKED|net::ERR_FAILED/i.test(e));
  check('no console errors', real.length === 0, real.slice(0, 3).join(' | '));

  await page.screenshot({ path: 'tools/decisions_panel.png', fullPage: true });
  console.log('\nscreenshot: tools/decisions_panel.png');

  await browser.close();
  const failed = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - failed}/${results.length} browser checks passed`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error('ERROR:', e.message); process.exit(1); });
