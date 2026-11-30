/*
 * Browser test for the three-language layer.
 *
 * Written before the implementation. Every check below should fail right now,
 * because `site/i18n.js` does not exist: the picker is empty and every element
 * whose text is supplied by the translation table renders blank.
 *
 * That blankness is the point of testing this in a browser rather than in
 * Node. A translation table can be perfectly correct as a data structure and
 * still leave the page empty, which is exactly the failure mode the campaign
 * panel already hit once -- Python wrote `Infinity` into a JSON file, every
 * Python test passed, and the panel was blank in every browser. The question
 * here is not "are the strings present" but "does the visitor see them".
 *
 * Serve the site first:   cd site && python3 -m http.server 8777
 * Then:                   node tools/i18n_browser_test.js
 */
const puppeteer = require('puppeteer-core');

const PORT = process.env.PORT || 8777;
const results = [];
const check = (name, ok, detail) => {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ' — ' + detail : ''}`);
};

const LANGS = [
  { code: 'en', button: 'English', heading: /what this is, and how to read it/i },
  { code: 'de', button: 'Deutsch', heading: /was das ist und wie man es liest/i },
  { code: 'tr', button: 'Türkçe', heading: /bu nedir ve nasıl okunur/i },
];

async function clickLanguage(page, label) {
  const handles = await page.$$('#langPicker button');
  for (const h of handles) {
    const text = await page.evaluate((el) => el.textContent.trim(), h);
    if (text === label) {
      await h.click();
      await new Promise((r) => setTimeout(r, 250));
      return true;
    }
  }
  return false;
}

(async () => {
  const browser = await puppeteer.launch({
    executablePath: '/usr/bin/google-chrome',
    headless: 'new',
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu',
           '--use-gl=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 1400 });

  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));

  const url = `http://127.0.0.1:${PORT}/index.html`;
  await page.goto(url, { waitUntil: 'networkidle2', timeout: 60000 });
  await new Promise((r) => setTimeout(r, 2000));

  // -- the picker exists and offers exactly the three languages ------------
  const buttons = await page.$$eval('#langPicker button', (ns) =>
    ns.map((n) => n.textContent.trim()));
  check('language picker offers three languages', buttons.length === 3,
    buttons.join(', ') || 'none rendered');
  for (const l of LANGS) {
    check(`picker offers ${l.button}`, buttons.includes(l.button));
  }

  // -- nothing the table supplies may be left blank ------------------------
  // This is the check that catches a half-built translation: an element with a
  // data-i18n attribute and no text is worse than untranslated English.
  for (const l of LANGS) {
    const clicked = await clickLanguage(page, l.button);
    if (!clicked) {
      check(`switching to ${l.button} works`, false, 'button not found');
      continue;
    }

    const blanks = await page.$$eval('[data-i18n], [data-i18n-html]', (ns) =>
      ns.filter((n) => !n.textContent.trim())
        .map((n) => n.getAttribute('data-i18n') || n.getAttribute('data-i18n-html')));
    check(`${l.code}: no translated element is blank`, blanks.length === 0,
      blanks.slice(0, 4).join(', '));

    const heading = await page.$eval('#howtoPanel h2', (n) => n.textContent.trim())
      .catch(() => '');
    check(`${l.code}: how-to heading is in ${l.button}`, l.heading.test(heading),
      heading.slice(0, 48));

    const htmlLang = await page.evaluate(() => document.documentElement.lang);
    check(`${l.code}: document language attribute is set`, htmlLang === l.code, htmlLang);
  }

  // -- the three languages are actually different --------------------------
  const texts = {};
  for (const l of LANGS) {
    await clickLanguage(page, l.button);
    texts[l.code] = await page.$eval('#howtoPanel', (n) => n.textContent.replace(/\s+/g, ' '));
  }
  check('English and German differ', texts.en !== texts.de);
  check('English and Turkish differ', texts.en !== texts.tr);
  check('German and Turkish differ', texts.de !== texts.tr);

  // -- the how-to content is substantial, not a placeholder ----------------
  for (const l of LANGS) {
    check(`${l.code}: how-to panel explains rather than labels`,
      texts[l.code].length > 600, `${texts[l.code].length} chars`);
  }

  // -- the data-driven panel follows the language --------------------------
  await clickLanguage(page, 'Deutsch');
  const deCaption = await page.$eval('#slCaption', (n) => n.textContent.trim());
  await clickLanguage(page, 'Türkçe');
  const trCaption = await page.$eval('#slCaption', (n) => n.textContent.trim());
  check('decisions panel caption follows the language',
    deCaption.length > 20 && trCaption.length > 20 && deCaption !== trCaption,
    `de "${deCaption.slice(0, 28)}…" / tr "${trCaption.slice(0, 28)}…"`);

  // -- the choice survives a reload ----------------------------------------
  await clickLanguage(page, 'Deutsch');
  await page.reload({ waitUntil: 'networkidle2' });
  await new Promise((r) => setTimeout(r, 1500));
  const afterReload = await page.$eval('#howtoPanel h2', (n) => n.textContent.trim())
    .catch(() => '');
  check('language choice survives a reload', /was das ist/i.test(afterReload),
    afterReload.slice(0, 40));

  // -- nothing from the translation table may become an element ------------
  const injected = await page.$$eval('#howtoPanel script, #howtoPanel img', (n) => n.length);
  check('no script or image injected into the how-to panel', injected === 0);

  const real = errors.filter((e) => !/favicon|fonts\.g|ERR_BLOCKED|net::ERR_FAILED/i.test(e));
  check('no console errors', real.length === 0, real.slice(0, 2).join(' | '));

  await browser.close();
  const failed = results.filter((r) => !r.ok).length;
  console.log(`\n${results.length - failed}/${results.length} i18n browser checks passed`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error('ERROR:', e.message); process.exit(1); });
