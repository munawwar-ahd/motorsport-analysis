/* Headless browser checks for PIT WALL.
 *
 * Usage:
 *   npm install playwright
 *   node verify_page.js
 *
 * If Playwright's bundled Chromium is not installed, point PITWALL_CHROMIUM at
 * a Chrome/Chromium executable.
 */
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const PAGE_URL = process.env.PITWALL_URL || 'http://localhost:8000/index.html';
const ORIGIN = new URL(PAGE_URL).origin;
const EXE = process.env.PITWALL_CHROMIUM || undefined;
const OUT = __dirname;

function fail(message) {
  console.error('FAIL:', message);
  process.exitCode = 1;
}

(async () => {
  const browser = await chromium.launch({ headless: true, ...(EXE ? { executablePath: EXE } : {}) });
  const page = await browser.newPage({ viewport: { width: 1560, height: 1000 } });
  const errors = [];
  const external = [];
  page.on('console', (msg) => { if (msg.type() === 'error') errors.push('console: ' + msg.text()); });
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('requestfailed', (r) => errors.push('requestfailed: ' + r.url()));
  page.on('request', (r) => {
    const u = r.url();
    if (!u.startsWith(ORIGIN + '/') && !u.startsWith('data:')) external.push(u);
  });

  await page.goto(PAGE_URL, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => window.PITWALL && window.PITWALL.debug && window.PITWALL.debug(), null, { timeout: 20000 });
  await page.waitForTimeout(400);

  const initial = await page.evaluate(() => window.PITWALL.state());
  const debug = await page.evaluate(() => window.PITWALL.debug());
  fs.writeFileSync(path.join(OUT, 'page_debug.json'), JSON.stringify(debug, null, 2));

  if (initial.year !== 2011 || initial.raceId !== 843 || initial.lap !== 31) fail('default race state is not 2011/843/lap 31');
  if (initial.focusId !== 20 || initial.aheadId !== 13) fail('default focus/ahead is not VET/MAS');
  if (initial.playing) fail('page opens playing instead of paused');
  if (!debug || Math.abs(Object.values(debug.probs).reduce((a, b) => a + b, 0) - 1) > 1e-9) fail('probabilities do not sum to 1');

  const desktop = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
    towerRows: document.querySelectorAll('#towerBody tr').length,
    feedItems: document.querySelectorAll('#feed .feed-item').length,
    probRows: document.querySelectorAll('#probBars .prob-row').length,
    ucVerdict: document.getElementById('ucVerdict').textContent.trim(),
    ucP: document.getElementById('ucP').textContent,
  }));
  if (desktop.scrollWidth > desktop.innerWidth) fail('horizontal overflow at 1560 px');
  if (desktop.towerRows !== 23 || desktop.probRows !== 23) fail('default timing tower or probability bars are incomplete');
  if (!desktop.feedItems) fail('race feed is empty');

  // Circuit SVG and full-colour driver portraits on the replay view.
  await page.waitForFunction(() => {
    const p = document.getElementById('circuitPath');
    if (!p) return !!document.getElementById('circuitFallback');
    const b = p.getBBox();
    return b.width > 40 && b.height > 20;
  }, null, { timeout: 10000 });
  const circuit = await page.evaluate(() => {
    const p = document.getElementById('circuitPath');
    const b = p ? p.getBBox() : null;
    return {
      fallback: !!document.getElementById('circuitFallback'),
      width: b ? b.width : 0,
      height: b ? b.height : 0,
      viewBox: p ? p.ownerSVGElement.getAttribute('viewBox') : '',
      sf: !!document.querySelector('#circuitSvg .circuit-sf'),
      stroke: p ? getComputedStyle(p).strokeWidth : '',
    };
  });
  if (circuit.fallback || circuit.viewBox !== '0 0 220 130' || !circuit.sf) fail('circuit layout SVG is missing or incomplete');
  if (circuit.stroke !== '1.75px') fail('circuit track stroke is not 1.75px');
  await page.waitForFunction(() => {
    const imgs = [...document.querySelectorAll('#towerBody img.driver-img')];
    return imgs.length > 0 && imgs.every((i) => i.complete && i.naturalWidth > 0);
  }, null, { timeout: 10000 });
  const portraits = await page.evaluate(() => {
    const imgs = [...document.querySelectorAll('#towerBody img.driver-img')];
    return {
      count: imgs.length,
      loaded: imgs.filter((i) => i.complete && i.naturalWidth > 0).length,
      filters: [...new Set(imgs.map((i) => getComputedStyle(i).filter))],
    };
  });
  if (portraits.loaded !== portraits.count || portraits.filters.some((f) => f !== 'none')) {
    fail('timing-tower portraits failed to load or are not in full colour');
  }

  // Original constructor colours must reach the tower, probability bars and every chart.
  const team = await page.evaluate(async () => {
    const idx = await fetch('data/index.json').then((r) => r.json());
    const rgb = (hex) => `rgb(${parseInt(hex.slice(1, 3), 16)}, ${parseInt(hex.slice(3, 5), 16)}, ${parseInt(hex.slice(5, 7), 16)})`;
    const check = (els, prop) => els.map((el) => {
      const hex = el.dataset.teamColor || '';
      return { hex, actual: getComputedStyle(el)[prop], expected: rgb(hex) };
    });
    const tower = [...document.querySelectorAll('#towerBody tr[data-team-color]')].map((row) => {
      const hex = row.dataset.teamColor;
      return { hex, actual: getComputedStyle(row.querySelector('td')).borderLeftColor, expected: rgb(hex) };
    });
    const paths = check([...document.querySelectorAll(
      '#lapChartWrap path[data-team-color], #gapChartWrap path[data-team-color], #paceChartWrap path[data-team-color], #probChartWrap path[data-team-color]'
    )], 'stroke');
    const stints = check([...document.querySelectorAll('#strategyChartWrap rect[data-team-color]')], 'fill');
    const bars = [...document.querySelectorAll('#probBars .prob-row[data-team-color] .prob-fill')].map((fill) => {
      const hex = fill.closest('[data-team-color]').dataset.teamColor;
      return { hex, actual: getComputedStyle(fill).backgroundColor, expected: rgb(hex) };
    });
    const colors = [...new Set(tower.map((v) => v.hex))];
    const known = ['#FF8000', '#3671C6', '#E8002D', '#27F4D2', '#FF5F0F', '#469BFF'];
    return {
      refs: Object.keys(idx.constructorColors || {}).length,
      towerRows: tower.length,
      colors,
      knownOk: known.every((c) => colors.includes(c)),
      towerOk: tower.every((v) => v.actual === v.expected),
      paths: paths.length,
      pathsOk: paths.length > 20 && paths.every((v) => v.actual === v.expected),
      stints: stints.length,
      stintsOk: stints.length > 20 && stints.every((v) => v.actual === v.expected),
      bars: bars.length,
      barsOk: bars.length === 23 && bars.every((v) => v.actual === v.expected),
    };
  });
  if (team.refs !== 214 || team.towerRows !== 23 || team.colors.length < 8 || !team.knownOk) {
    fail('original constructor colours are missing from the timing tower');
  }
  if (!team.towerOk || !team.pathsOk || !team.stintsOk || !team.barsOk) {
    fail('team colours are not applied in the tower, probability bars and charts: ' + JSON.stringify(team));
  }
  const focusBadge = await page.evaluate(() => ({
    images: document.querySelectorAll('#focusBadge img.driver-img').length,
    text: document.getElementById('focusBadge').textContent.trim(),
  }));
  if (!focusBadge.text || focusBadge.images > 1) fail('focused-driver badge is incomplete');

  // Undercut sliders update the estimate, and Reset restores the live pair.
  const liveUc = await page.evaluate(() => ({
    gap: document.getElementById('ucGapVal').textContent,
    p: document.getElementById('ucP').textContent,
  }));
  await page.evaluate(() => {
    const el = document.getElementById('ucGap');
    el.value = '8';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await page.waitForTimeout(100);
  const movedUc = await page.evaluate(() => ({
    gap: document.getElementById('ucGapVal').textContent,
    p: document.getElementById('ucP').textContent,
  }));
  if (!movedUc.gap.startsWith('8.0') || movedUc.p === liveUc.p) fail('undercut slider did not update the estimate');
  await page.click('#ucReset');
  await page.waitForTimeout(100);
  const resetUc = await page.evaluate(() => ({
    gap: document.getElementById('ucGapVal').textContent,
    p: document.getElementById('ucP').textContent,
  }));
  if (resetUc.gap !== liveUc.gap || resetUc.p !== liveUc.p) fail('Reset to live did not restore the live undercut values');

  await page.screenshot({ path: path.join(OUT, 'screenshot-dark.png'), fullPage: true });

  await page.click('#themeBtn');
  await page.waitForTimeout(150);
  const light = await page.evaluate(() => ({
    theme: document.documentElement.dataset.theme,
    button: document.getElementById('themeBtn').textContent,
    bg: getComputedStyle(document.body).backgroundColor,
    fg: getComputedStyle(document.body).color,
    panel: getComputedStyle(document.querySelector('.panel')).backgroundColor,
  }));
  if (light.theme !== 'light' || light.bg !== 'rgb(255, 255, 255)' || light.fg !== 'rgb(0, 0, 0)') fail('light theme is not an inversion');
  await page.screenshot({ path: path.join(OUT, 'screenshot-light.png'), fullPage: true });
  await page.click('#themeBtn');

  // View switcher and all-time champions table.
  await page.click('#viewChampsBtn');
  await page.waitForFunction(() => window.PITWALL.view() === 'champions');
  const champs = await page.evaluate(async () => {
    const idx = await fetch('data/index.json').then((r) => r.json());
    const imgs = [...document.querySelectorAll('#champRows img.driver-img')];
    const rgb = (hex) => `rgb(${parseInt(hex.slice(1, 3), 16)}, ${parseInt(hex.slice(3, 5), 16)}, ${parseInt(hex.slice(5, 7), 16)})`;
    const chips = [...document.querySelectorAll('#champRows .team-chip[data-team-color]')];
    const chipColors = [...new Set(chips.map((c) => c.dataset.teamColor))];
    return {
      hash: location.hash,
      rows: document.querySelectorAll('#champRows .champ-row').length,
      expected: idx.champions.length,
      replayLinks: document.querySelectorAll('#champRows button[data-open-year]').length,
      expectedLinks: idx.champions.filter((c) => c.has_replay).length,
      hiddenMain: document.getElementById('main').hidden,
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      totalImages: imgs.length,
      imageFilters: [...new Set(imgs.map((i) => getComputedStyle(i).filter))],
      chips: chips.length,
      expectedChips: idx.champions.filter((c) => c.constructor && c.constructor.name).length,
      chipColors,
      chipsOk: chips.every((c) => getComputedStyle(c).backgroundColor === rgb(c.dataset.teamColor)),
      chipKnownOk: ['#E8002D', '#3671C6', '#FF8000', '#27F4D2'].every((c) => chipColors.includes(c)),
    };
  });
  if (champs.hash !== '#champions' || !champs.hiddenMain) fail('champions view is not synced with the URL hash');
  if (champs.rows !== champs.expected || champs.rows !== 77) fail('not all champion seasons rendered');
  if (champs.replayLinks !== champs.expectedLinks) fail('replayable champion links are missing');
  if (champs.scrollWidth > champs.innerWidth) fail('horizontal overflow on champions view at 1560 px');
  await page.waitForFunction(() => {
    const imgs = [...document.querySelectorAll('#champRows img.driver-img')];
    return imgs.length > 0 && imgs.every((i) => i.complete && i.naturalWidth > 0);
  }, null, { timeout: 15000 });
  const champImages = await page.evaluate(() => ({
    loaded: [...document.querySelectorAll('#champRows img.driver-img')].filter((i) => i.complete && i.naturalWidth > 0).length,
    total: document.querySelectorAll('#champRows img.driver-img').length,
  }));
  if (champImages.loaded !== champImages.total || champs.imageFilters.some((f) => f !== 'none')) {
    fail('champion portraits failed to load or are not in full colour');
  }
  if (champs.chips !== champs.expectedChips || !champs.chipsOk || !champs.chipKnownOk) {
    fail('champion constructor colour badges are missing or wrong: ' + JSON.stringify(champs));
  }
  await page.fill('#champSearch', '2026');
  await page.waitForTimeout(100);
  const filtered = await page.evaluate(() => document.querySelectorAll('#champRows .champ-row').length);
  if (filtered !== 1) fail('champion search filter did not narrow the table');
  await page.fill('#champSearch', '');
  const firstLink = page.locator('#champRows button[data-open-year]').first();
  const targetYear = Number(await firstLink.getAttribute('data-open-year'));
  const targetRace = Number(await firstLink.getAttribute('data-open-race'));
  await firstLink.click();
  await page.waitForFunction((t) => {
    const s = window.PITWALL.state();
    return window.PITWALL.view() === 'replay' && s.year === t.year && s.raceId === t.race;
  }, { year: targetYear, race: targetRace });
  const jumped = await page.evaluate(() => ({ hash: location.hash, view: window.PITWALL.view(), bbox: document.getElementById('circuitPath').getBBox().width }));
  if (jumped.hash !== '#replay' || jumped.view !== 'replay' || !(jumped.bbox > 40)) fail('OPEN REPLAY did not switch back to the replayed season');
  await page.evaluate(() => window.PITWALL.openRace(2011, 843, 31, 20));
  await page.waitForFunction(() => window.PITWALL.state().raceId === 843 && window.PITWALL.state().lap === 31);

  // Neutral shading: 2011 Canada is heavily neutralised; go to lap 30.
  await page.selectOption('#raceSel', '847');
  await page.waitForFunction(() => window.PITWALL.state().raceId === 847);
  await page.evaluate(() => window.PITWALL.go(30));
  await page.waitForTimeout(300);
  const neutral = await page.evaluate(() => {
    const ids = ['lapChartWrap', 'gapChartWrap', 'paceChartWrap', 'strategyChartWrap', 'probChartWrap'];
    return Object.fromEntries(ids.map((id) => [id, document.querySelectorAll('#' + id + ' .neutral-band').length]));
  });
  for (const [id, count] of Object.entries(neutral)) if (count < 1) fail('no neutral shading in ' + id);

  // Focus interaction and replay transport.
  const nextRow = page.locator('#towerBody tr[data-id]:not(.focus)').first();
  const nextId = Number(await nextRow.getAttribute('data-id'));
  await nextRow.click();
  const switched = await page.evaluate(() => window.PITWALL.state());
  if (switched.focusId !== nextId) fail('clicking a timing-tower row did not change focus');
  await page.click('.speed[data-speed="8"]');
  await page.click('#playBtn');
  await page.waitForTimeout(500);
  await page.click('#playBtn');
  const played = await page.evaluate(() => window.PITWALL.state());
  if (played.lap <= 30 || played.playing) fail('play/pause did not advance and pause');

  // A driver with laps but no results row.
  await page.selectOption('#seasonSel', '2026');
  await page.waitForFunction(() => window.PITWALL.state().year === 2026);
  await page.waitForTimeout(300);
  await page.selectOption('#raceSel', '1188');
  await page.waitForFunction(() => window.PITWALL.state().raceId === 1188);
  await page.waitForTimeout(300);
  const noResult = await page.evaluate(() => ({
    note: document.getElementById('towerNote').textContent,
    fit: window.PITWALL.debug().probs.FIT,
  }));
  if (!noResult.note.includes('FIT') || !noResult.note.includes('no result row in source data')) fail('no-result driver label is missing');
  if (typeof noResult.fit !== 'number') fail('no-result driver has no probability');

  // Mobile overflow after all interactions.
  await page.setViewportSize({ width: 400, height: 900 });
  await page.waitForTimeout(400);
  const mobile = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
    bodyWidth: document.body.scrollWidth,
    mainCols: getComputedStyle(document.querySelector('main')).gridTemplateColumns,
  }));
  if (mobile.scrollWidth > mobile.innerWidth || mobile.bodyWidth > mobile.innerWidth) fail('horizontal overflow at 400 px');
  if (!/^[0-9.]+px$/.test(mobile.mainCols)) fail('layout is not a single column at 400 px');
  await page.screenshot({ path: path.join(OUT, 'screenshot-400.png'), fullPage: true });

  await page.click('#viewChampsBtn');
  await page.waitForFunction(() => window.PITWALL.view() === 'champions');
  await page.waitForTimeout(200);
  const mobileChamps = await page.evaluate(() => ({
    rows: document.querySelectorAll('#champRows .champ-row').length,
    scrollWidth: document.documentElement.scrollWidth,
    bodyWidth: document.body.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  if (mobileChamps.rows !== 77) fail('champion rows missing at 400 px');
  if (mobileChamps.scrollWidth > mobileChamps.innerWidth || mobileChamps.bodyWidth > mobileChamps.innerWidth) fail('horizontal overflow on champions view at 400 px');
  await page.click('#viewReplayBtn');

  // Bottom RF Lab navigation tab and RF Lab dashboard checks.
  await page.setViewportSize({ width: 1560, height: 1000 });
  await page.waitForTimeout(200);
  const bottomNav = await page.evaluate(() => {
    const nav = document.getElementById('bottomNav');
    const link = document.getElementById('bottomRfLabBtn');
    return {
      visible: !!nav && !nav.hidden,
      href: link ? link.getAttribute('href') : null,
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    };
  });
  if (!bottomNav.visible || bottomNav.href !== 'rflab.html' || bottomNav.scrollWidth > bottomNav.innerWidth) {
    fail('bottom RF LAB tab is missing or causes horizontal overflow: ' + JSON.stringify(bottomNav));
  }

  await page.click('#bottomRfLabBtn');
  await page.waitForFunction(() => window.PITWALL_RF && window.PITWALL_RF.state().testRaces > 0, null, { timeout: 15000 });
  await page.waitForTimeout(300);

  const rfInitial = await page.evaluate(() => {
    const featRows = document.querySelectorAll('#featTable .feat-row').length;
    const stripBars = document.querySelectorAll('#treesStripSvg rect').length;
    const perfItems = document.querySelectorAll('#perfBody .perf-item').length;
    const treeTitle = document.querySelector('#treeTitle')?.textContent?.trim() || '';
    const forestAvg = document.querySelector('#forestAvgBox .forest-avg-val')?.textContent?.trim() || '';
    const finalDriver = document.querySelector('#finalBody .final-driver')?.textContent?.trim() || '';
    const pc = document.querySelector('#step4Card .profile-card');
    const pcPhoto = pc ? pc.querySelector('.profile-card__photo') : null;
    const pcHandle = pc ? pc.querySelector('.profile-card__handle')?.textContent?.trim() || '' : '';
    const pcContact = pc ? pc.querySelector('.profile-card__contact')?.textContent?.trim() || '' : '';
    return {
      url: location.pathname,
      race: document.getElementById('raceSel')?.value,
      lap: document.getElementById('lapSel')?.value,
      driver: document.getElementById('driverSel')?.value,
      featRows,
      stripBars,
      perfItems,
      treeTitle,
      forestAvg,
      finalDriver,
      pcCount: document.querySelectorAll('#step4Card .profile-card').length,
      pcPhotoLoaded: !!(pcPhoto && !pcPhoto.hidden && pcPhoto.complete && pcPhoto.naturalWidth > 0),
      pcHandle,
      pcContact,
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    };
  });
  if (
    rfInitial.featRows !== 5 ||
    rfInitial.stripBars !== 300 ||
    rfInitial.perfItems !== 6 ||
    !rfInitial.treeTitle.includes('#156') ||
    rfInitial.pcCount !== 1 ||
    !rfInitial.pcPhotoLoaded ||
    !rfInitial.pcHandle.startsWith('@') ||
    rfInitial.pcContact !== 'DT Lab'
  ) {
    fail('RF Explorer failed initial / ProfileCard checks: ' + JSON.stringify(rfInitial));
  }
  const rfBox = await page.locator('#step4Card .profile-card').boundingBox();
  if (!rfBox) fail('RF Lab ProfileCard bounding box missing');
  await page.mouse.move(rfBox.x + rfBox.width * 0.82, rfBox.y + rfBox.height * 0.25);
  await page.waitForTimeout(180);
  const rfTilt = await page.evaluate(() => {
    const pc = document.querySelector('#step4Card .profile-card');
    const cs = getComputedStyle(pc);
    return {
      active: parseFloat(cs.getPropertyValue('--pc-active')) || 0,
      rotY: cs.getPropertyValue('--pc-rotate-y').trim(),
    };
  });
  if (rfTilt.active <= 0.1 || rfTilt.rotY === '0deg' || rfTilt.rotY === '') {
    fail('RF Lab ProfileCard pointer tilt did not activate: ' + JSON.stringify(rfTilt));
  }
  await page.mouse.move(0, 0);
  await page.waitForTimeout(80);
  if (rfInitial.scrollWidth > rfInitial.innerWidth) fail('RF Lab horizontal overflow at 1560 px');

  // Test interactive Tree, Lap, Driver, and Race selectors.
  await page.click('.tree-pill[data-tree="0"]');
  await page.waitForTimeout(100);
  const tree1Title = await page.evaluate(() => document.querySelector('#treeTitle')?.textContent?.trim() || '');
  if (!tree1Title.includes('#1')) fail('Tree #1 quick button did not update Step 2: ' + tree1Title);

  await page.selectOption('#treeSel', '299');
  await page.waitForTimeout(100);
  const tree300Title = await page.evaluate(() => document.querySelector('#treeTitle')?.textContent?.trim() || '');
  if (!tree300Title.includes('#300')) fail('Tree #300 dropdown did not update Step 2: ' + tree300Title);

  await page.selectOption('#lapSel', '10');
  await page.waitForTimeout(120);
  const lap10State = await page.evaluate(() => ({
    lap: document.getElementById('lapSel')?.value,
    railSub: document.getElementById('railStep1Sub')?.textContent?.trim() || '',
    forestAvg: document.querySelector('#forestAvgBox .forest-avg-val')?.textContent?.trim() || '',
  }));
  if (lap10State.lap !== '10' || !lap10State.railSub.includes('Lap 10')) {
    fail('Lap selector did not update snapshot: ' + JSON.stringify(lap10State));
  }

  const secondDriverVal = await page.evaluate(() => {
    const sel = document.getElementById('driverSel');
    return sel && sel.options.length > 1 ? sel.options[1].value : null;
  });
  if (secondDriverVal) {
    await page.selectOption('#driverSel', secondDriverVal);
    await page.waitForTimeout(120);
    const afterDriver = await page.evaluate(() => ({
      finalDriver: document.querySelector('#finalBody .final-driver')?.textContent?.trim() || '',
      forestAvg: document.querySelector('#forestAvgBox .forest-avg-val')?.textContent?.trim() || '',
    }));
    if (afterDriver.finalDriver === rfInitial.finalDriver) {
      fail('Driver selector did not update Step 4 Final Prediction: ' + JSON.stringify(afterDriver));
    }
  }

  // Switch to another season/race (2024 British GP, rid 1132) and back to 2025 Abu Dhabi GP (rid 1168) for screenshot.
  await page.selectOption('#raceSel', '1132');
  await page.waitForFunction(() => window.PITWALL_RF.state().raceId === 1132, null, { timeout: 10000 });
  await page.waitForTimeout(150);
  const britishState = await page.evaluate(() => ({
    raceId: window.PITWALL_RF.state().raceId,
    finalText: document.querySelector('#finalBody')?.textContent || '',
  }));
  if (britishState.raceId !== 1132 || !britishState.finalText.includes('British GP')) {
    fail('Race selector did not load 2024 British GP: ' + JSON.stringify(britishState));
  }

  await page.evaluate(() => window.PITWALL_RF.selectRace(1168, 30, 830));
  await page.waitForFunction(() => window.PITWALL_RF.state().raceId === 1168 && window.PITWALL_RF.state().lap === 30, null, { timeout: 10000 });
  await page.evaluate(() => window.PITWALL_RF.setTree(155));
  await page.waitForTimeout(200);

  if (process.env.PITWALL_RF_SCREENSHOT_DIR) {
    await page.screenshot({ path: path.join(process.env.PITWALL_RF_SCREENSHOT_DIR, 'rflab-dark.png'), fullPage: true });
    await page.click('#themeBtn');
    await page.waitForTimeout(150);
    await page.screenshot({ path: path.join(process.env.PITWALL_RF_SCREENSHOT_DIR, 'rflab-light.png'), fullPage: true });
    await page.click('#themeBtn');
    await page.waitForTimeout(150);
  }

  // Mobile overflow check on RF Lab.
  await page.setViewportSize({ width: 400, height: 900 });
  await page.waitForTimeout(300);
  const rfMobile = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    bodyWidth: document.body.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  if (rfMobile.scrollWidth > rfMobile.innerWidth || rfMobile.bodyWidth > rfMobile.innerWidth) {
    fail('RF Lab horizontal overflow at 400 px: ' + JSON.stringify(rfMobile));
  }
  if (process.env.PITWALL_RF_SCREENSHOT_DIR) {
    await page.screenshot({ path: path.join(process.env.PITWALL_RF_SCREENSHOT_DIR, 'rflab-400.png'), fullPage: true });
  }

  // Navigate to DT Lab via bottom nav or top nav link and verify standalone Decision Tree Lab.
  await page.setViewportSize({ width: 1560, height: 1000 });
  await page.waitForTimeout(150);
  await page.click('.viewbar a[href="dtlab.html"]');
  await page.waitForFunction(() => window.PITWALL_DT && window.PITWALL_DT.state().testRaces > 0, null, { timeout: 15000 });
  await page.waitForTimeout(300);

  const dtInitial = await page.evaluate(() => {
    const featRows = document.querySelectorAll('#featTable .feat-row').length;
    const perfItems = document.querySelectorAll('#perfBody .perf-item').length;
    const pathItems = document.querySelectorAll('#pathList .path-item').length;
    const svgNodes = document.querySelectorAll('#treeSvg [data-nid]').length;
    const treeTitle = document.querySelector('#treeTitle')?.textContent?.trim() || '';
    const finalDriver = document.querySelector('#finalBody .final-driver')?.textContent?.trim() || '';
    const finalText = document.querySelector('#finalBody')?.textContent || '';
    const inspector = document.querySelector('#nodeInspector')?.textContent?.trim() || '';
    const pc = document.querySelector('#step3Card .profile-card');
    const pcPhoto = pc ? pc.querySelector('.profile-card__photo') : null;
    const pcHandle = pc ? pc.querySelector('.profile-card__handle')?.textContent?.trim() || '' : '';
    const pcContact = pc ? pc.querySelector('.profile-card__contact')?.textContent?.trim() || '' : '';
    return {
      url: location.pathname,
      st: window.PITWALL_DT.state(),
      featRows,
      perfItems,
      pathItems,
      svgNodes,
      treeTitle,
      finalDriver,
      hasPredicted: finalText.includes('Predicted:'),
      hasActual: finalText.includes('Actual class:'),
      teamColor: getComputedStyle(document.documentElement).getPropertyValue('--driver-team').trim(),
      pcCount: document.querySelectorAll('#step3Card .profile-card').length,
      pcPhotoLoaded: !!(pcPhoto && !pcPhoto.hidden && pcPhoto.complete && pcPhoto.naturalWidth > 0),
      pcHandle,
      pcContact,
      inspector,
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    };
  });
  if (
    dtInitial.featRows !== 5 ||
    dtInitial.perfItems !== 6 ||
    dtInitial.st.treeCount !== 1 ||
    dtInitial.st.nodeCount <= 0 ||
    dtInitial.pathItems !== dtInitial.st.stepsCount ||
    !dtInitial.treeTitle.includes('Standalone Decision Tree') ||
    !dtInitial.hasPredicted ||
    !dtInitial.hasActual ||
    dtInitial.pcCount !== 1 ||
    !dtInitial.pcPhotoLoaded ||
    !dtInitial.pcHandle.startsWith('@') ||
    dtInitial.pcContact !== 'RF Lab'
  ) {
    fail('DT Lab failed initial / ProfileCard verification: ' + JSON.stringify(dtInitial));
  }
  const dtBox = await page.locator('#step3Card .profile-card').boundingBox();
  if (!dtBox) fail('DT Lab ProfileCard bounding box missing');
  await page.mouse.move(dtBox.x + dtBox.width * 0.82, dtBox.y + dtBox.height * 0.25);
  await page.waitForTimeout(180);
  const dtTilt = await page.evaluate(() => {
    const pc = document.querySelector('#step3Card .profile-card');
    const cs = getComputedStyle(pc);
    return {
      active: parseFloat(cs.getPropertyValue('--pc-active')) || 0,
      rotY: cs.getPropertyValue('--pc-rotate-y').trim(),
    };
  });
  if (dtTilt.active <= 0.1 || dtTilt.rotY === '0deg' || dtTilt.rotY === '') {
    fail('DT Lab ProfileCard pointer tilt did not activate: ' + JSON.stringify(dtTilt));
  }
  await page.mouse.move(0, 0);
  await page.waitForTimeout(80);
  if (dtInitial.scrollWidth > dtInitial.innerWidth) fail('DT Lab horizontal overflow at 1560 px');

  // Toggle between Full Tree (all nodes) and Active Path, plus interactive node inspection.
  await page.click('#modeFullBtn');
  await page.waitForTimeout(150);
  const dtFullNodes = await page.evaluate(() => document.querySelectorAll('#treeSvg [data-nid]').length);
  if (dtFullNodes !== dtInitial.st.nodeCount) {
    fail(`Full Tree mode expected ${dtInitial.st.nodeCount} nodes, rendered ${dtFullNodes}`);
  }
  if (process.env.PITWALL_RF_SCREENSHOT_DIR) {
    await page.screenshot({ path: path.join(process.env.PITWALL_RF_SCREENSHOT_DIR, 'dtlab-fulltree.png'), fullPage: true });
  }
  await page.click('.path-item');
  await page.waitForTimeout(80);
  const dtInspRoot = await page.evaluate(() => document.querySelector('#nodeInspector')?.textContent || '');
  if (!dtInspRoot.includes('Root')) {
    fail('Clicking first path split did not update node inspector to Root: ' + dtInspRoot);
  }
  await page.click('#modePathBtn');
  await page.waitForTimeout(120);

  // Test interactive Lap, Driver, and Race selectors on DT Lab.
  await page.selectOption('#lapSel', '10');
  await page.waitForTimeout(120);
  const dtLap10 = await page.evaluate(() => ({
    lap: document.getElementById('lapSel')?.value,
    railSub: document.getElementById('railStep1Sub')?.textContent?.trim() || '',
    prob: window.PITWALL_DT.state().leafProb,
  }));
  if (dtLap10.lap !== '10' || !dtLap10.railSub.includes('Lap 10')) {
    fail('DT Lab lap selector did not update snapshot: ' + JSON.stringify(dtLap10));
  }

  const dtOtherDriver = await page.evaluate(() => {
    const sel = document.getElementById('driverSel');
    if (!sel) return null;
    const alt = [...sel.options].find((o) => o.value !== sel.value);
    return alt ? alt.value : null;
  });
  if (dtOtherDriver) {
    const beforeDriver = await page.evaluate(() => document.querySelector('#finalBody .final-driver')?.textContent?.trim() || '');
    await page.selectOption('#driverSel', dtOtherDriver);
    await page.waitForTimeout(120);
    const dtAfterDriver = await page.evaluate(() => document.querySelector('#finalBody .final-driver')?.textContent?.trim() || '');
    if (dtAfterDriver === beforeDriver) {
      fail('DT Lab driver selector did not update Step 3 Prediction Result');
    }
  }

  await page.selectOption('#raceSel', '1132');
  await page.waitForFunction(() => window.PITWALL_DT.state().raceId === 1132, null, { timeout: 10000 });
  await page.waitForTimeout(150);
  const dtBritish = await page.evaluate(() => ({
    raceId: window.PITWALL_DT.state().raceId,
    finalText: document.querySelector('#finalBody')?.textContent || '',
  }));
  if (dtBritish.raceId !== 1132 || !dtBritish.finalText.includes('British GP')) {
    fail('DT Lab race selector did not load 2024 British GP: ' + JSON.stringify(dtBritish));
  }

  await page.evaluate(() => window.PITWALL_DT.selectRace(1168, 30, 830));
  await page.waitForFunction(() => window.PITWALL_DT.state().raceId === 1168 && window.PITWALL_DT.state().lap === 30, null, { timeout: 10000 });
  await page.waitForTimeout(200);

  if (process.env.PITWALL_RF_SCREENSHOT_DIR) {
    await page.screenshot({ path: path.join(process.env.PITWALL_RF_SCREENSHOT_DIR, 'dtlab-dark.png'), fullPage: true });
    await page.click('#themeBtn');
    await page.waitForTimeout(150);
    await page.screenshot({ path: path.join(process.env.PITWALL_RF_SCREENSHOT_DIR, 'dtlab-light.png'), fullPage: true });
    await page.click('#themeBtn');
    await page.waitForTimeout(150);
  }

  // Mobile overflow check on DT Lab.
  await page.setViewportSize({ width: 400, height: 900 });
  await page.waitForTimeout(300);
  const dtMobile = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    bodyWidth: document.body.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  if (dtMobile.scrollWidth > dtMobile.innerWidth || dtMobile.bodyWidth > dtMobile.innerWidth) {
    fail('DT Lab horizontal overflow at 400 px: ' + JSON.stringify(dtMobile));
  }
  if (process.env.PITWALL_RF_SCREENSHOT_DIR) {
    await page.screenshot({ path: path.join(process.env.PITWALL_RF_SCREENSHOT_DIR, 'dtlab-400.png'), fullPage: true });
  }

  // Navigate back to Replay Console and verify bottom DT Lab tab on index.html.
  await page.setViewportSize({ width: 1560, height: 1000 });
  await page.click('.viewbar a[href="index.html"]');
  await page.waitForFunction(() => window.PITWALL && window.PITWALL.view() === 'replay', null, { timeout: 15000 });
  const dtBottomNav = await page.evaluate(() => {
    const link = document.getElementById('bottomDtLabBtn');
    return { exists: !!link, href: link ? link.getAttribute('href') : null, text: link ? link.textContent.trim() : '' };
  });
  if (!dtBottomNav.exists || dtBottomNav.href !== 'dtlab.html') {
    fail('Bottom DT LAB tab missing on index.html: ' + JSON.stringify(dtBottomNav));
  }

  if (external.length) fail('external runtime requests: ' + [...new Set(external)].join(', '));
  if (errors.length) {
    console.error(errors.join('\n'));
    fail(errors.length + ' browser console/page errors');
  }

  console.log('Default:', JSON.stringify(initial));
  console.log('Desktop:', JSON.stringify(desktop));
  console.log('Circuit SVG:', JSON.stringify(circuit));
  console.log('Replay portraits:', JSON.stringify(portraits));
  console.log('Team colours:', JSON.stringify(team));
  console.log('Champions:', JSON.stringify({
    rows: champs.rows,
    replayLinks: champs.replayLinks,
    filterRows: filtered,
    images: champImages,
    chips: champs.chips,
    chipColors: champs.chipColors.length,
  }));
  console.log('Mobile champions:', JSON.stringify(mobileChamps));
  console.log('Light:', JSON.stringify(light));
  console.log('Neutral bands:', JSON.stringify(neutral));
  console.log('After focus/play:', JSON.stringify(played));
  console.log('No-result:', JSON.stringify(noResult));
  console.log('Mobile:', JSON.stringify(mobile));
  console.log('RF Lab:', JSON.stringify({ rfInitial, lap10State, britishState, rfMobile }));
  console.log('DT Lab:', JSON.stringify({ dtInitial, dtFullNodes, dtLap10, dtBritish, dtMobile, dtBottomNav }));
  console.log('Console errors: 0');
  console.log(process.exitCode ? 'FAILED' : 'PASS');
  await browser.close();
})().catch((e) => { console.error('FATAL', e); process.exit(1); });
