// Builds report/Group_Project_Slides.pptx from the slide sources in report/slides/*.html.
//   node report/build_slides.js <apply_theme.js> [output.pptx]
// Needs pptxgenjs (npm install pptxgenjs). apply_theme.js writes the theme colours into the file.
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');

const ROOT = path.resolve(__dirname, '..');
const SRC = path.join(__dirname, 'slides');
const { applyTheme } = require(path.resolve(process.argv[2]));
const OUT = process.argv[3] || path.join(__dirname, 'Group_Project_Slides.pptx');

const ORDER = ['cover', 'agenda', 'problem', 'background', 'fewshot', 'data', 'pipeline', 'isolation', 'adapters', 'detection',
  'detchart', 'labels', 'curves', 'fulldata', 'bug', 'bugimages', 'confusion', 'shortcut', 'cellarea', 'newpatients', 'v11fig',
  'adaptation', 'negative', 'ablations', 'devitchart', 'prototype', 'calibration', 'limitations', 'repro', 'conclusion', 'thanks'];
const SECTIONS = { cover: 'Introduction', pipeline: 'Method', detection: 'Results', prototype: 'Prototype and conclusions' };
const FIGURES = {  // figure of each slide, in the order the images appear in its source
  background: ['report/figures/datasets_en.png'], pipeline: ['output/figures/system_architecture.png'],
  isolation: ['report/figures/segmentation_en.png'], detchart: ['report/figures/detection_en.png'],
  curves: ['report/figures/fewshot_en.png'], fulldata: ['report/figures/full_training_en.png'],
  bugimages: ['report/figures/preprocessing_en.png'], confusion: ['report/figures/aml_confusion_en.png'],
  cellarea: ['report/figures/cell_area_en.png'], v11fig: ['report/figures/v11_en.png'],
  ablations: ['report/figures/ssl_en.png', 'report/figures/stain_ablation_en.png'], devitchart: ['report/figures/devit_en.png'],
  prototype: ['report/figures/heatmaps_en.png'], calibration: ['report/figures/reliability_en.png'],
};
const LOGO = 'report/figures/usth_logo.png';
const FOOTER = 'Few-shot Learning in Blood Cancer Cell Detection · USTH · Group 33';

const THEME = { name: 'USTH few-shot', headFontFace: 'Arial', bodyFontFace: 'Calibri',
  colors: { dk1: '1B2140', lt1: 'FFFFFF', dk2: '273895', lt2: 'EEF1FA', accent1: '273895', accent2: 'EE1D23', accent3: '5D6680',
    accent4: 'FDECEC', accent5: '1F8A5B', accent6: 'B26A00', hlink: '273895', folHlink: '5D6680' } };

// ---------- source parsing
const decode = s => s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&nbsp;/g, ' ');
const plain = s => decode(s.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim();
const first = (html, re) => { const m = html.match(re); return m ? m[1] : null; };
function inline(html) {  // text with <b> kept as bold runs
  const out = [];
  html.split(/(<b>[\s\S]*?<\/b>)/).forEach(part => {
    const bold = part.startsWith('<b>');
    const text = decode(part.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ');
    if (text) out.push({ text, bold });
  });
  return out;
}
function parseCard(red, inner) {
  const items = [];
  const re = /<p class="(num|mid|label)"[^>]*>([\s\S]*?)<\/p>|<h3[^>]*>([\s\S]*?)<\/h3>|<li[^>]*>([\s\S]*?)<\/li>/g;
  let m;
  while ((m = re.exec(inner))) {
    if (m[1]) items.push({ kind: m[1], runs: inline(m[2]) });
    else if (m[3] !== undefined) items.push({ kind: 'h3', runs: inline(m[3]) });
    else items.push({ kind: 'li', runs: inline(m[4]) });
  }
  return { red, items };
}
function parse(id) {
  const html = fs.readFileSync(path.join(SRC, id + '.html'), 'utf8');
  const body = html.replace(/<aside>[\s\S]*<\/aside>/, '').replace(/<div class="footer">[\s\S]*?<\/div>\s*<p>[\s\S]*?<\/div>/, '');
  const cards = [];
  let m;
  const cardRe = /<div class="card( red)?[^"]*"[^>]*>([\s\S]*?)<\/div>/g;
  while ((m = cardRe.exec(body))) cards.push(parseCard(Boolean(m[1]), m[2]));
  const tables = [];
  const tableRe = /<table>([\s\S]*?)<\/table>/g;
  while ((m = tableRe.exec(body))) tables.push(m[1].split('</tr>').filter(r => r.includes('<t')).map(r => {
    const cells = []; let c; const cellRe = /<(th|td)[^>]*>([\s\S]*?)<\/\1>/g;
    while ((c = cellRe.exec(r))) cells.push({ head: c[1] === 'th', text: plain(c[2]) });
    return cells;
  }));
  const alts = []; const altRe = /<img[^>]*alt="([^"]*)"/g;
  while ((m = altRe.exec(body))) alts.push(decode(m[1]));
  return { id, body, eyebrow: plain(first(body, /<p class="eyebrow"[^>]*>([\s\S]*?)<\/p>/) || ''),
    title: plain(first(body, /<h[12][^>]*>([\s\S]*?)<\/h[12]>/) || ''),
    lead: plain(first(body, /<p class="lead"[^>]*>([\s\S]*?)<\/p>/) || ''),
    small: plain(first(body, /<p class="small"[^>]*>([\s\S]*?)<\/p>/) || ''),
    notes: plain(first(html, /<aside>([\s\S]*?)<\/aside>/) || ''), cards, tables, alts };
}
function pngSize(file) { const b = fs.readFileSync(file); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }

// ---------- deck
const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';  // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'Few-shot Learning in Blood Cancer Cell Detection';
pres.author = 'Group 33, USTH';
const C = pres.SchemeColor;
const X0 = 0.6, W = 12.13, Y0 = 2.2, YB = 6.75;

pres.defineSlideMaster({ title: 'Content', background: { color: THEME.colors.lt1 }, objects: [
  { placeholder: { options: { name: 'eyebrow', type: 'body', x: X0, y: 0.42, w: W, h: 0.34, fontSize: 13, bold: true, color: C.accent2, margin: 0, valign: 'top' }, text: '' } },
  { placeholder: { options: { name: 'title', type: 'title', x: X0, y: 0.8, w: W, h: 1.25, fontSize: 32, bold: true, color: C.text2, margin: 0, valign: 'top', align: 'left' }, text: '' } },
  { text: { text: FOOTER, options: { x: X0, y: 7.02, w: 9, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
], slideNumber: { x: 12.1, y: 7.02, w: 0.63, h: 0.3, fontSize: 10, color: THEME.colors.accent3, align: 'right' } });
pres.defineSlideMaster({ title: 'Dark', background: { color: THEME.colors.dk2 }, objects: [
  { placeholder: { options: { name: 'eyebrow', type: 'body', x: 0.9, y: 1.5, w: 11.5, h: 0.36, fontSize: 14, bold: true, color: C.background2, margin: 0, valign: 'top' }, text: '' } },
  { placeholder: { options: { name: 'title', type: 'title', x: 0.9, y: 2.0, w: 11.5, h: 1.9, fontSize: 38, bold: true, color: C.background1, margin: 0, valign: 'top', align: 'left' }, text: '' } },
  { text: { text: FOOTER, options: { x: X0, y: 7.02, w: 9, h: 0.3, fontSize: 10, color: C.background2, margin: 0 } } },
], slideNumber: { x: 12.1, y: 7.02, w: 0.63, h: 0.3, fontSize: 10, color: THEME.colors.lt2, align: 'right' } });

const darkFooter = [{ text: { text: FOOTER, options: { x: X0, y: 7.02, w: 9, h: 0.3, fontSize: 10, color: C.background2, margin: 0 } } }];
const darkNumber = { x: 12.1, y: 7.02, w: 0.63, h: 0.3, fontSize: 10, color: THEME.colors.lt2, align: 'right' };
pres.defineSlideMaster({ title: 'Cover', background: { color: THEME.colors.dk2 }, objects: [
  { placeholder: { options: { name: 'eyebrow', type: 'body', x: 0.9, y: 0.9, w: 7.6, h: 0.36, fontSize: 14, bold: true, color: C.background2, margin: 0, valign: 'top' }, text: '' } },
  { placeholder: { options: { name: 'title', type: 'title', x: 0.9, y: 1.4, w: 7.6, h: 2.0, fontSize: 40, bold: true, color: C.background1, margin: 0, valign: 'top', align: 'left' }, text: '' } },
  ...darkFooter], slideNumber: darkNumber });
pres.defineSlideMaster({ title: 'Closing', background: { color: THEME.colors.dk2 }, objects: [
  { placeholder: { options: { name: 'title', type: 'title', x: 0.9, y: 3.3, w: 11.5, h: 1.2, fontSize: 54, bold: true, color: C.background1, margin: 0, valign: 'top', align: 'left' }, text: '' } },
  ...darkFooter], slideNumber: darkNumber });

let section = null;
function newSlide(s, master) {
  if (SECTIONS[s.id]) { section = SECTIONS[s.id]; pres.addSection({ title: section }); }
  const slide = pres.addSlide({ masterName: master, sectionTitle: section });
  if (s.eyebrow) slide.addText(s.eyebrow.toUpperCase(), { placeholder: 'eyebrow' });
  if (s.title) slide.addText(s.title, { placeholder: 'title' });
  if (s.notes) slide.addNotes(s.notes);
  return slide;
}
const SIZE = { num: 44, mid: 36, h3: 20, label: 15, li: 16 };
function cardRuns(card, scale = 1) {
  const runs = [];
  card.items.forEach((item, i) => {
    const last = i === card.items.length - 1;
    const base = { fontSize: Math.round(SIZE[item.kind] * scale), paraSpaceAfter: item.kind === 'li' ? 9 : 6,
      color: (item.kind === 'num' || item.kind === 'mid') ? (card.red ? C.accent2 : C.text2) : C.text1,
      bold: item.kind !== 'label' && item.kind !== 'li' };
    if (item.kind === 'num' || item.kind === 'mid' || item.kind === 'h3') base.fontFace = THEME.headFontFace;
    if (item.kind === 'li') base.bullet = true;
    item.runs.forEach((r, j) => runs.push({ text: r.text, options: { ...base, bold: base.bold || r.bold,
      breakLine: j === item.runs.length - 1 && !last } }));
  });
  return runs;
}
function card(slide, c, x, y, w, h, opts = {}) {
  slide.addText(cardRuns(c, opts.scale), { x, y, w, h, shape: pres.ShapeType.roundRect, rectRadius: 0.1, isTextBox: true,
    fill: { color: c.red ? C.accent4 : C.background2 }, margin: [14, 18, 14, 18], valign: opts.valign || 'top', align: 'left',
    objectName: 'Card' });
}
function row(slide, cards, y, h, opts = {}) {
  const gap = 0.3, x = opts.x || X0, total = opts.w || W, w = (total - gap * (cards.length - 1)) / cards.length;
  cards.forEach((c, i) => card(slide, c, x + i * (w + gap), y, w, h, opts));
}
function stack(slide, cards, x, y, w, h, opts = {}) {
  const gap = 0.3, each = (h - gap * (cards.length - 1)) / cards.length;
  cards.forEach((c, i) => card(slide, c, x, y + i * (each + gap), w, each, opts));
}
function figure(slide, file, alt, x, y, w, h) {
  const [pw, ph] = pngSize(path.join(ROOT, file));
  const k = Math.min(w / pw, h / ph), fw = pw * k, fh = ph * k;
  slide.addImage({ path: path.join(ROOT, file), x: x + (w - fw) / 2, y: y + (h - fh) / 2, w: fw, h: fh, altText: alt, objectName: 'Figure' });
}
function table(slide, rows, x, y, w, colW, opts = {}) {
  const fontSize = opts.fontSize || 16, rowH = opts.rowH || 0.46;
  const data = rows.map((r, ri) => r.map((c, ci) => ({ text: c.text, options: { bold: c.head || Boolean(opts.boldLast && ri === rows.length - 1),
    color: c.head ? C.background1 : C.text1, fill: { color: c.head ? C.text2 : (ri % 2 ? C.background1 : C.background2) },
    align: ci < (opts.leftCols || 1) ? 'left' : 'right', valign: 'middle', fontSize, margin: [4, 10, 4, 10] } })));
  slide.addTable(data, { x, y, w, colW, rowH, border: { type: 'solid', pt: 0.75, color: 'DFE3EE' }, objectName: 'Table' });
}
function note(slide, text, y, h = 0.75) {
  slide.addText(text, { x: X0, y, w: W, h, fontSize: 14, color: C.accent3, margin: 0, valign: 'top', isTextBox: true, objectName: 'Note' });
}

const BUILD = {
  cover(s) {
    const slide = pres.addSlide({ masterName: 'Cover', sectionTitle: section });
    slide.addNotes(s.notes);
    slide.addText(s.eyebrow.toUpperCase(), { placeholder: 'eyebrow' });
    slide.addText(s.title, { placeholder: 'title' });
    slide.addText(s.lead, { x: 0.9, y: 3.55, w: 7.4, h: 1.1, fontSize: 18, color: C.background2, margin: 0, valign: 'top', isTextBox: true });
    slide.addShape(pres.ShapeType.roundRect, { x: 9.0, y: 1.2, w: 3.6, h: 2.1, rectRadius: 0.12, fill: { color: C.background1 }, objectName: 'Logo panel' });
    figure(slide, LOGO, 'USTH, Vietnam France University logo', 9.25, 1.4, 3.1, 1.7);
    const names = [...s.body.matchAll(/<p class="text">([^<]*)<\/p>/g)].map(m => decode(m[1])).filter(n => !/Supervisor|ICT Lab/.test(n));
    const col = part => part.map((n, i) => ({ text: n, options: { fontSize: 16, color: C.background1, breakLine: i < part.length - 1, paraSpaceAfter: 4 } }));
    slide.addText('MEMBERS', { x: 0.9, y: 5.0, w: 3, h: 0.3, fontSize: 12, bold: true, color: C.background2, margin: 0, isTextBox: true });
    slide.addText(col(names.slice(0, 3)), { x: 0.9, y: 5.35, w: 3.2, h: 1.2, margin: 0, valign: 'top', isTextBox: true });
    slide.addText(col(names.slice(3)), { x: 4.2, y: 5.35, w: 3.2, h: 1.2, margin: 0, valign: 'top', isTextBox: true });
    slide.addText('SUPERVISOR', { x: 9.0, y: 5.0, w: 3.6, h: 0.3, fontSize: 12, bold: true, color: C.background2, margin: 0, isTextBox: true });
    slide.addText([{ text: 'Mr. Huynh Vinh Nam', options: { fontSize: 16, color: C.background1, breakLine: true, paraSpaceAfter: 4 } },
      { text: 'ICT Lab · December 2026', options: { fontSize: 16, color: C.background2 } }],
      { x: 9.0, y: 5.35, w: 3.6, h: 1.2, margin: 0, valign: 'top', isTextBox: true });
  },
  agenda(s) {
    const slide = newSlide(s, 'Content');
    const items = [...s.body.matchAll(/<p class="mid"[^>]*>(\d+)<\/p><div><h3>([^<]*)<\/h3><p class="text">([^<]*)<\/p>/g)];
    const w = (W - 0.3) / 2, h = 1.3;
    items.forEach((m, i) => {
      const x = X0 + (i % 2) * (w + 0.3), y = Y0 + Math.floor(i / 2) * (h + 0.3);
      slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.1, fill: { color: C.background2 }, objectName: 'Agenda item' });
      slide.addText(m[1], { x: x + 0.25, y, w: 1.0, h, fontSize: 36, bold: true, color: C.accent2, fontFace: THEME.headFontFace, margin: 0, valign: 'middle', isTextBox: true });
      slide.addText([{ text: decode(m[2]), options: { fontSize: 20, bold: true, color: C.text2, fontFace: THEME.headFontFace, breakLine: true, paraSpaceAfter: 4 } },
        { text: decode(m[3]), options: { fontSize: 15, color: C.text1 } }], { x: x + 1.3, y, w: w - 1.5, h, margin: 0, valign: 'middle', isTextBox: true });
    });
  },
  problem(s) {
    const slide = newSlide(s, 'Content');
    slide.addText(s.lead, { x: X0, y: Y0, w: W, h: 1.4, fontSize: 20, color: C.text1, margin: 0, valign: 'top', isTextBox: true });
    row(slide, s.cards, 3.85, 2.7, { scale: 1.15 });
  },
  background(s) {
    const slide = newSlide(s, 'Content');
    figure(slide, FIGURES.background[0], s.alts[0], X0, Y0, W, 2.7);
    row(slide, s.cards, 5.1, 1.7);
  },
  fewshot(s) { const slide = newSlide(s, 'Content'); row(slide, s.cards, Y0, 3.45, { scale: 1.2 }); note(slide, s.small, 5.9); },
  data(s) {
    const slide = newSlide(s, 'Content');
    table(slide, s.tables[0], X0, Y0 - 0.1, W, [3.3, 5.63, 3.2], { rowH: 0.42, leftCols: 3 });
    row(slide, s.cards, 4.6, 2.15, { scale: 1.05 });
  },
  pipeline(s) { const slide = newSlide(s, 'Content'); figure(slide, FIGURES.pipeline[0], s.alts[0], X0, Y0, W, 4.6); },
  isolation(s) {
    const slide = newSlide(s, 'Content');
    figure(slide, FIGURES.isolation[0], s.alts[0], X0, Y0, W, 2.7);
    row(slide, s.cards, 5.1, 1.7);
  },
  adapters(s) {
    const slide = newSlide(s, 'Content');
    table(slide, s.tables[0], X0, Y0, W, [3.3, 6.0, 2.83], { rowH: 0.55, fontSize: 17, leftCols: 2 });
    note(slide, s.small, 5.8);
  },
  detection(s) { const slide = newSlide(s, 'Content'); row(slide, s.cards, Y0, 3.3, { scale: 1.2 }); note(slide, s.small, 5.8); },
  detchart(s) { const slide = newSlide(s, 'Content'); figure(slide, FIGURES.detchart[0], s.alts[0], X0, Y0, W, 4.5); },
  labels(s) {
    const slide = newSlide(s, 'Content');
    table(slide, s.tables[0], X0, Y0, 6.6, [3.0, 1.8, 1.8], { rowH: 0.55, fontSize: 17 });
    card(slide, s.cards[0], 7.5, Y0, 5.23, 3.3, { scale: 1.15 });
    note(slide, s.small, 5.8);
  },
  curves(s) { const slide = newSlide(s, 'Content'); figure(slide, FIGURES.curves[0], s.alts[0], X0, Y0, W, 3.75); note(slide, s.small, 6.1, 0.7); },
  fulldata(s) {
    const slide = newSlide(s, 'Content');
    table(slide, s.tables[0], X0, Y0 + 0.3, 5.9, [2.3, 1.2, 1.2, 1.2], { rowH: 0.55, boldLast: true });
    figure(slide, FIGURES.fulldata[0], s.alts[0], 6.8, Y0, 5.93, 3.6);
    note(slide, s.small, 6.05, 0.7);
  },
  bug(s) {
    const slide = newSlide(s, 'Content');
    card(slide, s.cards[0], X0, Y0, 7.3, 3.5, { scale: 1.1 });
    card(slide, s.cards[1], 8.2, Y0, 4.53, 3.5, { valign: 'middle', scale: 1.05 });
    note(slide, s.small, 5.95);
  },
  bugimages(s) {
    const slide = newSlide(s, 'Content');
    figure(slide, FIGURES.bugimages[0], s.alts[0], X0, Y0, 6.3, 4.6);
    stack(slide, s.cards, 7.2, Y0 + 0.2, 5.53, 4.1, { scale: 1.15 });
  },
  confusion(s) { const slide = newSlide(s, 'Content'); figure(slide, FIGURES.confusion[0], s.alts[0], X0, Y0, W, 4.5); },
  shortcut(s) {
    const slide = newSlide(s, 'Dark');
    slide.addText(s.lead, { x: 0.9, y: 4.15, w: 11.3, h: 2.2, fontSize: 18, color: C.background2, margin: 0, valign: 'top', isTextBox: true });
  },
  cellarea(s) {
    const slide = newSlide(s, 'Content');
    figure(slide, FIGURES.cellarea[0], s.alts[0], X0, Y0, 7.4, 4.3);
    table(slide, s.tables[0], 8.3, Y0 + 0.6, 4.43, [2.03, 1.2, 1.2], { rowH: 0.55, boldLast: true });
  },
  newpatients(s) {
    const slide = newSlide(s, 'Content');
    table(slide, s.tables[0], X0, Y0 + 0.2, 6.9, [3.1, 1.9, 1.9], { rowH: 0.6 });
    card(slide, s.cards[0], 7.8, Y0, 4.93, 3.2, { scale: 1.1 });
    note(slide, s.small, 5.75);
  },
  v11fig(s) { const slide = newSlide(s, 'Content'); figure(slide, FIGURES.v11fig[0], s.alts[0], X0, Y0, W, 3.7); note(slide, s.small, 6.05, 0.7); },
  adaptation(s) { const slide = newSlide(s, 'Content'); row(slide, s.cards, Y0, 3.1, { scale: 1.15 }); note(slide, s.small, 5.65); },
  negative(s) { const slide = newSlide(s, 'Content'); row(slide, s.cards, Y0, 4.3, { scale: 1.2 }); },
  ablations(s) {
    const slide = newSlide(s, 'Content');
    const w = (W - 0.3) / 2;
    FIGURES.ablations.forEach((f, i) => figure(slide, f, s.alts[i], X0 + i * (w + 0.3), Y0, w, 2.6));
    row(slide, s.cards, 5.0, 1.7, { scale: 1.05 });
  },
  devitchart(s) { const slide = newSlide(s, 'Content'); figure(slide, FIGURES.devitchart[0], s.alts[0], X0, Y0 + 0.1, W, 3.7); note(slide, s.small, 6.1, 0.7); },
  prototype(s) {
    const slide = newSlide(s, 'Content');
    figure(slide, FIGURES.prototype[0], s.alts[0], X0, Y0, W, 2.65);
    row(slide, s.cards, 5.05, 1.75);
  },
  calibration(s) {
    const slide = newSlide(s, 'Content');
    figure(slide, FIGURES.calibration[0], s.alts[0], X0, Y0, 5.9, 4.6);
    stack(slide, s.cards, 7.0, Y0 + 0.2, 5.73, 4.2, { scale: 1.2 });
  },
  limitations(s) {
    const slide = newSlide(s, 'Content');
    row(slide, s.cards.slice(0, 2), Y0, 2.1, { scale: 1.2 });
    row(slide, s.cards.slice(2), Y0 + 2.4, 2.1, { scale: 1.2 });
  },
  repro(s) { const slide = newSlide(s, 'Content'); row(slide, s.cards, Y0, 3.4, { scale: 1.2 }); note(slide, s.small, 5.9); },
  conclusion(s) { const slide = newSlide(s, 'Content'); row(slide, s.cards, Y0, 4.5, { scale: 1.2 }); },
  thanks(s) {
    const slide = pres.addSlide({ masterName: 'Closing', sectionTitle: section });
    slide.addNotes(s.notes);
    slide.addShape(pres.ShapeType.roundRect, { x: 0.9, y: 0.9, w: 3.0, h: 1.75, rectRadius: 0.12, fill: { color: C.background1 }, objectName: 'Logo panel' });
    figure(slide, LOGO, 'USTH, Vietnam France University logo', 1.1, 1.05, 2.6, 1.45);
    slide.addText(s.title, { placeholder: 'title' });
    slide.addText(s.lead, { x: 0.9, y: 4.6, w: 11.5, h: 0.6, fontSize: 22, color: C.background2, margin: 0, isTextBox: true });
  },
};

(async () => {
  for (const id of ORDER) {
    const s = parse(id);
    if (SECTIONS[id] && (id === 'cover')) { section = SECTIONS[id]; pres.addSection({ title: section }); }
    BUILD[id](s);
  }
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log('written', OUT);
})();
