const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, PageBreak, TableOfContents, Footer, PageNumber, BorderStyle, ShadingType, LevelFormat,
  SequentialIdentifier, VerticalAlign,
} = require('docx');

const ROOT = path.resolve(__dirname, '..').replace(/\\/g, '/');
const FIG = f => path.join(ROOT, 'output/figures', f);
const LOGO = process.argv[2];
const OUT = process.argv[3];
const FONT = 'Times New Roman';
const PENDING = new Set();  // keys of numbers still running overnight

// ---------- helpers
function runs(text, base = {}) {
  // **bold**, *italic*, [[pending]] (yellow highlight)
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\[\[[^\]]+\]\])/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith('[[')) out.push(new TextRun({ text: t.slice(2, -2), highlight: 'yellow', ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 300 }, ...opts });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)], pageBreakBefore: true });
const H2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = t => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (text, level = 0) => new Paragraph({ children: runs(text), numbering: { reference: 'bullets', level }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 288 } });
const N = text => new Paragraph({ children: runs(text), numbering: { reference: 'numbers', level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 288 } });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}
function figure(file, caption, width = 6.3) {
  const [w, h] = pngSize(file);
  const px = width * 96;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: 'png', data: fs.readFileSync(file), transformation: { width: px, height: px * h / w },
        altText: { title: caption, description: caption, name: path.basename(file) } })] }),
    new Paragraph({ style: 'Caption', alignment: AlignmentType.CENTER,
      children: [new TextRun('Figure '), new SequentialIdentifier('Figure'), new TextRun(': ' + caption)] }),
  ];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: '999999' };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, caption) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, i, head) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    shading: head ? { fill: 'DCE6F1', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(text), { size: 20, bold: head || undefined }) })],
  });
  return [
    new Paragraph({ style: 'Caption', alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 60 },
      children: [new TextRun('Table '), new SequentialIdentifier('Table'), new TextRun(': ' + caption)] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true)) }),
        ...rows.map(r => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false)) }))] }),
    new Paragraph({ spacing: { after: 80 }, children: [] }),
  ];
}
const center = (text, size, opts = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: opts.after ?? 120 },
  children: [new TextRun({ text, size, bold: opts.bold, italics: opts.italics })] });

// ---------- cover (layout follows the template's first page)
const members = [['Tăng Khôi Nguyên', '2410727'], ['Bùi Tuấn Nguyên', '2410716'], ['Thân Trọng Khải', '2410491'],
  ['Nguyễn Đức Khang', '2410433'], ['Lê Trọng Tiến', '23BA14280'], ['Hoàng Kỳ Duyên', '22BI13128']];
const [lw, lh] = pngSize(LOGO);
const cover = [
  center('Group Project Development Final Report', 24, { after: 240 }),
  center('Few-shot Learning in Blood Cancer Cell Detection', 40, { bold: true, after: 240 }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [new ImageRun({ type: 'png', data: fs.readFileSync(LOGO),
    transformation: { width: 380, height: 380 * lh / lw }, altText: { title: 'USTH logo', description: 'University of Science and Technology of Hanoi logo', name: 'logo' } })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs('Group 33 - ICT and Data Science', { size: 24 }) }),
  center('Members', 24, { italics: true }),
  ...members.map(([n, id]) => new Paragraph({ spacing: { after: 40 }, indent: { left: 3100 },
    tabStops: [{ type: 'left', position: 3100 + 2600 }], children: [new TextRun({ text: n, size: 24 }), new TextRun({ text: '\t' + id, size: 24 })] })),
  new Paragraph({ spacing: { after: 200 }, children: [] }),
  center('Supervisor', 24, { italics: true }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 }, children: runs('Mr. Huynh Vinh Nam', { size: 24 }) }),
  center('ICT Lab', 24, { italics: true }),
  center('December, 2026', 24, { italics: true }),
];

// ---------- content (report/content.js)
const body = require('./content.js')({ P, H1, H2, H3, B, N, figure, table, Paragraph, TextRun, path, ROOT });

// ---------- front matter: TOC and lists (as in the template)
const front = [
  new Paragraph({ children: [new TextRun({ text: 'Table of Content', bold: true, italics: true, size: 32 })], spacing: { after: 200 }, pageBreakBefore: true }),
  new TableOfContents('Table of Content', { hyperlink: true, headingStyleRange: '1-2' }),
  new Paragraph({ children: [new TextRun({ text: 'List of Figures', bold: true, italics: true, size: 32 })], spacing: { after: 200 }, pageBreakBefore: true }),
  new TableOfContents('List of Figures', { hyperlink: true, captionLabel: 'Figure' }),
  new Paragraph({ children: [new TextRun({ text: 'List of Tables', bold: true, italics: true, size: 32 })], spacing: { before: 400, after: 200 } }),
  new TableOfContents('List of Tables', { hyperlink: true, captionLabel: 'Table' }),
];

const doc = new Document({
  features: { updateFields: true },
  creator: 'Few-shot Blood Cell group',
  title: 'Few-shot Learning in Blood Cancer Cell Detection',
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 240, after: 180 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 28, bold: true, italics: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
      { id: 'Caption', name: 'Caption', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 20, italics: true }, paragraph: { spacing: { before: 60, after: 160 } } },
    ],
  },
  numbering: { config: [
    { reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '\u2022', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    { reference: 'numbers', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
  ] },
  sections: [
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      children: cover },
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 }, pageNumbers: { start: 2 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ children: [PageNumber.CURRENT] })] })] }) },
      children: [...front, ...body] },
  ],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log('written', OUT); });
