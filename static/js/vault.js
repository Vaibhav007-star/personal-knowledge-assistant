import { VaultGraph3D } from '/static/js/vault3d.js';

let graph3d = null;
let notesCount = 0;

function esc(s) {
  return String(s ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

async function init() {
  graph3d = new VaultGraph3D(
    document.getElementById('vault3d'),
    (msg) => { document.getElementById('hover3d').textContent = msg; }
  );

  const [m, manifold] = await Promise.all([
    fetch('/api/metrics').then((r) => r.json()),
    fetch('/api/manifold').then((r) => r.json()),
  ]);

  document.getElementById('kpiPass').textContent = m.total_passages.toLocaleString();
  document.getElementById('kpiRec').textContent = `${(m.recall_at_5 * 100).toFixed(1)}%`;
  document.getElementById('kpiVocab').textContent = m.vocab_size.toLocaleString();
  graph3d.setBackground(manifold);

  document.getElementById('askForm').addEventListener('submit', (e) => {
    e.preventDefault();
    runAsk();
  });

  document.getElementById('noteForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const title = document.getElementById('noteTitle').value.trim();
    const text = document.getElementById('noteBody').value.trim();
    const res = await fetch('/api/notes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, text }),
    }).then((r) => r.json());
    notesCount += 1;
    document.getElementById('kpiNotes').textContent = String(notesCount);
    document.getElementById('noteStatus').textContent = `Indexed "${res.title}" — try asking about it!`;
    document.getElementById('noteTitle').value = '';
    document.getElementById('noteBody').value = '';
  });

  document.getElementById('themeBtn').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  });

  await runAsk();
}

async function runAsk() {
  const question = document.getElementById('qInput').value.trim();
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: 5 }),
  }).then((r) => r.json());

  document.getElementById('ansBox').innerHTML = `<strong>Grounded Answer:</strong> ${esc(res.answer)}`;
  document.getElementById('hitList').innerHTML = (res.hits || []).map((h, i) => `
    <div class="hit-card">
      <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:11px;color:var(--cyan);margin-bottom:4px">
        <span>[${i + 1}] ${esc(h.title)} (${esc(h.source)})</span>
        <span>score ${h.score.toFixed(3)}</span>
      </div>
      <div style="color:var(--text-muted)">${esc(h.text)}</div>
    </div>
  `).join('');

  graph3d.highlightQuery(res.query_xyz, res.hits);
}

init();
