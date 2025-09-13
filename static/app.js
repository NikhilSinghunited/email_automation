// If your API is hosted elsewhere, set it here (e.g. "http://localhost:8000")
const API = "";

let INBOX = [];
let LOGS = [];
let CURRENT = null;
let DETAILS_CACHE = {}; // msg_id -> details from /logs or STATUS_BY_MSG

// ---------- DOM -------
const $status = () => document.getElementById('status');
const $inbox  = () => document.getElementById('inbox');
const $search = () => document.getElementById('search');
const $details= () => document.getElementById('details');
const $btnTrigger = () => document.getElementById('btn-trigger');
const $btnRebuild = () => document.getElementById('btn-rebuild');

// ---------- Utils -------
function escapeHtml(s){ return (s||'').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function statusBadge(s){
  const cls = s==='sent'?'sent':(s==='escalated'?'escalated':(s==='human-sent'?'human-sent':'pending'));
  const txt = s==='sent'?'sent':(s==='escalated'?'needs human':(s==='human-sent'?'human sent':'pending'));
  return `<span class="badge ${cls}">${txt}</span>`;
}

// ---------- API calls -------
async function api(path, opts){
  const res = await fetch(`${API}${path}`, opts);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

async function refresh(){
  try{
    const s = await api('/status');
    $status().textContent = `status: ${s.status} | logs: ${s.queued_logs}`;
  }catch(e){ $status().textContent = `status: error fetching`; }

  try{
    INBOX = await api('/inbox');
    LOGS  = await api('/logs');
    // fold logs into cache by msg id
    LOGS.forEach(x => { if(x && x.msg_id){ DETAILS_CACHE[x.msg_id] = x; } });
    renderInbox();
    if (CURRENT) { showDetails(CURRENT); }
  }catch(e){
    $inbox().innerHTML = `<div class="small" style="padding:12px">Failed to load inbox.</div>`;
  }
}

function renderInbox(){
  const q = ($search().value || '').toLowerCase();
  const html = INBOX
    .filter(m => (m.subject||'').toLowerCase().includes(q) || (m.from||'').toLowerCase().includes(q))
    .map(m => `
      <div class="item" onclick="selectMsg('${m.id}')">
        <div class="subj">${escapeHtml(m.subject||'(no subject)')} ${statusBadge(m.status||'pending')}</div>
        <div class="meta">${escapeHtml(m.from||'')} — <span class="small">${escapeHtml(m.snippet||'')}</span></div>
      </div>
    `).join('');
  $inbox().innerHTML = html || '<div class="small" style="padding:12px">No unread emails in agentbox.</div>';
}

window.selectMsg = function(id){ CURRENT = id; showDetails(id); };

async function showDetails(id){
  // pull rich details for this message (query, reply, validation, rewrites)
  let details = {};
  try{
    details = await api(`/message/${id}`);
  }catch(e){
    $details().innerHTML = `<div class="small">Failed to load message.</div>`;
    return;
  }

  const status   = details.status || 'pending';
  const val      = details.validation_result || {};
  const valid    = !!val.is_valid;
  const reason   = val.reason || '';
  const rewrites = details.rewrite_count || 0;
  const docs     = details.retrieved_docs || [];
  const logs     = details.log || [];

  const headerHtml = `
    <div><b>Subject:</b> ${escapeHtml(details.subject||'(no subject)')} ${statusBadge(status)}</div>
    <div><b>From:</b> ${escapeHtml(details.from||'')}</div>
    <div class="hr"></div>
  `;

  const validationHtml = `
    <div><b>Validation:</b>
      ${status==='pending' ? '<span class="pill">Not run yet</span>' :
        (valid ? '<span class="pill ok">✓ Passed</span>' : '<span class="pill fail">✗ Failed</span>')}
      ${reason ? `<div class="small">Reason: ${escapeHtml(reason)}</div>` : ''}
      <div class="small">Rewrites: ${rewrites}</div>
    </div>
  `;

  const actionBar = `
    <div class="row">
      <button class="btn" onclick="runAgent('${id}')">Run Agent</button>
      <button class="btn" onclick="showHuman('${id}')">Send Human Reply</button>
    </div>
  `;

  $details().innerHTML = `
    ${headerHtml}
    ${actionBar}
    <div class="hr"></div>

    <div class="grid2">
      <div>
        <div class="label">Original Email (Query)</div>
        <pre>${escapeHtml(details.email_content||'(empty)')}</pre>
      </div>
      <div>
        <div class="label">Final Reply ${details.final_reply ? '' : '(not sent yet)'}</div>
        <pre>${escapeHtml(details.final_reply||'')}</pre>
      </div>
    </div>

    <div class="hr"></div>
    ${validationHtml}

    <div class="hr"></div>
    <h2>Retrieved Docs (${docs.length})</h2>
    <pre>${docs.map(d=>escapeHtml(d)).join('\\n---\\n') || '(none)'}</pre>

    <h2>Agent Log</h2>
    <pre>${(logs||[]).map(l=>escapeHtml(l)).join('\\n') || '(none yet)'}</pre>
  `;
}

window.runAgent = async function(id){
  await api(`/process/${id}`, { method: 'POST' });
  await refresh();
}

window.showHuman = function(id){
  $details().insertAdjacentHTML('beforeend', `
    <div class="hr"></div>
    <h2>Human Reply</h2>
    <textarea id="human_body" placeholder="Type your reply..."></textarea>
    <div class="row"><button class="btn" onclick="sendHuman('${id}')">Send</button></div>
  `);
}

window.sendHuman = async function(id){
  const el = document.getElementById('human_body');
  const body = (el && el.value) || '';
  if(!body.trim()){ alert('Please type a reply.'); return; }
  await api('/send-human', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ msg_id:id, body })
  });
  await refresh();
}

window.addEventListener('DOMContentLoaded', () => {
  $btnTrigger().addEventListener('click', async () => { $btnTrigger().disabled = true; await api('/trigger-run', {method:'POST'}); $btnTrigger().disabled = false; await refresh(); });
  $btnRebuild().addEventListener('click', async () => { $btnRebuild().disabled = true; await api('/rebuild', {method:'POST'}); $btnRebuild().disabled = false; await refresh(); });
  $search().addEventListener('input', renderInbox);
  setInterval(refresh, 3000);
  refresh();
});
