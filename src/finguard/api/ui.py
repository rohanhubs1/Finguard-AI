"""Single-page interactive FinGuard AI dashboard served at GET /."""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FinGuard AI — Fraud Risk & Dispute Triage</title>
  <style>
    :root { --bg:#0b1020; --card:#131a2e; --border:#24304f; --text:#e6ecff; --muted:#95a3c7; --accent:#4f8cff; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
    * { box-sizing: border-box; font-family: Inter, system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1120px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 26px; }
    .sub { color: var(--muted); margin-bottom: 20px; font-size: 14px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
    button { background: #1c2744; color: var(--text); border: 1px solid var(--border); padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; }
    button:hover { border-color: var(--accent); }
    button.primary { background: var(--accent); border-color: var(--accent); font-weight: 600; width: 100%; padding: 10px; margin-top: 10px; font-size: 14px; }
    label { display: block; font-size: 12px; color: var(--muted); margin: 8px 0 4px; }
    input, select, textarea { width: 100%; background: #0e1426; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; text-transform: uppercase; }
    .low { background: rgba(34,197,94,.18); color: var(--ok); }
    .medium { background: rgba(245,158,11,.18); color: var(--warn); }
    .high { background: rgba(239,68,68,.18); color: var(--bad); }
    .pol { border-top: 1px solid var(--border); padding-top: 10px; margin-top: 10px; font-size: 13px; }
    .muted { color: var(--muted); font-size: 12px; }
    pre { background: #0e1426; padding: 10px; border-radius: 8px; overflow-x: auto; font-size: 12px; border: 1px solid var(--border); }
  </style>
</head>
<body>
<div class="container">
  <h1>FinGuard AI</h1>
  <div class="sub">Hybrid Fraud Risk Scoring (LightGBM + SHAP) &amp; Dispute Resolution (BM25 + Vector RRF)</div>
  <div class="grid">
    <div class="card">
      <div class="presets">
        <button onclick="loadPreset('fraud')">Preset: Overseas Fraud</button>
        <button onclick="loadPreset('nondelivery')">Preset: Non-Delivery</button>
        <button onclick="loadPreset('highval')">Preset: High-Value Escalation</button>
      </div>
      <div class="row">
        <div><label>Transaction ID</label><input id="tx_id" value="TXN-90421" /></div>
        <div><label>Amount ($)</label><input id="amount" type="number" step="0.01" value="1650" /></div>
      </div>
      <div class="row">
        <div><label>Merchant Category</label>
          <select id="cat">
            <option value="electronics">electronics</option><option value="digital_goods">digital_goods</option>
            <option value="luxury_retail">luxury_retail</option><option value="crypto_exchange">crypto_exchange</option>
            <option value="travel">travel</option><option value="restaurants">restaurants</option>
            <option value="grocery">grocery</option><option value="utilities">utilities</option>
          </select>
        </div>
        <div><label>Country Mismatch (0/1)</label><input id="mismatch" type="number" min="0" max="1" value="1" /></div>
      </div>
      <div class="row">
        <div><label>Velocity (1h)</label><input id="vel1" type="number" value="5" /></div>
        <div><label>Account Age (days)</label><input id="age" type="number" value="420" /></div>
      </div>
      <div class="row">
        <div><label>Card Present (0/1)</label><input id="cp" type="number" min="0" max="1" value="0" /></div>
        <div><label>Distance From Home (km)</label><input id="dist" type="number" value="2400" /></div>
      </div>
      <label>Customer Dispute Message (PII auto-redacted)</label>
      <textarea id="dispute" rows="3">I did not authorize this $1,650 electronics order from abroad. My card 4111-2222-3333-4444 is still in my wallet.</textarea>
      <button class="primary" onclick="runTriage()">Run Fraud Score &amp; Dispute Triage</button>
    </div>

    <div class="card" id="result">
      <div class="muted">Submit a dispute on the left to inspect LightGBM probability, SHAP risk drivers, PII redaction, and Hybrid RAG policy matches.</div>
    </div>
  </div>
</div>
<script>
const PRESETS = {
  fraud: { tx_id:'TXN-90421', amount:1650, cat:'electronics', mismatch:1, vel1:5, age:420, cp:0, dist:2400, dispute:'I did not authorize this $1,650 electronics order from abroad. My card 4111-2222-3333-4444 is still in my wallet.' },
  nondelivery: { tx_id:'TXN-30112', amount:890, cat:'electronics', mismatch:0, vel1:1, age:650, cp:0, dist:4.2, dispute:'I ordered a laptop online 3 weeks ago and the merchant never shipped or delivered the package.' },
  highval: { tx_id:'TXN-77801', amount:3800, cat:'luxury_retail', mismatch:0, vel1:2, age:200, cp:0, dist:12, dispute:'A $3,800 luxury retail charge appeared on my statement; I am unsure if my family member used it.' }
};
function loadPreset(k) {
  const p = PRESETS[k];
  ['tx_id','amount','cat','mismatch','vel1','age','cp','dist','dispute'].forEach(id => document.getElementById(id).value = p[id]);
}
async function runTriage() {
  const payload = {
    transaction: {
      transaction_id: document.getElementById('tx_id').value,
      amount: parseFloat(document.getElementById('amount').value),
      merchant_category: document.getElementById('cat').value,
      country_mismatch: parseInt(document.getElementById('mismatch').value),
      velocity_1h: parseInt(document.getElementById('vel1').value),
      velocity_24h: parseInt(document.getElementById('vel1').value) + 2,
      account_age_days: parseInt(document.getElementById('age').value),
      is_card_present: parseInt(document.getElementById('cp').value),
      hour_of_day: 2,
      distance_from_home_km: parseFloat(document.getElementById('dist').value)
    },
    dispute_text: document.getElementById('dispute').value
  };
  const res = await fetch('/v1/triage', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
  const d = await res.json();
  const fs = d.fraud_score;
  const drivers = fs.top_drivers.map(x => `<li><b>${x.feature}</b> = ${x.value} (SHAP: ${x.shap_impact >= 0 ? '+' : ''}${x.shap_impact})</li>`).join('');
  const pols = d.retrieved_policies.map(p => `<div class="pol"><b>${p.policy_id}</b> — ${p.title} <span class="muted">(RRF ${p.rrf_score})</span><div class="muted">${p.snippet}</div></div>`).join('');
  document.getElementById('result').innerHTML = `
    <div><span class="badge ${fs.risk_tier}">${fs.risk_tier} risk (${(fs.fraud_probability*100).toFixed(1)}%)</span>
    <span class="muted" style="margin-left:8px;">Confidence: ${(d.confidence*100).toFixed(1)}%</span></div>
    <h3 style="margin:10px 0 4px;">Action: <code>${d.recommended_action}</code></h3>
    ${d.escalate_to_human ? `<div class="muted" style="color:#f59e0b;">Escalated: ${d.escalation_reason}</div>` : ''}
    <label>Redacted Dispute Text</label><pre>${d.redacted_dispute_text}</pre>
    <label>Top SHAP Risk Drivers</label><ul style="margin:4px 0 10px;padding-left:18px;font-size:13px;">${drivers}</ul>
    <label>Retrieved Policies (Hybrid BM25 + Vector RRF)</label>${pols}
  `;
}
</script>
</body>
</html>
"""
