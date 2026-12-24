/* ==========================================================================
   小安 · 纵向推演 Demo — 前端逻辑
   数据由 build_data.py 生成到 data.js；所有推演都在浏览器本地完成。
   ========================================================================== */
(function () {
  'use strict';

  const DATA = window.DEMO_DATA;
  if (!DATA) {
    document.body.innerHTML = '<main style="padding:60px;font-family:sans-serif"><h2>没有找到 data.js</h2><p>请先在项目根目录运行 <code>python xiaoan_demo/build_data.py</code>，再打开 index.html。</p></main>';
    return;
  }

  const META = DATA.meta;
  const CASES = DATA.cases;
  const CASE_MAP = new Map(CASES.map((c) => [c.id, c]));
  const PARAMS = DATA.params;
  const REC = DATA.recallParams;
  const METRICS = DATA.metrics;
  const GROUPS = META.groups;
  const WAVES = META.waves;
  const TRANS = ['t1t2', 't2t3', 't3t4'];
  const THRESHOLD = META.threshold;
  const N_SIM = 1600;
  const LLM_K = 0.89;          // 论文估计的 DeepSeek 有效锚点权重
  const LLM_GAP = 2.19;        // 论文估计的整体水平抬高

  const GROUP_DESC = {
    '已婚同住': '已婚且与配偶同住。论文里的参照组，2011 年均分约 8.0，是四组里最低的。',
    '丧偶非独居': '丧偶、与子女或其他人同住。2011 年均分约 10.7，平均来看反而偏高。',
    '丧偶独居': '丧偶且独居。社会联系较弱，2011 年均分约 10.2。',
    '其他': '离异 / 未婚 / 分居 / 已婚分居（工作）等合并组，2011 年均分约 9.7。'
  };

  const GROUP_COLORS = {
    '已婚同住': '#0f766e',
    '丧偶非独居': '#c4912f',
    '丧偶独居': '#c85435',
    '其他': '#7a6796'
  };

  const GROUP_CLASS = {
    '已婚同住': 'g0',
    '丧偶非独居': 'g1',
    '丧偶独居': 'g2',
    '其他': 'g3'
  };

  const isCompact = () => window.innerWidth <= 600;
  let wasCompact = isCompact();

  const state = {
    mode: 'case',
    caseId: META.default_id,
    filter: '全部',
    revealed: false,
    highlight: 'rule',
    manual: { group: '丧偶独居', score: 16, recall: 4 }
  };

  /* ------------------------------------------------------------------------
     基础工具
     ------------------------------------------------------------------------ */
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

  /** 数值格式化：用真正的减号 −，保留 d 位小数 */
  const nf = (v, d = 1) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return '—';
    return n.toFixed(d).replace('-', '−');
  };
  const fmtScore = (v, d = 1) => {
    const r = Math.round(Number(v) * Math.pow(10, d)) / Math.pow(10, d);
    return Number.isInteger(r) ? String(r) : nf(r, d);
  };
  const signed = (v, d = 1) => (Number(v) >= 0 ? '+' : '−') + Math.abs(Number(v)).toFixed(d);
  const normal = (v, d = 1) => `${Math.abs(Number(v)).toFixed(d)}`;

  let toastTimer = null;
  function toast(message) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = message;
    el.classList.add('show');
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => el.classList.remove('show'), 2300);
  }

  /* ------------------------------------------------------------------------
     推演计算
     ------------------------------------------------------------------------ */
  function rulePath(params, group, y0, steps, maxScore) {
    let p = clamp(Number(y0), 0, maxScore);
    const out = [];
    for (let j = 0; j < steps; j += 1) {
      const par = params[TRANS[j]][group];
      p = par.mu_n + par.b * (p - par.mu_t);
      p = clamp(p, 0, maxScore);
      out.push(p);
    }
    return out;
  }

  /** 手动模式下按论文估计的“大模型式外推”：k=0.89、整体 +2.19，闭卷链 */
  function modelLLMPath(group, y0) {
    let p = clamp(y0, 0, 30);
    const out = [p];
    for (let j = 0; j < 3; j += 1) {
      const par = PARAMS[TRANS[j]][group];
      p = par.mu_n + LLM_K * (p - par.mu_t) + LLM_GAP;
      p = clamp(p, 0, 30);
      out.push(p);
    }
    return out;
  }

  /** 残差分位数的 CDF：P(e <= x) */
  function cdfQ(q, x) {
    if (!q || !q.length) return 0.5;
    if (x <= q[0]) return 0;
    if (x >= q[q.length - 1]) return 1;
    let lo = 0;
    let hi = q.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (q[mid] <= x) lo = mid;
      else hi = mid;
    }
    const span = q[hi] - q[lo] || 1;
    const frac = (x - q[lo]) / span;
    return clamp((lo + frac) / (q.length - 1), 0, 1);
  }

  function sampleQ(q, u) {
    const pos = clamp(u, 0, 0.999999) * (q.length - 1);
    const i = Math.floor(pos);
    const f = pos - i;
    const a = q[i];
    const b = q[Math.min(i + 1, q.length - 1)];
    return a + (b - a) * f;
  }

  function hashSeed(str) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < str.length; i += 1) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function next() {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function quantileSorted(sorted, p) {
    const pos = (sorted.length - 1) * p;
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  /** 蒙特卡洛：每步用训练集残差分布加噪声，得到未来三步的 80% 模拟带与 P(>=15) */
  function simulate(group, y0) {
    const rnd = mulberry32(hashSeed(`xiaoan|${group}|${y0}`));
    const n = N_SIM;
    let cur = new Array(n).fill(clamp(y0, 0, 30));
    const waves = [];
    for (let j = 0; j < 3; j += 1) {
      const par = PARAMS[TRANS[j]][group];
      const q = par.q;
      const next = new Array(n);
      for (let i = 0; i < n; i += 1) {
        const v = par.mu_n + par.b * (cur[i] - par.mu_t) + sampleQ(q, rnd());
        next[i] = clamp(v, 0, 30);
      }
      cur = next;
      const sorted = cur.slice().sort((a, b) => a - b);
      let above = 0;
      for (let i = 0; i < n; i += 1) if (sorted[i] >= THRESHOLD) above += 1;
      waves.push({
        lo: quantileSorted(sorted, 0.1),
        med: quantileSorted(sorted, 0.5),
        hi: quantileSorted(sorted, 0.9),
        p15: above / n
      });
    }
    return waves;
  }

  function riskInfo(score) {
    if (score >= 21) return { label: '极高风险', cls: 'severe' };
    if (score >= THRESHOLD) return { label: '高风险', cls: 'high' };
    if (score >= 10) return { label: '需关注', cls: 'watch' };
    return { label: '低风险', cls: 'low' };
  }

  function cesdDir(delta) {
    if (delta >= 0.5) return { key: 'up', arrow: '↑', label: '分数上升', sub: '情绪困扰可能加重', cls: 'dir-up' };
    if (delta <= -0.5) return { key: 'down', arrow: '↓', label: '分数下降', sub: '情绪困扰可能缓解', cls: 'dir-down' };
    return { key: 'flat', arrow: '→', label: '基本持平', sub: '情绪状态大致稳定', cls: 'dir-flat' };
  }

  function socialNote(group) {
    if (group === '丧偶独居') return '独居且丧偶，社会联系较少；主动探访与社区支持更重要。';
    if (group === '丧偶非独居') return '与家人同住，照护与情感支持可能更多，但也可能有照护负担。';
    if (group === '已婚同住') return '有配偶同住，日常支持相对稳定。';
    return '婚姻/居住状态多样，需结合具体情况理解。';
  }

  function behaviorFor(score, group) {
    let emotion;
    if (score >= 21) emotion = '情绪困扰信号较重，日常功能可能明显受影响；建议尽快联系专业人员评估。';
    else if (score >= THRESHOLD) emotion = '社交回避、做事费力、睡眠或注意力受影响的风险升高；建议关注并考虑专业评估。';
    else if (score >= 10) emotion = '可能出现精力不足、睡眠波动或兴趣下降，属于需要留意的区间。';
    else emotion = '情绪状态大致稳定，日常社交与生活节奏大概率维持。';
    return { emotion, life: socialNote(group) };
  }

  function computeResult() {
    let c = null;
    let group;
    let y0;
    let recall0;

    if (state.mode === 'case') {
      c = CASE_MAP.get(state.caseId) || CASES[0];
      group = c.group;
      y0 = c.t[0];
      recall0 = c.recall[0];
    } else {
      group = state.manual.group;
      y0 = state.manual.score;
      recall0 = state.manual.recall;
    }

    const p = PARAMS.t1t2[group];
    const ruleArr = rulePath(PARAMS, group, y0, 3, 30);
    const ruleFull = [y0, ...ruleArr];
    const mc = simulate(group, y0);
    const dp = ruleArr[0] - y0;
    const pUp = clamp(1 - cdfQ(p.q, -dp), 0, 1);
    const pDown = clamp(cdfQ(p.q, -dp), 0, 1);
    mc[0].p15 = clamp(1 - cdfQ(p.q, THRESHOLD - ruleArr[0]), 0, 1);

    const hasRecall = recall0 !== null && recall0 !== undefined && Number.isFinite(Number(recall0));
    const recallFull = hasRecall ? [Number(recall0), ...rulePath(REC, group, Number(recall0), 3, 10)] : null;

    let llmChain;
    if (c && Array.isArray(c.dsChain) && c.dsChain.every((v) => v !== null && v !== undefined)) {
      llmChain = c.dsChain.slice();
    } else {
      llmChain = modelLLMPath(group, y0);
    }

    const compare = { rule: ruleArr[0], locf: y0, mean: p.mu_n, llm: llmChain[1] };
    if (c) {
      compare.qwen = c.qwen2;
      compare.glm = c.glm2;
    }

    return {
      mode: state.mode,
      c,
      group,
      y0,
      recall0: hasRecall ? Number(recall0) : null,
      p,
      ruleArr,
      ruleFull,
      mc,
      dp,
      pUp,
      pDown,
      dir: cesdDir(dp),
      risk: riskInfo(ruleArr[0]),
      recallFull,
      llmChain,
      compare,
      showActual: state.mode === 'case' && state.revealed,
      actual: c ? c.t.slice() : null,
      actualRecall: c && c.recall ? c.recall.slice() : null
    };
  }

  /* ------------------------------------------------------------------------
     左侧控制台
     ------------------------------------------------------------------------ */
  function renderControls() {
    $$('#modeSwitch button').forEach((btn) => {
      const on = btn.dataset.mode === state.mode;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    $('#caseControls').hidden = state.mode !== 'case';
    $('#manualControls').hidden = state.mode !== 'manual';

    if (state.mode === 'case') {
      renderCaseControls();
    } else {
      renderManualControls();
    }
  }

  function renderCaseControls() {
    const c = CASE_MAP.get(state.caseId) || CASES[0];
    const idx = CASES.findIndex((x) => x.id === c.id) + 1;
    $('#casePosition').textContent = `第 ${idx} / ${CASES.length} 位`;

    const filters = ['全部', ...GROUPS];
    $('#groupFilter').innerHTML = filters.map((f) => {
      const n = f === '全部' ? CASES.length : CASES.filter((x) => x.group === f).length;
      return `<button type="button" data-filter="${esc(f)}" class="${state.filter === f ? 'active' : ''}">${esc(f)} <span style="opacity:.62;font-weight:500">${n}</span></button>`;
    }).join('');

    const chips = [];
    if (c.age !== null && c.age !== undefined) chips.push(`${c.age} 岁`);
    if (c.sex) chips.push(c.sex);
    if (c.hukou) chips.push(`${c.hukou}户口`);
    if (c.edu) chips.push(c.edu);
    if (c.marital) chips.push(c.marital);
    if (c.living) chips.push(c.living);
    if (c.hhsize !== null && c.hhsize !== undefined) chips.push(`家庭 ${c.hhsize} 人`);
    const groupLabel = c.groupRaw && c.groupRaw !== c.group ? `${c.group} · ${c.groupRaw}` : c.group;

    $('#caseProfile').innerHTML = `
      <div class="profile-top">
        <div>
          <div class="profile-name">留出集老人</div>
          <div class="profile-id">ID ${esc(c.id)}</div>
        </div>
        <span class="profile-group">${esc(groupLabel)}</span>
      </div>
      <div class="profile-chips">${chips.map((x) => `<span>${esc(x)}</span>`).join('')}</div>
    `;

    const score = c.t[0];
    $('#caseScore').textContent = score;
    const meter = $('#caseMeter');
    meter.style.width = `${(score / 30) * 100}%`;
    const rk = riskInfo(score);
    meter.style.background = rk.cls === 'low' ? 'linear-gradient(90deg,#4fb3a3,#0f766e)'
      : rk.cls === 'watch' ? 'linear-gradient(90deg,#e3be73,#c4912f)'
      : 'linear-gradient(90deg,#e08e78,#c85435)';

    const r0 = c.recall && c.recall[0] !== null && c.recall[0] !== undefined ? c.recall[0] : null;
    if (r0 === null) {
      $('#caseRecallHint').textContent = '这个案例当年缺失';
      $('#caseRecall').innerHTML = '<span style="color:var(--faint)">缺失 · 不做认知推演</span>';
    } else {
      $('#caseRecallHint').textContent = '0–10 分 · 越高越好';
      $('#caseRecall').innerHTML = `<b>${r0}</b><small>/ 10 · 即时词语记忆（越高越好）</small>`;
    }
  }

  function renderManualControls() {
    const g = state.manual.group;
    $('#manualGroups').innerHTML = GROUPS.map((group) => (
      `<button type="button" data-group="${esc(group)}" class="${g === group ? 'active' : ''}">${esc(group)}</button>`
    )).join('');
    $('#manualGroupDesc').textContent = GROUP_DESC[g];
    $('#manualScore').value = state.manual.score;
    $('#manualScoreVal').textContent = state.manual.score;
    $('#manualRecall').value = state.manual.recall;
    $('#manualRecallVal').textContent = state.manual.recall;
  }

  function pickRandomCase() {
    const pool = CASES.filter((c) => (state.filter === '全部' || c.group === state.filter) && c.id !== state.caseId);
    const list = pool.length ? pool : CASES.filter((c) => c.id !== state.caseId);
    return list[Math.floor(Math.random() * list.length)] || CASES[0];
  }

  function switchCase(id, opts = {}) {
    const c = CASE_MAP.get(id);
    if (!c) return false;
    state.mode = 'case';
    state.caseId = c.id;
    state.revealed = false;
    if (opts.filter) state.filter = opts.filter;
    renderControls();
    renderAll(true);
    return true;
  }

  /* ------------------------------------------------------------------------
     结果区：顶部大数字
     ------------------------------------------------------------------------ */
  function renderResultTop(res, animate) {
    const top = $('#resultTop');
    const p2 = res.ruleArr[0];
    const absD = Math.abs(res.dp);
    const pUpPct = Math.round(res.pUp * 100);
    const pDownPct = Math.round(res.pDown * 100);
    const p15Pct = Math.round(res.mc[0].p15 * 100);
    const lo = res.mc[0].lo;
    const hi = res.mc[0].hi;
    const dir = res.dir;
    const dirBig = dir.key === 'flat' ? '基本持平' : `${dir.arrow} ${dir.label} ${fmtScore(absD, 1)} 分`;
    const dirSub = dir.key === 'up' ? '情绪困扰可能加重'
      : dir.key === 'down' ? '情绪困扰可能缓解' : '情绪状态大致稳定';
    const probMain = dir.key === 'up' ? `上升 ${pUpPct}%` : dir.key === 'down' ? `下降 ${pDownPct}%` : '方向不明';
    const modeBadge = res.c ? `合成案例 · ${res.c.id}` : '手动输入 · 模拟案例';

    let answerStrip;
    if (res.c) {
      const t2 = res.c.t[1];
      const errRule = Math.abs(p2 - t2);
      const ds2 = res.c.ds2;
      const errDS = ds2 !== null && ds2 !== undefined ? Math.abs(ds2 - t2) : null;
      if (res.showActual) {
        const clsRule = errDS !== null ? (errRule <= errDS ? 'good' : 'bad') : 'good';
        const dsText = ds2 !== null && ds2 !== undefined
          ? `DeepSeek 猜 <b>${ds2}</b>，差 <b class="${errDS <= errRule ? 'good' : 'bad'}">${nf(errDS)}</b> 分`
          : 'DeepSeek 这例没有记录';
        answerStrip = `<div class="answer-strip revealed">
          <span>演示 2013 年：<b>${t2} 分</b> · 小安差 <b class="${clsRule}">${nf(errRule)}</b> 分</span>
          <span>${dsText}</span>
        </div>`;
      } else {
        answerStrip = `<div class="answer-strip">
          <span>演示 2013 年：<b>？？</b> 分（先藏着）</span>
          <span>先看小安的推演，再 <button type="button" class="text-btn" data-action="reveal">揭晓演示轨迹 →</button></span>
        </div>`;
      }
    } else {
      answerStrip = `<div class="answer-strip">
        <span>手动输入模式：没有“演示答案”。</span>
        <span>拖动左侧分数或切换组别，看推演怎么变。</span>
      </div>`;
    }

    top.innerHTML = `
      <div class="result-kicker-row">
        <span class="result-eyebrow">小安推演 · 2013 年（2 年后）</span>
        <span class="result-mode-badge">${esc(modeBadge)}</span>
      </div>
      <div class="result-main">
        <div>
          <div class="big-pred"><span>${fmtScore(p2)}</span><span class="big-unit">分</span></div>
          <div class="delta-row">
            <span class="dir-badge ${dir.cls}">${dirBig}</span>
            <span class="delta-text">${dirSub} · 2011 年为 ${res.y0} 分</span>
          </div>
        </div>
        <div class="result-stats">
          <div class="stat">
            <label>方向概率</label>
            <b>${probMain}</b>
            <small>上升 ${pUpPct}% · 下降 ${pDownPct}%</small>
          </div>
          <div class="stat">
            <label>80% 参考区间</label>
            <b>${nf(lo)} – ${nf(hi)}</b>
            <small>个体波动仍然很宽</small>
          </div>
          <div class="stat">
            <label>风险等级（阈值 15）</label>
            <b><span class="risk-pill risk-${res.risk.cls}">${res.risk.label}</span></b>
            <small>2013 年 ≥15 分的概率约 ${p15Pct}%</small>
          </div>
        </div>
      </div>
      ${answerStrip}
    `;

    if (animate) {
      top.classList.remove('anim');
      void top.offsetWidth;
      top.classList.add('anim');
    }
  }

  /* ------------------------------------------------------------------------
     结果区：轨迹图
     ------------------------------------------------------------------------ */
  function renderLegend(res) {
    const items = [
      { cls: 'line', label: '小安规则' },
      { cls: 'band', label: '80% 模拟带' },
      { cls: 'llm', label: res.c ? 'DeepSeek 闭卷链（实测）' : '大模型式外推（论文估计）' }
    ];
    if (res.mode === 'case') {
      items.push(res.showActual
        ? { cls: 'actual', label: '演示轨迹（已揭晓）' }
        : { cls: 'waiting', label: '演示轨迹（待揭晓）', muted: true });
    }
    $('#chartLegend').innerHTML = items.map((it) => (
      `<span class="legend-item ${it.muted ? 'muted' : ''}"><span class="swatch ${it.cls}"></span>${esc(it.label)}</span>`
    )).join('');
  }

  function svgEsc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function renderTrajectoryChart(res) {
    const compact = isCompact();
    const W = compact ? 430 : 760;
    const H = compact ? 300 : 332;
    const L = compact ? 36 : 56;
    const R = compact ? 14 : 24;
    const T = 24;
    const B = compact ? 36 : 46;
    const pw = W - L - R;
    const ph = H - T - B;
    const x = (i) => L + (pw * i) / 3;
    const y = (v) => T + ph * (1 - clamp(v, 0, 30) / 30);
    const parts = [];

    // 网格与坐标
    for (let v = 0; v <= 30; v += 5) {
      const yy = y(v);
      parts.push(`<line class="grid-line" x1="${L}" y1="${yy.toFixed(1)}" x2="${W - R}" y2="${yy.toFixed(1)}"></line>`);
      parts.push(`<text class="axis-label" x="${L - (compact ? 7 : 10)}" y="${(yy + 4).toFixed(1)}" text-anchor="end">${v}</text>`);
    }
    parts.push(`<text class="axis-title" x="${L}" y="13">${compact ? 'CES-D（0–30，越高越困扰）' : 'CES-D 分数（0–30，越高越困扰）'}</text>`);
    WAVES.forEach((w, i) => {
      parts.push(`<text class="axis-label" x="${x(i).toFixed(1)}" y="${H - (compact ? 12 : 18)}" text-anchor="middle" style="font-weight:700;fill:#4d6062">${w}</text>`);
    });

    // 阈值 15
    const y15 = y(THRESHOLD);
    parts.push(`<line class="grid-line threshold" x1="${L}" y1="${y15.toFixed(1)}" x2="${W - R}" y2="${y15.toFixed(1)}"></line>`);
    parts.push(`<text class="threshold-label" x="${W - R - 3}" y="${(y15 - 6).toFixed(1)}" text-anchor="end">转介阈值 15</text>`);

    // 80% 模拟带
    const upper = [res.y0, ...res.mc.map((m) => m.hi)];
    const lower = [res.y0, ...res.mc.map((m) => m.lo)];
    const bandD = upper.map((v, i) => `${i === 0 ? 'M' : 'L'} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(' ')
      + ' ' + lower.map((v, i) => `L ${x(3 - i).toFixed(1)} ${y(lower[3 - i]).toFixed(1)}`).join('') + ' Z';
    parts.push(`<path class="band-area" d="${bandD}"></path>`);

    // 大模型线
    const llm = res.llmChain;
    const llmD = llm.map((v, i) => `${i === 0 ? 'M' : 'L'} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(' ');
    parts.push(`<path class="llm-line" d="${llmD}"></path>`);
    llm.forEach((v, i) => {
      parts.push(`<circle class="llm-point" cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="4.2"></circle>`);
    });

    // 规则线
    const ruleD = res.ruleFull.map((v, i) => `${i === 0 ? 'M' : 'L'} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(' ');
    parts.push(`<path class="rule-halo" d="${ruleD}"></path>`);
    parts.push(`<path class="rule-line" d="${ruleD}"></path>`);
    res.ruleFull.forEach((v, i) => {
      parts.push(`<circle class="rule-point" cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="${i === 0 ? 5.2 : 5.6}"></circle>`);
    });

    // 演示轨迹
    const actual = res.actual;
    if (res.showActual && actual) {
      const actD = actual.map((v, i) => `${i === 0 ? 'M' : 'L'} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(' ');
      parts.push(`<path class="actual-line" d="${actD}"></path>`);
      actual.forEach((v, i) => {
        parts.push(`<circle class="actual-point" cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="4.6"></circle>`);
      });
    }

    // 数值标签（靠近时把标签放到点的外侧，避免叠在一起）
    for (let i = 1; i <= 3; i += 1) {
      const rv = res.ruleFull[i];
      const ry = y(rv);
      const hasActual = res.showActual && actual;
      let ruleBelow = rv > 27;
      if (hasActual && Math.abs(actual[i] - rv) < 3) {
        if (actual[i] > rv + 0.05) ruleBelow = true;
        else if (actual[i] < rv - 0.05) ruleBelow = false;
      }
      parts.push(`<text class="value-tag rule" x="${x(i).toFixed(1)}" y="${(ry + (ruleBelow ? 20 : -12)).toFixed(1)}" text-anchor="middle">${fmtScore(rv)}</text>`);

      const lv = llm[i];
      const gapRule = Math.abs(lv - rv);
      if (gapRule >= 1.6) {
        let llmAbove = lv < 2.5;
        if (hasActual && Math.abs(lv - actual[i]) < 2.6) llmAbove = lv >= actual[i];
        parts.push(`<text class="value-tag llm" x="${x(i).toFixed(1)}" y="${(y(lv) + (llmAbove ? -11 : 19)).toFixed(1)}" text-anchor="middle">${fmtScore(lv)}</text>`);
      }
      if (hasActual) {
        const av = actual[i];
        let actualBelow = av >= 2.5;
        if (Math.abs(av - rv) < 3) actualBelow = av < rv - 0.05;
        parts.push(`<text class="value-tag actual" x="${x(i).toFixed(1)}" y="${(y(av) + (actualBelow ? 22 : -11)).toFixed(1)}" text-anchor="middle">${av}</text>`);
      }
    }

    $('#trajectoryChart').innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="2011 到 2018 年 CES-D 分数轨迹">${parts.join('')}</svg>`;

    // 按钮与说明
    const revealBtn = $('#revealBtn');
    if (res.mode === 'case') {
      revealBtn.hidden = false;
      revealBtn.textContent = res.showActual ? '藏起演示答案' : '揭晓演示轨迹';
      revealBtn.setAttribute('aria-pressed', res.showActual ? 'true' : 'false');
    } else {
      revealBtn.hidden = true;
    }

    let caption = '';
    if (res.mode === 'case') {
      caption = '实线 = 小安规则；浅色带 = 80% 模拟区间；珊瑚虚线 = DeepSeek 从第 1 步起只用自己的答案（后两步为实验 11 / 13 的实测回灌）。';
      caption += res.showActual
        ? ' 深色点线是这个案例的演示轨迹：看看小安和 DeepSeek 各差多少。'
        : ' 演示轨迹还藏着，点右上角“揭晓演示轨迹”对答案。';
    } else {
      caption = '实线 = 小安规则；浅色带 = 80% 模拟区间；珊瑚虚线 = 按论文估计的“大模型式外推”（锚点权重 0.89、整体 +2.19 分）。手动模拟没有演示答案。';
    }
    $('#chartCaption').textContent = caption;
  }

  /* ------------------------------------------------------------------------
     结果区：对答案表格
     ------------------------------------------------------------------------ */
  function renderCompare(res) {
    const y0 = res.y0;
    const actual = res.c ? res.c.t[1] : null;
    const showErr = res.c && res.showActual;

    const rows = [
      { name: '小安规则', sub: '组均值 + b × 偏离', pred: res.compare.rule, cls: 'rule' },
      { name: '照抄上期', sub: 'LOCF：上次多少就猜多少', pred: y0, cls: 'locf' },
      { name: '只猜组均值', sub: 'b = 0，不看个人', pred: res.compare.mean, cls: 'mean' }
    ];

    if (res.c) {
      rows.push({ name: 'DeepSeek', sub: '实验 10 实测', pred: res.c.ds2, cls: 'llm' });
      if (res.c.qwen2 !== null && res.c.qwen2 !== undefined) rows.push({ name: 'Qwen', sub: '实验 10 实测', pred: res.c.qwen2, cls: 'llm2' });
      if (res.c.glm2 !== null && res.c.glm2 !== undefined) rows.push({ name: 'GLM-4-Flash', sub: '实验 15 实测', pred: res.c.glm2, cls: 'llm3' });
    } else {
      rows.push({ name: '大模型式外推', sub: 'k=0.89、整体 +2.19（论文估计）', pred: res.llmChain[1], cls: 'llm' });
    }

    const errors = rows.map((r) => (r.pred === null || r.pred === undefined || !showErr ? null : Math.abs(r.pred - actual)));
    const valid = errors.filter((e) => e !== null);
    const minErr = valid.length ? Math.min(...valid) : null;

    const body = rows.map((r, i) => {
      if (r.pred === null || r.pred === undefined) return '';
      const delta = r.pred - y0;
      const dcls = delta >= 0.5 ? 'delta-up' : delta <= -0.5 ? 'delta-down' : 'delta-flat';
      const dtext = Math.abs(delta) < 0.05 ? '0.0' : signed(delta, 1);
      const err = errors[i];
      let errCell;
      if (!res.c) {
        errCell = '<span class="err-pill waiting">—</span>';
      } else if (!showErr) {
        errCell = '<span class="err-pill waiting">待揭晓</span>';
      } else {
        const best = err === minErr;
        errCell = `<span class="err-pill ${best ? 'best' : ''}">${nf(err)}</span>${best ? '<span class="best-badge">最近</span>' : ''}`;
      }
      return `<tr class="${showErr && err === minErr ? 'best-row' : ''}">
        <td><div class="method-cell"><span class="method-dot ${r.cls}"></span><div><b>${esc(r.name)}</b><small>${esc(r.sub)}</small></div></div></td>
        <td class="num">${fmtScore(r.pred)}</td>
        <td class="num ${dcls}">${dtext}</td>
        <td class="num">${errCell}</td>
      </tr>`;
    }).join('');

    $('#compareTable').innerHTML = `
      <thead><tr><th>方法</th><th class="num">2013 预测</th><th class="num">较 2011</th><th class="num">误差</th></tr></thead>
      <tbody>${body}</tbody>
    `;

    let note;
    if (!res.c) {
      note = '“大模型式外推”不是实际调用模型，而是按论文估计的 k=0.89、整体 +2.19 分做的示意；论文真实模型的逐人结果见原论文，下方是 500 个合成演示案例。';
    } else if (!showErr) {
      note = '演示 2013 年分数先藏着。点右上角“揭晓演示轨迹”，表格会标出谁离演示值最近。';
    } else {
      note = `演示 2013 年 = ${actual} 分。误差 = |预测 − 演示值|，越小越好；“最近”标在误差最小的行。`;
    }
    $('#compareNote').textContent = note;
  }

  /* ------------------------------------------------------------------------
     结果区：小安计算步骤与解读
     ------------------------------------------------------------------------ */
  function renderCalcSteps(res) {
    const p = res.p;
    const y0 = res.y0;
    const dev = y0 - p.mu_t;
    const kept = p.b * dev;
    const op = kept >= 0 ? '+' : '−';
    const absKept = Math.abs(kept).toFixed(2);
    const shown = (Number(p.mu_n) + (kept >= 0 ? 1 : -1) * Number(absKept)).toFixed(2);

    const devDesc = dev > 0.05 ? `比这类老人的 2011 年均值高 ${nf(dev, 2)} 分`
      : dev < -0.05 ? `比这类老人的 2011 年均值低 ${nf(Math.abs(dev), 2)} 分`
      : '几乎正好落在这类老人的 2011 年均值上';

    const rule = `
      <div class="calc-step">
        <span class="no">1</span>
        <div><b>${y0} − ${nf(p.mu_t, 2)} = ${nf(dev, 2)}</b><small>${esc(devDesc)}</small></div>
      </div>
      <div class="calc-step">
        <span class="no">2</span>
        <div><b>${nf(dev, 2)} × ${p.b.toFixed(3)} = ${nf(kept, 2)}</b><small>“该跟多少” b ≈ ${p.b.toFixed(3)}：两年后大约只保留 ${Math.round(p.b * 100)}% 的偏离</small></div>
      </div>
      <div class="calc-step">
        <span class="no">3</span>
        <div><b>${nf(p.mu_n, 2)} ${op} ${absKept} = ${nf(shown, 2)} ≈ ${fmtScore(res.ruleArr[0])} 分</b><small>加上这类老人 2013 年的平均分，得到小安的 2013 预测</small></div>
      </div>
    `;
    $('#calcSteps').innerHTML = rule;
  }

  function renderNarrative(res) {
    const p = res.p;
    const y0 = res.y0;
    const p2 = res.ruleArr[0];
    const dev = y0 - p.mu_t;
    const pUpPct = Math.round(res.pUp * 100);
    const pDownPct = Math.round(res.pDown * 100);
    const p15Pct = Math.round(res.mc[0].p15 * 100);
    const lo = res.mc[0].lo;
    const hi = res.mc[0].hi;
    const parts = [];

    if (res.mode === 'case') {
      parts.push(`这个案例 2011 年 CES-D 为 <b>${y0}</b> 分，属于「<b>${esc(res.group)}</b>」。这类老人 2011 年平均 <b>${nf(p.mu_t, 2)}</b> 分、2013 年平均 <b>${nf(p.mu_n, 2)}</b> 分，两年的持续性是 <b>${p.b.toFixed(3)}</b>。`);
    } else {
      parts.push(`这是一个手动模拟的人：2011 年 CES-D 为 <b>${y0}</b> 分，属于「<b>${esc(res.group)}</b>」。这类老人 2011 年平均 <b>${nf(p.mu_t, 2)}</b> 分、2013 年平均 <b>${nf(p.mu_n, 2)}</b> 分，两年的持续性是 <b>${p.b.toFixed(3)}</b>。`);
    }

    if (dev > 0.05) {
      parts.push(`他的分数比同类均值高 <b>${nf(dev, 2)}</b> 分。按数据里的规律，这个“高”不会原样保留，而是大约留下 <b>${Math.round(p.b * 100)}%</b>；所以小安预测 2013 年回落到 <b class="hl-teal">${fmtScore(p2)}</b> 分。这是“向均值回归”，不等于病好了，也不等于变严重了。`);
    } else if (dev < -0.05) {
      parts.push(`他的分数比同类均值低 <b>${nf(Math.abs(dev), 2)}</b> 分。按数据里的规律，这个“低”不会一直保持，而是大约留下 <b>${Math.round(p.b * 100)}%</b>；所以小安预测 2013 年回升到 <b class="hl-teal">${fmtScore(p2)}</b> 分。这是“向均值回归”，不等于一定变差。`);
    } else {
      parts.push(`他的分数几乎正好落在同类均值上，所以小安预测 2013 年约为 <b class="hl-teal">${fmtScore(p2)}</b> 分，主要反映这类人下期平均分的变化。`);
    }

    parts.push(`按训练集残差分布，2013 年分数上升的概率约 <b>${pUpPct}%</b>、下降约 <b>${pDownPct}%</b>；80% 参考区间是 <b>${nf(lo)}–${nf(hi)}</b>，达到 15 分以上的概率约 <b>${p15Pct}%</b>。区间仍然很宽——人群规律能定方向，定不了某一个人的结局。`);

    if (res.c) {
      if (res.showActual) {
        const t2 = res.c.t[1];
        const ds2 = res.c.ds2;
        const errRule = Math.abs(p2 - t2);
        const errDS = ds2 !== null && ds2 !== undefined ? Math.abs(ds2 - t2) : null;
        const dsPhrase = ds2 !== null && ds2 !== undefined
          ? `DeepSeek 当时猜 <b>${ds2}</b>（差 <b>${nf(errDS)}</b> 分）`
          : 'DeepSeek 这例没有记录';
        const verdict = errDS === null ? '' : (errRule <= errDS ? '这一位，小安更近。' : '这一位，小安失手了——再准的规则也有误差。');
        parts.push(`演示 2013 年是 <b>${t2}</b> 分：小安差 <b>${nf(errRule)}</b> 分，${dsPhrase}。${verdict}`);
      } else {
        parts.push('演示答案还藏着——先看推演，再点右上角揭晓。');
      }
    } else {
      parts.push('这是手动模拟，没有演示答案；拖动左侧的分数，可以看到推演怎么跟着变。');
    }

    $('#assistantNarrative').innerHTML = parts.map((t) => `<p>${t}</p>`).join('');
  }

  /* ------------------------------------------------------------------------
     结果区：未来几年卡片
     ------------------------------------------------------------------------ */
  function renderFuture(res) {
    const horizon = ['2 年后', '4 年后', '7 年后'];
    const cards = res.ruleArr.map((score, j) => {
      const year = WAVES[j + 1];
      const prev = j === 0 ? res.y0 : res.ruleArr[j - 1];
      const delta = score - prev;
      const dir = cesdDir(delta);
      const dText = dir.key === 'flat' ? '→ 基本持平' : `${dir.arrow} ${normal(delta, 1)} 分`;
      const risk = riskInfo(score);
      const mc = res.mc[j];
      const p15Pct = Math.round(mc.p15 * 100);
      const behavior = behaviorFor(score, res.group);

      let items = `
        <div class="t-item"><span class="t-tag">情绪</span>${esc(behavior.emotion)}</div>
        <div class="t-item"><span class="t-tag">生活</span>${esc(behavior.life)}</div>
      `;

      if (res.recallFull) {
        const rNow = res.recallFull[j + 1];
        const rPrev = res.recallFull[j];
        const rd = rNow - rPrev;
        const rArrow = rd >= 0.3 ? '↑' : rd <= -0.3 ? '↓' : '→';
        const rLabel = rNow < 3 ? '偏低' : rNow >= 5 ? '较好' : '中等';
        const rMove = Math.abs(rd) >= 0.05 ? ` ${Math.abs(rd).toFixed(1)}` : '';
        items += `<div class="t-item"><span class="t-tag">认知</span>词语记忆 ${fmtScore(rNow)} 分（${rLabel}，较上一步 ${rArrow}${rMove}）</div>`;
      } else {
        items += '<div class="t-item"><span class="t-tag">认知</span>缺少基线词语记忆分数，未做认知推演。</div>';
      }

      let actualHtml = '';
      if (res.showActual && res.actual) {
        const at = res.actual[j + 1];
        const err = Math.abs(score - at);
        const errCls = err <= 3 ? 'good' : err >= 5 ? 'bad' : '';
        let recallText = '';
        if (res.actualRecall && res.actualRecall[j + 1] !== null && res.actualRecall[j + 1] !== undefined) {
          recallText = ` · 记忆 <b>${res.actualRecall[j + 1]}</b> 分`;
        } else if (res.actualRecall) {
          recallText = ' · 记忆缺失';
        }
        actualHtml = `<div class="future-actual">演示 ${year}：<b>${at} 分</b>（误差 <span class="${errCls}">${nf(err)}</span> 分）${recallText}</div>`;
      }

      return `
        <article class="future-card ${j === 0 ? 'is-next' : ''}">
          <div class="future-top">
            <span class="future-year">${year}</span>
            <span class="future-horizon">${horizon[j]}</span>
          </div>
          <div class="future-score-row">
            <span class="future-score">${fmtScore(score)}</span><span class="future-unit">分</span>
            <span class="future-interval">80% 区间 ${nf(mc.lo)}–${nf(mc.hi)}</span>
          </div>
          <div class="future-tags">
            <span class="tag risk-${risk.cls}">${risk.label}</span>
            <span class="tag ${dir.cls}">${dText}</span>
          </div>
          <div class="future-prob">
            <div class="future-prob-label"><span>达到 15 分以上的概率</span><b>${p15Pct}%</b></div>
            <div class="prob-track"><div class="prob-fill" style="width:${p15Pct}%"></div></div>
          </div>
          <div class="future-tendency">${items}</div>
          ${actualHtml}
        </article>
      `;
    }).join('');

    $('#futureGrid').innerHTML = cards;
  }

  /* ------------------------------------------------------------------------
     总渲染
     ------------------------------------------------------------------------ */
  function renderAll(animate = true) {
    const res = computeResult();
    renderResultTop(res, animate);
    renderLegend(res);
    renderTrajectoryChart(res);
    renderCompare(res);
    renderCalcSteps(res);
    renderNarrative(res);
    renderFuture(res);
  }

  /* ------------------------------------------------------------------------
     500 人合成演示回放
     ------------------------------------------------------------------------ */
  function renderKpi() {
    const s = METRICS.single_step;
    const d = METRICS.direction;
    const pctDs = ((s.deepseek.mae - s.rule.mae) / s.deepseek.mae) * 100;
    const pctLocf = ((s.locf.mae - s.rule.mae) / s.locf.mae) * 100;
    const acc = d.rule_acc;
    const steps = METRICS.steps;
    const cards = [
      {
        cls: '',
        label: '单步平均误差 · MAE',
        value: `${nf(s.rule.mae, 2)}<small>分</small>`,
        sub: `论文 500 人留出集 · 2011 → 2013；规则比 DeepSeek 少错约 ${(s.deepseek.mae - s.rule.mae).toFixed(2)} 分`,
        delta: `比 DeepSeek 低 ${pctDs.toFixed(1)}% · 比照抄低 ${pctLocf.toFixed(1)}%`
      },
      {
        cls: '',
        label: '方向 AUC · 谁升谁降',
        value: `${d.rule_auc.toFixed(3)}`,
        sub: `排除分数持平的 ${d.rule_auc_n} 人；DeepSeek ${d.ds_auc.toFixed(3)}，Qwen ${d.qwen_auc.toFixed(3)}`,
        delta: '规则明显强于大模型'
      },
      {
        cls: '',
        label: '变化 ≥3 分时 · 方向命中',
        value: `${(acc['3'] * 100).toFixed(1)}<small>%</small>`,
        sub: `变化 ≥1 分 ${(acc['1'] * 100).toFixed(1)}% · ≥7 分 ${(acc['7'] * 100).toFixed(1)}%；只算真的变了的人`,
        delta: '不是靠“大家都差不多”蒙对'
      },
      {
        cls: 'accent',
        label: '闭卷到第 3 步 · MAE',
        value: `${nf(steps.rule.t4, 2)}<small>分</small>`,
        sub: `小安规则 ${nf(steps.rule.t2, 2)}→${nf(steps.rule.t4, 2)}；DeepSeek ${nf(steps.deepseek.t4, 2)}；照抄（开环）${nf(steps.locf.t4, 2)}；照抄（闭卷）${nf(steps.locf_closed.t4, 2)}`,
        delta: '闭卷下仍略胜照抄，但优势很小'
      }
    ];
    $('#kpiGrid').innerHTML = cards.map((c) => `
      <div class="kpi-card ${c.cls}">
        <div class="kpi-label">${esc(c.label)}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-sub">${esc(c.sub)}</div>
        <div class="kpi-delta">${esc(c.delta)}</div>
      </div>
    `).join('');
  }

  function renderMaeBars() {
    const s = METRICS.single_step;
    const rows = [
      { key: 'rule', label: '小安两参数规则', value: s.rule.mae, best: true },
      { key: 'mean', label: '只猜组均值', value: s.group_mean.mae },
      { key: 'locf', label: '照抄上期（LOCF）', value: s.locf.mae },
      { key: 'llm', label: 'DeepSeek', value: s.deepseek.mae },
      { key: 'glm', label: 'GLM-4-Flash', value: s.glm.mae },
      { key: 'qwen', label: 'Qwen', value: s.qwen.mae }
    ];
    const max = 6.0;
    $('#maeBars').innerHTML = rows.map((r) => `
      <div class="bar-row">
        <div class="bar-label"><span class="bar-dot ${r.key}"></span>${esc(r.label)}${r.best ? '<span class="best-tag">最准</span>' : ''}</div>
        <div class="bar-track"><div class="bar-fill ${r.key}" style="width:${clamp((r.value / max) * 100, 2, 100).toFixed(1)}%"></div></div>
        <div class="bar-value">${nf(r.value, 2)}</div>
      </div>
    `).join('');
    renderGroupMini();
  }

  function renderGroupMini() {
    const by = METRICS.by_group;
    const rows = GROUPS.map((g) => {
      const d = by[g];
      return `<tr>
        <td><span class="group-pill ${GROUP_CLASS[g]}">${esc(g)}</span></td>
        <td class="num">${d.n}</td>
        <td class="num best">${nf(d.rule_mae, 2)}</td>
        <td class="num">${nf(d.locf_mae, 2)}</td>
        <td class="num">${nf(d.ds_mae, 2)}</td>
      </tr>`;
    }).join('');
    $('#groupMini').innerHTML = `
      <div class="group-mini-title"><span>按组拆开看</span><small>2011 → 2013 · MAE</small></div>
      <div class="table-wrap">
        <table class="data-table group-table">
          <thead><tr><th>组别</th><th class="num">n</th><th class="num">小安规则</th><th class="num">照抄上期</th><th class="num">DeepSeek</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="group-mini-note">四组里小安规则都最低。越孤立的组，DeepSeek 越不如“照抄上期”：丧偶独居组 DeepSeek 5.36，照抄只要 4.66。</p>
    `;
  }

  function renderScatter() {
    const compact = isCompact();
    const W = compact ? 430 : 560;
    const H = compact ? 350 : 400;
    const L = compact ? 36 : 48;
    const R = compact ? 12 : 18;
    const T = 26;
    const B = compact ? 36 : 42;
    const pw = W - L - R;
    const ph = H - T - B;
    const x = (v) => L + (pw * v) / 30;
    const y = (v) => T + ph * (1 - v / 30);
    const parts = [];

    for (let v = 0; v <= 30; v += 5) {
      parts.push(`<line class="grid-line" x1="${L}" y1="${y(v).toFixed(1)}" x2="${W - R}" y2="${y(v).toFixed(1)}"></line>`);
      parts.push(`<line class="grid-line" x1="${x(v).toFixed(1)}" y1="${T}" x2="${x(v).toFixed(1)}" y2="${H - B}"></line>`);
      if (v % 10 === 0) {
        parts.push(`<text class="axis-label" x="${L - (compact ? 6 : 9)}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end">${v}</text>`);
        parts.push(`<text class="axis-label" x="${x(v).toFixed(1)}" y="${H - (compact ? 16 : 19)}" text-anchor="middle">${v}</text>`);
      }
    }
    parts.push(`<text class="axis-title" x="${L}" y="14">${compact ? '小安预测的 2013 年 CES-D' : '小安预测的 2013 年 CES-D'}</text>`);
    parts.push(`<text class="axis-title" x="${W - R}" y="${H - 3}" text-anchor="end">演示 2013 年 CES-D</text>`);
    parts.push(`<line x1="${x(0).toFixed(1)}" y1="${y(0).toFixed(1)}" x2="${x(30).toFixed(1)}" y2="${y(30).toFixed(1)}" stroke="#a99f8b" stroke-width="1.4" stroke-dasharray="5 5"></line>`);
    parts.push(`<text x="${W - R - 2}" y="${y(28.2).toFixed(1)}" text-anchor="end" fill="#9c927e" font-size="10.5">${compact ? '对角线：预测=演示' : '对角线：预测 = 演示'}</text>`);

    CASES.forEach((c) => {
      const pred = c.rule[0];
      const actual = c.t[1];
      parts.push(`<circle cx="${x(actual).toFixed(1)}" cy="${y(pred).toFixed(1)}" r="3.3" fill="${GROUP_COLORS[c.group] || '#0f766e'}" fill-opacity="0.62"><title>${esc(c.id)} · ${esc(c.group)} · 演示 ${actual} · 预测 ${fmtScore(pred)}</title></circle>`);
    });

    $('#scatterChart').innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="500 人小安预测值与演示值散点图">${parts.join('')}</svg>`;
    $('#scatterLegend').innerHTML = GROUPS.map((g) => (
      `<span><span class="legend-dot" style="background:${GROUP_COLORS[g]}"></span>${esc(g)}（${METRICS.by_group[g] ? METRICS.by_group[g].n : 0}）</span>`
    )).join('');
  }

  function renderStepsChart() {
    const s = METRICS.steps;
    const compact = isCompact();
    const W = compact ? 430 : 560;
    const H = compact ? 250 : 278;
    const L = compact ? 34 : 46;
    const R = compact ? 14 : 26;
    const T = 28;
    const B = compact ? 40 : 46;
    const pw = W - L - R;
    const ph = H - T - B;
    const yMin = 3.6;
    const yMax = 6.6;
    const xs = [0, 1, 2];
    const X = (i) => L + (pw * i) / 2;
    const Y = (v) => T + ph * (1 - (v - yMin) / (yMax - yMin));
    const parts = [];

    [4, 5, 6].forEach((v) => {
      parts.push(`<line class="grid-line" x1="${L}" y1="${Y(v).toFixed(1)}" x2="${W - R}" y2="${Y(v).toFixed(1)}"></line>`);
      parts.push(`<text class="axis-label" x="${L - (compact ? 6 : 9)}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${v}</text>`);
    });
    parts.push(`<text class="axis-title" x="${L}" y="14">${compact ? 'MAE（分）' : 'MAE（分，越小越好）'}</text>`);
    const labels = compact ? ['2013·1步', '2015·2步', '2018·3步'] : ['2013 · 第1步', '2015 · 第2步', '2018 · 第3步'];
    xs.forEach((i) => parts.push(`<text class="axis-label" x="${X(i).toFixed(1)}" y="${H - (compact ? 15 : 20)}" text-anchor="middle" style="font-weight:700;fill:#4d6062">${labels[i]}</text>`));

    const series = [
      { key: 'rule', values: [s.rule.t2, s.rule.t3, s.rule.t4], color: '#0f766e', dash: '', labelDy: -11, cls: 'rule' },
      { key: 'deepseek', values: [s.deepseek.t2, s.deepseek.t3, s.deepseek.t4], color: '#c85435', dash: '7 6', labelDy: -11, cls: 'llm' },
      { key: 'locf', values: [s.locf.t2, s.locf.t3, s.locf.t4], color: '#7a898a', dash: '3 5', labelDy: 18, cls: 'locf' },
      { key: 'locfclosed', values: [s.locf_closed.t2, s.locf_closed.t3, s.locf_closed.t4], color: '#b08968', dash: '2 4', labelDy: -16, cls: 'locf', hideLabelAt: [0] }
    ];

    series.forEach((se) => {
      const d = se.values.map((v, i) => `${i === 0 ? 'M' : 'L'} ${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join(' ');
      parts.push(`<path d="${d}" fill="none" stroke="${se.color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" ${se.dash ? `stroke-dasharray="${se.dash}"` : ''}></path>`);
      se.values.forEach((v, i) => {
        parts.push(`<circle cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="4.4" fill="#fffdf8" stroke="${se.color}" stroke-width="2.4"></circle>`);
        if (!(se.hideLabelAt && se.hideLabelAt.includes(i))) {
          parts.push(`<text class="value-tag ${se.cls}" x="${X(i).toFixed(1)}" y="${(Y(v) + se.labelDy).toFixed(1)}" text-anchor="middle">${nf(v, 2)}</text>`);
        }
      });
    });

    const svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="闭卷三步误差折线图">${parts.join('')}</svg>`;
    const legend = `
      <div class="legend" style="margin-top:6px">
        <span class="legend-item"><span class="swatch line"></span>小安规则（闭卷）</span>
        <span class="legend-item"><span class="swatch llm"></span>DeepSeek（闭卷）</span>
        <span class="legend-item"><span class="swatch" style="border-top:2.5px dashed #7a898a;width:20px;height:0"></span>照抄上期（开环：每步用真值）</span>
        <span class="legend-item"><span class="swatch" style="border-top:2.5px dashed #b08968;width:20px;height:0"></span>照抄上期（闭卷：停在上一次预测）</span>
      </div>`;
    $('#stepsChart').innerHTML = svg + legend;
  }

  function renderCasesTable() {
    const tab = state.highlight;
    const rows = CASES
      .filter((c) => c.ds2 !== null && c.ds2 !== undefined)
      .map((c) => {
        const pred = c.rule[0];
        const ds = c.ds2;
        const act = c.t[1];
        const ruleErr = Math.abs(pred - act);
        const dsErr = Math.abs(ds - act);
        return { c, ruleErr, dsErr, margin: dsErr - ruleErr };
      });

    rows.sort((a, b) => {
      if (tab === 'rule') return (b.margin - a.margin) || (a.ruleErr - b.ruleErr);
      return (a.margin - b.margin) || (a.dsErr - b.dsErr);
    });
    const list = rows.slice(0, 6);

    const body = list.map((r) => {
      const c = r.c;
      const closer = r.margin > 0.001 ? ['小安', 'rule'] : r.margin < -0.001 ? ['DeepSeek', 'llm'] : ['平手', ''];
      return `<tr>
        <td class="id-cell" title="${esc(c.id)}">${esc(c.id)}</td>
        <td><span class="group-pill ${GROUP_CLASS[c.group]}">${esc(c.group)}</span></td>
        <td class="num">${c.t[0]}</td>
        <td class="num">${c.t[1]}</td>
        <td class="num">${fmtScore(c.rule[0])}<span class="err-small">误差 ${nf(r.ruleErr)}</span></td>
        <td class="num">${c.ds2}<span class="err-small">误差 ${nf(r.dsErr)}</span></td>
        <td><span class="closer ${closer[1]}">${closer[0]}</span></td>
        <td><button type="button" class="case-link" data-case-id="${esc(c.id)}">试试 →</button></td>
      </tr>`;
    }).join('');

    $('#casesTable').innerHTML = `
      <table class="cases-table">
        <thead><tr><th>案例 ID</th><th>组别</th><th class="num">2011</th><th class="num">2013 演示</th><th class="num">小安</th><th class="num">DeepSeek</th><th>更近</th><th></th></tr></thead>
        <tbody>${body}</tbody>
      </table>
    `;
    $('#casesNote').textContent = tab === 'rule'
      ? '按“DeepSeek 误差 − 小安误差”排序，展示差距最大的 6 位。点“试试”会把这个案例带回单人推演。'
      : '按“小安误差 − DeepSeek 误差”排序，展示大模型更近的 6 位——规则也会失手，这正是个体预测的不确定性。';
  }

  /* ------------------------------------------------------------------------
     方法与边界
     ------------------------------------------------------------------------ */
  function renderMethods() {
    const t1 = PARAMS.t1t2;
    const rows = GROUPS.map((g) => {
      const p = t1[g];
      const cross = p.mu_t - (p.mu_n - p.mu_t) / p.b;
      return `<tr>
        <td class="group-strong">${esc(g)}</td>
        <td class="num">${p.n}</td>
        <td class="num">${nf(p.mu_t, 2)}</td>
        <td class="num">${nf(p.mu_n, 2)}</td>
        <td class="num">${p.b.toFixed(3)}</td>
        <td class="num">高于 ${nf(cross, 1)} 分 → 预测下降</td>
      </tr>`;
    }).join('');
    $('#paramTable').innerHTML = `
      <table class="data-table param-table">
        <thead><tr><th>组别</th><th class="num">训练 n</th><th class="num">μ₂₀₁₁</th><th class="num">μ₂₀₁₃</th><th class="num">b</th><th class="num">方向由升转降的分数</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <p class="table-note">n 为 Demo 训练集（9,292 人）中该组人数；μ 与 b 为论文表 III 的参数（训练集 12,438 人，剔除 500 人留出集）。</p>
    `;

    const moreRows = [];
    ['t2t3', 't3t4'].forEach((key) => {
      GROUPS.forEach((g) => {
        const p = PARAMS[key][g];
        moreRows.push(`<tr><td>${key === 't2t3' ? '2013 → 2015' : '2015 → 2018'}</td><td class="group-strong">${esc(g)}</td><td class="num">${p.n}</td><td class="num">${nf(p.mu_t, 2)}</td><td class="num">${nf(p.mu_n, 2)}</td><td class="num">${p.b.toFixed(3)}</td></tr>`);
      });
    });
    $('#moreParams').innerHTML = `
      <summary>展开：后两段转移（2013→2015、2015→2018）的 Demo 复估参数</summary>
      <div class="table-wrap">
        <table class="data-table param-table">
          <thead><tr><th>转移</th><th>组别</th><th class="num">n</th><th class="num">μ 本期</th><th class="num">μ 下期</th><th class="num">b</th></tr></thead>
          <tbody>${moreRows.join('')}</tbody>
        </table>
      </div>
      <p class="table-note">后两段转移用剔除 500 人后的 9,292 位四波齐全老人复估；论文训练集 12,438 人包含仅有相邻两波的样本，因此与论文表格的小数位可能不同。</p>
    `;
  }

  /* ------------------------------------------------------------------------
     事件绑定
     ------------------------------------------------------------------------ */
  function bindEvents() {
    // 模式切换
    $('#modeSwitch').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-mode]');
      if (!btn || btn.dataset.mode === state.mode) return;
      state.mode = btn.dataset.mode;
      renderControls();
      renderAll(true);
    });

    // 组别筛选
    $('#groupFilter').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-filter]');
      if (!btn) return;
      const f = btn.dataset.filter;
      if (f === state.filter) return;
      state.filter = f;
      const cur = CASE_MAP.get(state.caseId) || CASES[0];
      if (f !== '全部' && cur.group !== f) {
        const list = CASES.filter((c) => c.group === f);
        state.caseId = list[0].id;
        state.revealed = false;
      }
      renderControls();
      renderAll(true);
    });

    // 换一位
    $('#randomCase').addEventListener('click', () => {
      const c = pickRandomCase();
      state.caseId = c.id;
      state.revealed = false;
      $('#caseSearch').value = '';
      renderControls();
      renderAll(true);
      toast(`抽到第 ${CASES.findIndex((x) => x.id === c.id) + 1} / ${CASES.length} 位：${c.id}`);
    });

    // 搜索编号
    $('#caseSearch').addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      e.preventDefault();
      const q = e.target.value.trim();
      if (!q) {
        $('#randomCase').click();
        return;
      }
      const found = CASES.find((c) => c.id === q)
        || CASES.find((c) => c.id.endsWith(q))
        || CASES.find((c) => c.id.includes(q));
      if (found) {
        state.mode = 'case';
        state.filter = '全部';
        state.caseId = found.id;
        state.revealed = false;
        $('#caseSearch').value = '';
        renderControls();
        renderAll(true);
        toast(`已切换到 ${found.id}`);
      } else {
        toast('没找到这个编号，已随机换一位');
        $('#caseSearch').value = '';
        $('#randomCase').click();
      }
    });

    // 手动组别
    $('#manualGroups').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-group]');
      if (!btn) return;
      state.manual.group = btn.dataset.group;
      renderControls();
      renderAll(false);
    });

    // 手动滑块
    $('#manualScore').addEventListener('input', (e) => {
      state.manual.score = Number(e.target.value);
      $('#manualScoreVal').textContent = state.manual.score;
      renderAll(false);
    });
    $('#manualRecall').addEventListener('input', (e) => {
      state.manual.recall = Number(e.target.value);
      $('#manualRecallVal').textContent = state.manual.recall;
      renderAll(false);
    });

    // 开始推演
    $('#runBtn').addEventListener('click', () => {
      const btn = $('#runBtn');
      if (btn.classList.contains('thinking')) return;
      const label = btn.querySelector('.btn-label');
      const original = label.textContent;
      btn.classList.add('thinking');
      label.textContent = '小安正在推演…';
      window.setTimeout(() => {
        btn.classList.remove('thinking');
        label.textContent = original;
        renderAll(true);
        if (window.innerWidth <= 1020) {
          $('#resultCard').scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 360);
    });

    // 揭晓 / 藏起演示答案
    function toggleReveal() {
      if (state.mode !== 'case') return;
      state.revealed = !state.revealed;
      renderAll(true);
    }
    $('#revealBtn').addEventListener('click', toggleReveal);
    $('#resultTop').addEventListener('click', (e) => {
      if (e.target.closest('[data-action="reveal"]')) toggleReveal();
    });

    // 回放：谁更准 tab
    $('#highlightTabs').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-highlight]');
      if (!btn) return;
      state.highlight = btn.dataset.highlight;
      $$('#highlightTabs button').forEach((b) => b.classList.toggle('active', b === btn));
      renderCasesTable();
    });

    // 回放：把案例带回单人推演
    $('#casesTable').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-case-id]');
      if (!btn) return;
      const id = btn.dataset.caseId;
      state.filter = '全部';
      state.revealed = false;
      switchCase(id);
      $('#caseSearch').value = '';
      $('#lab').scrollIntoView({ behavior: 'smooth', block: 'start' });
      toast(`已把 ${id} 带到单人推演`);
    });

    // 窗口宽度跨过手机/桌面断点时，重画 SVG 图表（避免手机端图表被横向裁切）
    let resizeTimer = null;
    window.addEventListener('resize', () => {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        const nowCompact = isCompact();
        if (nowCompact === wasCompact) return;
        wasCompact = nowCompact;
        renderAll(false);
        renderScatter();
        renderStepsChart();
      }, 160);
    });
  }

  /* ------------------------------------------------------------------------
     初始化
     ------------------------------------------------------------------------ */
  function renderReplay() {
    renderKpi();
    renderMaeBars();
    renderScatter();
    renderStepsChart();
    renderCasesTable();
  }

  function init() {
    renderControls();
    renderAll(true);
    renderReplay();
    renderMethods();
    bindEvents();
    // 首次打开时，给指标条一点入场动画
    window.setTimeout(() => {
      $$('#maeBars .bar-fill, #kpiGrid .kpi-card').forEach((el) => el.classList.add('in'));
    }, 80);
  }

  init();
})();
