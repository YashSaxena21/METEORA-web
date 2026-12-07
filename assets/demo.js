(() => {
  const presets = window.METEORA_DEMO;
  if (!Array.isArray(presets) || !presets.length) return;
  const el = id => document.getElementById(id);
  const example = el('demo-example');
  const k = el('demo-k');
  const rationaleBox = el('demo-rationales');
  let scenario;
  const option = (value, label) => {
    const o = document.createElement('option');
    o.value = value;
    o.textContent = label;
    return o;
  };
  const node = (tag, text, cls) => {
    const out = document.createElement(tag);
    out.textContent = text;
    if (cls) out.className = cls;
    return out;
  };
  const isGold = index => scenario.evidence.includes(index);
  const passage = (index, detail = '') => {
    const item = document.createElement('li');
    item.append(node('span', 'Passage ' + (index + 1), 'demo-id'));
    if (isGold(index)) item.append(node('span', 'Supporting evidence', 'demo-gold'));
    item.append(node('p', scenario.passages[index]));
    if (detail) item.append(node('small', detail));
    return item;
  };
  const active = () => scenario.rationales.length === 1 ? [0] :
    Array.from(rationaleBox.querySelectorAll('input:checked'), input => Number(input.value));
  const count = (target, selected) => {
    const matched = selected.filter(isGold).length;
    const summary = el(target);
    const available = scenario.evidence.length;
    summary.dataset.coverage = available && matched === available ? 'full' : 'partial';
    summary.replaceChildren(
      node('strong', selected.length + (selected.length === 1 ? ' passage kept' : ' passages kept')),
      node('span', available ? matched + '/' + available + ' supporting passages' : 'No supporting evidence in the candidate set')
    );
  };
  const update = () => {
    const keys = active();
    const result = scenario.variants[keys.join(',')];
    const top = scenario.baseline.slice(0, Number(k.value));
    el('demo-fixed').replaceChildren(...top.map(i => passage(i, 'Query similarity: ' + scenario.scores[i].toFixed(2))));
    el('demo-picked').replaceChildren(...result.selected.map(i => {
      const paired = result.matches.filter(match => match.passage === i).map(match => match.rationale + 1);
      const why = paired.length ? 'Best match for ' + (paired.length === 1 ? 'rationale ' : 'rationales ') + paired.join(', ') : 'Added by the adaptive cutoff';
      return passage(i, why);
    }));
    if (!result.selected.length) el('demo-picked').append(node('li', 'No passages selected.'));
    count('demo-fixed-count', top);
    count('demo-picked-count', result.selected);
    el('demo-budget').disabled = !result.selected.length || result.selected.length === Number(k.value);
    el('demo-budget').dataset.count = String(result.selected.length);
    const matches = result.matches.map(match => 'Rationale ' + (match.rationale + 1) + ' → passage ' + (match.passage + 1));
    el('demo-trace').textContent = 'Pairing: ' + matches.join(' · ') +
      (result.pooled.length ? '. Adaptive cutoff kept ' + result.pooled.map(i => 'passage ' + (i + 1)).join(', ') + '.' : '.');
  };
  const load = () => {
    scenario = presets.find(item => item.id === example.value) || presets[0];
    el('demo-question-text').textContent = scenario.question;
    el('demo-takeaway').textContent = scenario.takeaway;
    k.replaceChildren(...scenario.passages.map((_, i) => option(i + 1, i + 1)));
    k.value = String(scenario.k);
    rationaleBox.replaceChildren(...scenario.rationales.map((text, i) => {
      if (scenario.rationales.length === 1) return node('p', text);
      const label = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.value = i;
      input.checked = true;
      label.append(input, node('span', (i + 1) + '. ' + text));
      return label;
    }));
    el('demo-candidates').replaceChildren(...scenario.passages.map((_, i) => passage(i)));
    update();
  };
  example.replaceChildren(...presets.map(item => option(item.id, item.title)));
  example.addEventListener('change', load);
  k.addEventListener('change', update);
  rationaleBox.addEventListener('change', event => {
    if (!active().length) event.target.checked = true;
    update();
  });
  el('demo-budget').addEventListener('click', event => {
    k.value = event.currentTarget.dataset.count;
    update();
  });
  load();
  el('demo-interactive').hidden = false;
  el('demo-loading').hidden = true;
})();
