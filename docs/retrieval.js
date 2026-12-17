// Local search only. Frozen benchmark predictions never enter the search corpus.
window.EgoRetrieval = (() => {
'use strict';
const arr = value => Array.isArray(value) ? value : [];
const str = value => String(value ?? '');
const stop=new Set('a an the and or but in at on to of from for by with about into out up down off over under near through where when what which who whom whose how why was were is are am be been being do does did have has had can could would should may might will shall i me my mine we our you your he she it its they them this that these those there here then earlier later first last after before during please tell show find give color'.split(' '));
const tokens = text => (str(text).toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]).filter(w=>!stop.has(w)&&w.length>1);
const textOf = c => [c.caption,c.transcript,...arr(c.objects),...arr(c.segments).map(s=>s?.text)].filter(Boolean).join(' ');

function completed(clips, time) {
  return clips.filter(c => c.end <= time).map(c => {
    const changes = arr(c.state_changes);
    if (!changes.some(x => x.observed_until > time)) return c;
    return {...c, state_changes: changes.filter(x => !(x.observed_until > time))};
  });
}

function sampleTimes(start, end) {
  return Array.from({length:64}, (_, i) => start + (end - start) * i / 63);
}

function piecesFor(c, method, times) {
  const segments = arr(c.segments);
  const sentences = str(c.caption).split(/(?<=[.!?])\s+/);
  if (method === 'M1') {
    const local = times.filter(t => t >= c.start && t < c.end).map(t => Math.floor(t - c.start));
    if (times.at(-1) === c.end) local.push(Math.ceil(c.end - c.start) - 1);
    if (!local.length) return [];
    if (!segments.length) return sentences;
    return segments.filter(s => {
      const indices = str(s.frames).match(/\d+/g)?.map(Number);
      return indices && local.some(f => f >= indices[0] && f <= indices.at(-1));
    }).map(s => s.text);
  }
  if (method === 'M2+') {
    return arr(c.state_changes).map(x => x.obj + ' · ' + x.before + ' → ' + x.after);
  }
  return [...segments.map(s => s.text), ...sentences, ...str(c.transcript).split('\n'), ...arr(c.objects)];
}

function excerpt(pieces, terms) {
  let best = '', score = -1;
  for (const piece of pieces) {
    const words = new Set(tokens(piece));
    const coverage = terms.filter(term => words.has(term)).length;
    // Prefer a short action sentence over a bare object tag or a whole transcript.
    const action = /\b(put|plac\w+|pick\w*|open\w*|describ\w*|fold\w*|writ\w*|carr\w*|mov\w*|hold\w*)\b/i.test(piece);
    const placement = terms.includes('put') && /\b(put|places?|placing|placed)\b/i.test(piece);
    const rank = 10 * coverage + (words.size > 2 ? 2 : 0) + Number(action) + Number(placement) - Math.min(piece.length, 500) / 1000;
    if (rank > score) { best = piece; score = rank; }
  }
  return best;
}

function bm25(clips, terms) {
  if (!clips.length || !terms.length) return [];
  const docs = clips.map(({c, pieces}) => {
    const words = tokens(pieces.join(' '));
    const counts = new Map();
    words.forEach(w => counts.set(w, (counts.get(w) || 0) + 1));
    return {c, pieces, counts, length:words.length};
  });
  const avg = docs.reduce((n, d) => n + d.length, 0) / docs.length || 1;
  const idf = new Map(terms.map(w => {
    const df = docs.filter(d => d.counts.has(w)).length;
    return [w, Math.log(1 + (docs.length - df + .5) / (df + .5))];
  }));
  return docs.map(d => {
    let score = 0;
    for (const w of terms) {
      const f = d.counts.get(w) || 0;
      score += idf.get(w) * f * 2.2 / (f + 1.2 * (.25 + .75 * d.length / avg));
    }
    return {c:d.c, score, pieces:d.pieces};
  }).filter(x => x.score > 0)
    .sort((a,b) => b.score - a.score || b.c.end - a.c.end)
    .slice(0, 3);
}

function search(past, query, method, time) {
  const terms = [...new Set(tokens(query))];
  const candidates = method === 'M0' ? past.slice(-1) : past;
  const times = method === 'M1' && past.length ? sampleTimes(past[0].start, time) : [];
  const docs = candidates.map(c => ({c, pieces: piecesFor(c, method, times).filter(Boolean)}));
  const searchable = docs.filter(d => d.pieces.length);
  const corpus = method === 'M2+' || method === 'M1' ? searchable.map(d => d.c) : candidates;
  const hits = bm25(searchable, terms);
  const quote = hits.length ? excerpt(hits[0].pieces, terms) : '';
  return {past, corpus, searchable, terms, hits, quote};
}
return {completed, search, tokens, textOf};
})();
