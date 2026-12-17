/* Run with node --test tests/demo_retrieval.test.cjs. No browser or dependencies required. */
const test = require('node:test');
const assert = require('node:assert/strict');

global.window = {};
for (const name of ['groundvqa_data', 'demo_data', 'day1_details', 'retrieval']) {
  require('../docs/' + name + '.js');
}
const {GROUNDVQA_DATA:dev, EGOMEMORY_DATA:pilot, DAY1_DETAILS:details, EgoRetrieval} = window;
const {completed, search} = EgoRetrieval;
const first = dev.clips.filter(c => c.video_label === 'dev_1');
const day = pilot.clips.map(c => ({...c, state_changes:details.events[c.id] || []}));
const find = (clips, time, query, method='M2') => search(completed(clips, time), query, method, time);

test('default and original suitcase queries both show the placement', () => {
  for (const time of [150, first.at(-1).end]) {
    for (const q of ['Where did I put the folded item?', 'What did I put in the suitcase?']) {
      assert.match(find(first, time, q).quote, /places a folded item into the suitcase/);
    }
  }
});

test('lock examples reveal relevant evidence only after the source clip ends', () => {
  for (const [clips,q,start,end,answer] of [
    [first, 'What color was the envelope?', 120, 150, /yellow envelope/],
    [day, 'Who describes the puzzle?', 41700, 42480, /Alice.*describes a puzzle/],
  ]) {
    assert.ok(completed(clips,start).length > 0);
    assert.equal(find(clips,start,q).hits.length, 0);
    assert.match(find(clips,end,q).quote, answer);
  }
});

test('the local methods search different sources even on a short history', () => {
  const q = 'Where did I put the folded item?';
  assert.equal(find(first,150,q,'M0').corpus.length, 1);
  assert.ok(find(first,150,q,'M1').hits.length);
  assert.match(find(first,150,q,'M2+').quote, /→ in suitcase/);
  const clip = {start:0, end:30, caption:'onlycaption', segments:[
    {frames:'f0', text:'sampled'}, {frames:'f2–f3',text:'betweensamples'}
  ]};
  assert.equal(find([clip],630,'sampled','M1').hits.length,1);
  assert.equal(find([clip],630,'onlycaption betweensamples','M1').hits.length,0);
  assert.equal(find([clip],630,'onlycaption betweensamples','M2').hits.length,1);
});

test('DAY1 has the ten original multiple-choice questions, isolated from search', () => {
  assert.equal(Object.keys(details.questions).length,10);
  for (const {qid,gold} of pilot.predictions) {
    const q = details.questions[qid];
    assert.deepEqual(Object.keys(q).sort(),['choices','question']);
    assert.ok(q.question.trim());
    assert.equal(q.choices.length,4);
    assert.ok(q.choices.every(x => x.trim()));
    assert.ok(q.choices[gold.charCodeAt(0)-65]);
  }
  assert.equal(details.questions[1].question,'Who used the screwdriver first?');
});

test('event search waits for each source observation as well as the clip', () => {
  const event = find(day,44280,'Where did I carry the cardboard box?','M2+');
  assert.equal(event.corpus.length,9);
  assert.match(event.quote,/cardboard box.*→.*table/);
  const clip = day.find(c=>c.end===41700);
  assert.equal(completed([clip],41699.99).length,0);
  assert.equal(completed([clip],41700)[0].state_changes.length,3);
  assert.equal(completed([clip],41700.08)[0].state_changes.length,7);
  assert.equal(completed([clip],41700)[0].state_changes.length,3);
});

test('later clips cannot alter earlier BM25 scores or matches', () => {
  const q='folded item';
  const earlier=find(first,150,q).hits;
  const future={start:150,end:180,caption:q.repeat(1000)};
  assert.deepEqual(find([...first,future],150,q).hits,earlier);
  assert.equal(find(first,0,q).hits.length,0);
  assert.equal(find(first,150,'the').hits.length,0);
});

test('all 150 recorded clip references are in the right video and completed', () => {
  let refs=0;
  for (const data of [dev,pilot]) {
    for (const row of data.predictions) {
      const allowed=completed(data.clips,row.qtime);
      for (const id of row.ev_ids) {
        assert.ok(allowed.some(c=>c.video_label===row.video_label && (c.id===id || c.short_id===id)),id);
        refs++;
      }
    }
  }
  assert.equal(refs,150);
});
