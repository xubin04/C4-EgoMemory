(() => {
'use strict';
const $ = id => document.getElementById(id);
const arr = x => Array.isArray(x) ? x : [];
const str = x => x == null ? '' : String(x);
const esc = x => str(x).replace(/[&<>'\x22]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));
const finite = x => x !== null && x !== '' && x !== undefined && Number.isFinite(Number(x));
const num = (x,fallback=0) => finite(x) ? Number(x) : fallback;
const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
const uniq = xs => [...new Set(xs)];
const fmt = (n,d=0) => finite(n) ? Number(n).toLocaleString('en-US',{maximumFractionDigits:d}) : '—';
const pct = n => finite(n) ? `${(Number(n)*100).toFixed(1)}%` : '—';
const ms = n => finite(n) ? `${fmt(n,2)} ms` : '—';
const seconds = n => finite(n) ? `${fmt(Number(n)/1000,2)} s` : '—';
const truth = value => value === true || value === 1 || value === '1' || str(value).toLowerCase() === 'true';
const icon = name => `<svg class='icon' aria-hidden='true'><use href='#i-${name}'/></svg>`;
const badge = (text,tone='') => `<span class='badge ${tone}'>${esc(text)}</span>`;
const btn = (act,value,label,selected=null,cls='',extra='') => `<button type='button' data-act='${esc(act)}' data-v='${esc(value)}'${selected===null?'':` aria-pressed='${!!selected}'`} class='${cls}' ${extra}>${label}</button>`;
const set = (id,html) => { const el=$(id); if(el) el.innerHTML=html; };
const clockText = (value,absolute=false,round=false) => { if(!finite(value)) return '—'; const t=Math.max(0,round?Math.round(Number(value)):Math.floor(Number(value)+1e-7)); const pad=n=>String(n).padStart(2,'0'); return (absolute||t>=3600?`${pad(Math.floor(t/3600))}:`:'')+`${pad(Math.floor(t/60)%60)}:${pad(t%60)}`; };
const methods = {M0:'M0 Current',M1:'M1 64-Frame',M2_flat:'M2_flat',M2:'M2 EgoRAG','M2+':'M2+ Event'};
const quad = {retrieved_and_correct:['Hit & Correct','hitok'],retrieved_but_wrong:['Hit & Wrong','hitbad'],missed_but_correct:['Miss & Correct','missok'],missed_and_wrong:['Miss & Wrong','missbad']};
const pairNames = {dev_1_file:'File Color',dev_2_towel:'Workbench Towel',dev_3_shoes:'Shoes Placement',dev_3_towel_location:'Towel Location'};
const G = window.GROUNDVQA_DATA || {}, E = window.EGOMEMORY_DATA || {};
const day1 = window.DAY1_DETAILS || {};
const {completed, search, tokens, textOf} = window.EgoRetrieval;
const defaults = ['Where did I put the folded item?', 'Where did I carry the cardboard box?'];
function records(raw){ if(Array.isArray(raw)) return raw.filter(Boolean); if(!raw||typeof raw!=='object') return []; if('qid' in raw) return [raw]; return Object.entries(raw).flatMap(([key,value])=>records(value).map(row=>row.method?row:{...row,method:key})); }
function normalize(raw,ego){
 const clips=arr(raw.clips).filter(c=>c&&c.id!=null&&finite(c.start)&&finite(c.end)&&+c.end>+c.start).map(c=>({...c,id:str(c.id),start:+c.start,end:+c.end})).sort((a,b)=>a.start-b.start);
 const metrics=arr(raw.metrics).filter(Boolean).map(row=>Object.fromEntries(Object.entries(row).map(([k,v])=>[k.replace(/^\uFEFF/,'').trim(),v])));
 const predictions=records(raw.predictions).filter(p=>p.qid!=null).map(p=>({...p,qid:str(p.qid),method:str(p.method).trim()}));
 const videos=ego?[{label:'DAY1',video_id:'DAY1'}]:arr(raw.videos).filter(Boolean);
 if(!ego&&!videos.length) uniq(clips.map(c=>c.video_label).filter(Boolean)).forEach(label=>videos.push({label,video_id:clips.find(c=>c.video_label===label)?.video_id}));
 const byID=new Map(); clips.forEach(c=>{byID.set(c.id,c);if(c.short_id)byID.set(str(c.short_id),c);});
 const metric=m=>metrics.find(row=>row.method===m);
 const questions=uniq(predictions.map(p=>p.qid)).map(qid=>{ const rows=predictions.filter(p=>p.qid===qid);const base=rows.find(p=>p.method==='M2')||rows[0];const suffix=str(qid).match(/(\d+)$/);return {qid,rows,base,n:num(base.num,suffix?+suffix[1]:0)}; }).sort((a,b)=>a.n-b.n);
 return {raw,clips,metrics,metric,predictions,videos,byID,questions,ego};
}
const data=[normalize(G,false),normalize({
  ...E,
  clips:arr(E.clips).map(c=>({...c,state_changes:day1.events?.[c.id] || []})),
  predictions:arr(E.predictions).map(p=>({...p,...day1.questions?.[p.qid]}))
},true)];
const cases=arr(G.ambiguity_cases).filter(c=>c&&c.pair_id!=null);
const pairs=uniq(cases.map(c=>str(c.pair_id)));
const state={ds:0,mode:0,video:data[0].videos[0]?.label||'',time:0,method:'M2',query:defaults[0],focus:'',lock:null,pair:pairs[0]||'',ambiguous:true,policy:'C2',reply:'',filter:'all',qid:'',result:0,testModel:'8B',replayIdx:0,notice:''};
const db=()=>data[state.ds];
const tm=t=>clockText(t,!!state.ds);
const range=(a,b)=>`${tm(a)}–${tm(b)}`;
const activeVideo=()=>db().videos.find(v=>v.label===state.video)||db().videos[0]||{};
const clipsFor=(d,label)=>{ const v=d.videos.find(x=>x.label===label);return d.ego?d.clips:d.clips.filter(c=>c.video_label===label||(v?.video_id&&c.video_id===v.video_id)); };
const pool=()=>clipsFor(db(),state.video);
function bounds(){const clips=pool(),v=activeVideo();const lo=state.ds?(clips[0]?.start??0):0;const end=clips.reduce((m,c)=>Math.max(m,c.end),lo);const hi=state.ds?end:Math.max(end,num(v.duration));return [lo,Math.max(lo,hi)];}
const eligible = () => completed(pool(), state.time);
const caseNow = () => cases.find(c=>str(c.pair_id)===state.pair&&truth(c.is_ambiguous)===state.ambiguous)||cases.find(c=>str(c.pair_id)===state.pair);
const questionNow = () => db().questions.find(q=>q.qid===state.qid);
const predNow = () => questionNow()?.rows.find(p=>p.method===state.method);
const winList = windows => arr(windows).filter(w=>Array.isArray(w)&&finite(w[0])&&finite(w[1])&&+w[1]>=+w[0]).map(w=>[+w[0],+w[1]]);
const winText = windows => winList(windows).map(w=>range(...w)).join(', ')||'—';
const overlaps = (c,w) => c.start<w[1]&&c.end>w[0];
const fullLabel = c => c.short_id||c.id;
const clipTitle = c => `${fullLabel(c)} · ${range(c.start,c.end)}`;
function setTime(t){const [lo,hi]=bounds();state.time=clamp(num(t,lo),lo,hi);}
function setVideo(label,time){const v=db().videos.find(v=>v.label===label)||db().videos[0];const next=v?.label||'';if(next!==state.video)clearVideo();state.video=next;state.focus='';setTime(time??bounds()[1]);}
function defaultLive(){state.mode=0;state.method='M2';state.notice='';state.focus='';state.lock=null;state.video=db().videos[0]?.label||'';state.query=defaults[state.ds];const [lo,hi]=bounds();setTime(state.ds?hi:Math.min(hi,Math.max(lo,150)));}
function changeDataset(index){if(index!==state.ds)clearVideo();state.ds=index;state.filter='all';state.qid='';state.reply='';defaultLive();}
function openCase(){const c=caseNow();if(!c)return;state.ambiguous=truth(c.is_ambiguous);state.reply='';state.lock=null;state.focus='';state.notice='';setVideo(c.video_label,c.query_time);}
function quadrant(p){if(!p)return '';return p.quadrant||(truth(p.target_hit)?(truth(p.correct)?'retrieved_and_correct':'retrieved_but_wrong'):(truth(p.correct)?'missed_but_correct':'missed_and_wrong'));}
const filteredQuestions = () => db().questions.filter(q=>state.ds||state.filter==='all'||quadrant(q.rows.find(p=>p.method==='M2'))===state.filter);
function syncQuestion(id){const list=filteredQuestions();const q=list.find(x=>x.qid===id)||list[0];state.qid=q?.qid||'';state.focus='';state.lock=null;state.notice='';if(!q)return;const p=q.rows.find(p=>p.method===state.method)||q.base;if(!state.ds){const v=db().videos.find(v=>v.video_id===p.video_id);setVideo(p.video_label||v?.label,p.qtime);}else setVideo('DAY1',p.qtime);}
function returnToSearch(){
  if(state.mode===0)return;
  const question = state.mode===1 ? caseNow()?.question : questionNow()?.base.question;
  state.query = question || '';
  if(state.method==='M2_flat')state.method='M2';
  state.mode=0;
  state.lock=null;
  state.notice=question?'Searching the same question in completed clips.':'Enter a question to search completed clips.';
}
function setMode(mode){
  if(state.mode===mode)return;
  state.notice='';state.focus='';state.lock=null;
  if(mode===0){returnToSearch();return;}
  const switched=mode===1&&state.ds;
  if(switched)changeDataset(0);
  state.mode=mode;
  if(mode===1){
    openCase();
    if(switched)state.notice='Switched to GroundVQA Dev for the paired clarification examples.';
  }else{
    if(!state.ds&&!['M0','M1','M2'].includes(state.method))state.method='M2';
    syncQuestion(state.qid);
  }
}
function highlighted(text,terms){const words=new Set(terms);return str(text).split(/([\p{L}\p{N}]+)/gu).map(x=>words.has(x.toLowerCase())?`<mark>${esc(x)}</mark>`:esc(x)).join('');}
function evidenceModel(){
 const allowed=eligible();
 const byId=new Map(allowed.map(c=>[c.id,c]));
 const safe=id=>byId.get(db().byID.get(str(id))?.id)||null;
 let cards=[],windows=[],terms=[],live=null;
 if(state.mode===0){live=search(allowed,state.query,state.method,state.time);cards=live.hits.map(x=>x.c);terms=live.terms;}
 if(state.mode===1){const c=caseNow();if(c){windows=arr(c.candidates).flatMap(k=>winList(k.temporal_windows).map(w=>({w,kind:str(k.id)===state.reply?'intended':'candidate'})));cards=allowed.filter(clip=>windows.some(x=>overlaps(clip,x.w)));terms=uniq(tokens(c.question));}}
 if(state.mode===2){const q=questionNow(),p=predNow();const ref=q?.rows.find(x=>x.method==='M2')||q?.base;windows=winList(ref?.target_windows).map(w=>({w,kind:''}));cards=arr(p?.ev_ids).map(safe).filter(Boolean);terms=uniq(tokens(ref?.question));}
 cards=uniq(cards);const ranked=cards.slice();const focus=safe(state.focus);if(focus){cards=[focus,...cards.filter(c=>c.id!==focus.id)];}else state.focus='';
 return {cards,ranked,focus,windows,terms,live,allowed,safe};
}
function renderNavigation(){
 const g=data[0],e=data[1];const count=(d)=>d.metric('M2')?.questions??d.questions.length;
 set('datasets',btn('ds',0,`<span>GroundVQA / Ego4D Dev</span><small>Primary · ${g.clips.length} 1-FPS clips · ${esc(count(g))} Qs · ${cases.length} cases / ${pairs.length} pairs</small>`,!state.ds)+btn('ds',1,`<span>EgoLife DAY1 Stream</span><small>1.14h · ${e.clips.length} clips · ${esc(count(e))} pilot Qs</small>`,!!state.ds));
 const clarify=state.ds?'2. Clarification · opens GroundVQA':'2. Selective Clarification (C0–C2)';
 set('modes',['1. Causal Retrieval',clarify,'3. Benchmark QA Replay'].map((name,i)=>btn('mode',i,esc(name),state.mode===i)).join(''));
}
function boundary(direction){
  const [lo,hi]=bounds();
  const ends=pool().map(c=>c.end);
  return direction<0 ? ends.reverse().find(t=>t<state.time)??lo : ends.find(t=>t>state.time)??hi;
}
function clockHint(){
  if(state.mode!==0)return 'Changing the time opens keyword retrieval with this question.';
  const count=pool().length-eligible().length;
  return count ? count+' locked · Selecting a locked clip advances time to its end.' : 'All clips are available.';
}
function renderTimeline(model){
 const [lo,hi]=bounds(),span=hi-lo||1,clips=pool();const pos=t=>clamp((t-lo)/span*100,0,100);const x=pos(state.time);const selected=new Set(model.ranked.map(c=>c.id));
 const videoHTML=state.ds?badge(`DAY1 · ${range(lo,hi)}`,'blue'):db().videos.map(v=>{const end=clipsFor(db(),v.label).reduce((m,c)=>Math.max(m,c.end),num(v.duration));return btn('video',v.label,`${esc(v.label)} · ${tm(end)}`,v.label===state.video);}).join('');
 set('videos',videoHTML||badge('No video metadata','amber'));
 set('clock-label',`${icon('clock')}<span>Query time</span><strong class='clock'>${tm(state.time)}</strong>${badge(`${model.allowed.length} / ${clips.length} eligible`,'green')}`);
 set('track',clips.map(c=>{const locked=c.end>state.time;const title=clipTitle(c)+(locked?' · Locked future · Advance to '+tm(c.end):' · Eligible');const cls=`block${locked?' locked':selected.has(c.id)?' retrieved':''}${state.focus===c.id?' focused':''}`;return btn('clip',c.id,'',null,cls,`style='left:${pos(c.start)}%;width:${Math.max(0,pos(c.end)-pos(c.start))}%' title='${esc(title)}' aria-label='${esc(title)}' data-tip='${esc(title)}'`);}).join(''));
 $('wall').style.left=`${x}%`;$('wall-tag').textContent=`CAUSAL CUTOFF · t ≤ ${tm(state.time)}`;
 $('wall-tag').style.left=`clamp(0px,calc(${x}% - 92px),max(0px,100% - 190px))`;
 set('windows',model.windows.map(({w,kind})=>{const left=pos(w[0]),right=pos(w[1]);return right>left?`<span class='window ${kind}' style='left:${left}%;width:${right-left}%' title='${esc(range(...w))}'></span>`:'';}).join(''));
 const slider=$('clock');slider.min=lo;slider.max=hi>lo?hi:lo+1;slider.value=state.time;slider.disabled=hi<=lo;slider.setAttribute('aria-valuetext',tm(state.time));
 set('ticks',[0,.25,.5,.75,1].map(f=>`<span>${tm(lo+span*f)}</span>`).join(''));
 const jump=(v,label,disabled)=>btn('jump',v,label,null,'',disabled?'disabled':'');
 const atStart=state.time<=lo, atEnd=state.time>=hi;
 set('jumps',jump('start','Start',atStart)+jump('-30','−30s',atStart)+
   jump('prev','‹ Prev clip',atStart)+jump('next','Next clip ›',atEnd)+
   jump('30','+30s',atEnd)+jump('end','End',atEnd));
 $('clip-status').textContent=clockHint();
 syncPreview();
}
function strategyHint(live){
 const description={
   M0:'Search only the latest completed clip.',
   M1:state.ds?'Search captions at 64 evenly spaced sample times.':'Search the 1-FPS descriptions at 64 evenly spaced sample times.',
   M2:'Search captions, speech, objects and segment descriptions.',
   'M2+':'Search object names and before/after states in completed events.'
 }[state.method];
 const coverage=live.corpus.length+' of '+live.past.length+' completed clips searched.';
 const compare=state.method==='M1'&&live.past.length&&live.past.length===live.corpus.length
   ?' Sampling covers every clip here. Matching results may overlap with M2.':'';
 return `<p class="hint">${description} <b>${coverage}</b>${compare}</p>`;
}
function presets(){
 if(state.ds)return [
   {q:defaults[1]}, {q:'What did I do with the clapperboard?'}, {q:'What happened to the smartphone?'},
   {q:'Who describes the puzzle?',lock:[11*3600+35*60,11*3600+48*60]}
 ];
 const example=state.video==='dev_1'?[{q:defaults[0]}]:[];
 const source=db().questions.filter(q=>q.base.video_label===state.video&&q.base.question)
   .slice(0,3-example.length).map(q=>({q:q.base.question}));
 return [...example,...source,{q:'What color was the envelope?',video:'dev_1',lock:[120,150]}];
}
function runPreset(p){
 if(!p)return;
 state.notice='';state.focus='';state.lock=null;state.query=p.q;
 if(!p.lock)return;
 const [from,to]=p.lock;
 state.method='M2';
 setVideo(p.video||state.video,from);
 state.lock={from:state.time,to};
 state.notice='Causal lock demo · '+state.video+' · M2 · '+range(from,to);
}
function renderLive(model){const {past,corpus,searchable,terms,hits}=model.live;const m=state.method;const locked=state.lock&&state.time<state.lock.to;let reply='';
 if(locked){reply=`${badge('Causal lock active','rose')}<p>${past.length} completed clips are available at <b class="mono">${tm(state.time)}</b>. ${hits.length?'Earlier keywords do not establish the later event.':'None matches this question.'}</p>${btn('unlock','','Advance to '+tm(state.lock.to),null,'unlock')}<p class="fine">Run the same question when more clips are available.</p>`;}
 else if(!past.length)reply=`${badge('No completed observations','rose')}<p>No clip has ended yet.</p>`;
 else if(!corpus.length)reply=`${badge('No eligible events','amber')}<p>No completed clips meet this strategy's selection rule.</p>`;
 else if(!searchable.length)reply=`${badge('Metadata-only memory','amber')}<p>${corpus.length} completed clips are available to inspect, but no searchable clip text is exported for this selection. Keyword search needs that text.</p>${state.ds?btn('mode',2,'Open recorded QA replay →'):''}`;
 else if(!terms.length)reply=`${badge('No content keywords','amber')}<p>Enter an object, action or other content word.</p>`;
 else if(!hits.length)reply=`${badge('No grounded match','amber')}<p>No eligible clip text matches the query keywords. The system abstains.</p>`;
 else {
   const top=hits[0].c;
   reply=`${badge('Keyword match','green')} ${badge(hits.length+' matching clip'+(hits.length===1?'':'s'),'blue')}
     <p class="answer-quote">${highlighted(model.live.quote,terms)}</p>
     <p class="fine">Extractive evidence · ${esc(clipTitle(top))}</p>`;
 }
 if(state.lock&&!locked)reply=`<div class="note good">Clock advanced to ${tm(state.time)}. Newly available clips · ${past.filter(c=>c.end>state.lock.from).length}</div>`+reply;
 const examples=presets().map((p,i)=>{
   const label=p.lock ? icon('lock')+' Causal Lock Demo · '+(p.video||'DAY1')+' · M2 · '+range(...p.lock) : esc(p.q);
   return btn('preset',i,label,null,p.lock?'lock-chip':'');
 }).join('');
 set('main-panel',`<div class="panel-title"><h3>${icon('search')} Query memory</h3>${badge('Local keyword search','blue')}</div>
   <p class="hint">These browser approximations search saved descriptions. ${btn('mode',2,'Compare recorded answers →',null,'text-link')}</p>
   <div class="group">${['M0','M1','M2','M2+'].map(x=>btn('method',x,esc(methods[x]),m===x)).join('')}</div>
   ${strategyHint(model.live)}
   <form class="search" id="search-form"><input id="query" type="search" maxlength="600" autocomplete="off" aria-label="Memory query" value="${esc(state.query)}" placeholder="Ask about an object or event…"><button class="primary" type="submit">${icon('search')} Search</button></form>
   <div class="presets">${examples}</div>
   <div class="response"><div class="row spread"><h3>Evidence response</h3><span class="fine mono">${tm(state.time)}</span></div>
   <div class="hint">${esc(state.query)}</div>${reply}</div>`);
}
function policyAsks(c,p){return p==='C1'||(p==='C2'&&truth(c.is_ambiguous));}
function plausible(c){const ids=arr(c?.plausible_ids);return arr(c?.candidates).filter(k=>ids.includes(k.id));}
function correctAnswer(a,b){return a!=null&&b!=null&&str(a).trim().toLowerCase()===str(b).trim().toLowerCase();}
function scorePolicy(policy){let asks=0,unnecessary=0,correct=0,ambRisk=0,ambN=0,clearN=0;for(const c of cases){const ask=policyAsks(c,policy),amb=truth(c.is_ambiguous),opts=plausible(c);const reference=arr(c.candidates).find(k=>k.id===c.intended_id);let chance=0;if(ask){asks++;if(!amb)unnecessary++;chance=correctAnswer(reference?.answer,c.gold_answer)?1:0;}else if(opts.length)chance=opts.filter(k=>correctAnswer(k.answer,c.gold_answer)).length/opts.length;correct+=chance;if(amb){ambRisk+=1-chance;ambN++;}else clearN++;}return {accuracy:cases.length?correct/cases.length:null,asks:cases.length?asks/cases.length:null,unnecessary,clearN,risk:ambN?ambRisk/ambN:null};}
function scorecard(){const policies=['C0','C1','C2'];const scores=policies.map(scorePolicy);return `<div class='score'><h4 class='subhead'>Annotation-based simulation · ${cases.length} dev cases</h4><p class="hint">C2 follows the annotated ambiguity label. The scores below assume the recorded reply. <a href="#clarification-test">See measured Test-28 results ↗</a></p><div class='table-wrap'><table><thead><tr><th>Policy</th><th>Accuracy</th><th>Asks / Q</th><th>Extra asks</th></tr></thead><tbody>${policies.map((p,i)=>{const s=scores[i];return `<tr><td>${p}</td><td>${pct(s.accuracy)}</td><td>${s.asks==null?'—':s.asks.toFixed(2)}</td><td>${s.unnecessary} / ${s.clearN}</td></tr>`;}).join('')}</tbody></table></div><p class='fine'>C0: ${pct(scores[0].risk)} expected error on ambiguous queries under uniform guessing. C1: ${pct(scores[1].clearN?scores[1].unnecessary/scores[1].clearN:null)} unnecessary asks on clear queries.</p><p class='fine'>C0 shows the expected score under uniform guessing.</p></div>`;}
function answerBadge(c,answer){const i=arr(c.choices).findIndex(x=>correctAnswer(x,answer));return `${i>=0?badge(String.fromCharCode(65+i),'green'):''} <strong>${esc(answer??'No answer annotation')}</strong>`;}
function renderClarify(){const c=caseNow();if(!c){set('main-panel',empty('No paired cases','The GroundVQA ambiguity_cases export is unavailable.'));return;}
 const opts=plausible(c),ask=policyAsks(c,state.policy);const selected=arr(c.candidates).find(k=>str(k.id)===state.reply);const amb=truth(c.is_ambiguous);let dialogue='';
 if(ask){dialogue=`<div class='bubble'><b>Which one do you mean?</b><p class='fine'>${opts.map(k=>`${esc(k.description)} · ${esc(winText(k.temporal_windows))}`).join('<br>')}</p></div>${(opts.length?opts:arr(c.candidates)).map(k=>btn('reply',k.id,`<span>${esc(k.description)}<br><small class='mono'>${esc(winText(k.temporal_windows))}</small></span>${k.id===c.intended_id?badge('Recorded reply','blue'):badge('Alternative')}`,str(k.id)===state.reply,'reply')).join('')}`;
 if(selected){const intended=selected.id===c.intended_id;dialogue+=`<div class='bubble user'>${esc(intended?c.clarification_reply:selected.description)}</div><div class='bubble final'>${answerBadge(c,intended?c.gold_answer:selected.answer)}<p class='fine'>${intended?'Annotated answer · recorded intent':'Annotated alternative · counterfactual choice'}</p></div>${btn('reset-reply','','Reset dialogue')}`;}}
 else{const chosen=opts[0];if(amb&&state.policy==='C0')dialogue+=`<div class='note warn'>Multiple plausible references. C0 guesses without asking; this illustration selects the first candidate.</div>`;const answer=chosen?.answer;dialogue+=`<div class='bubble final'>${answerBadge(c,answer)} <small>Annotated answer</small><p class='fine'>${esc(chosen?.description||'No matching candidate')} · ${correctAnswer(answer,c.gold_answer)?'Matches gold':'Does not match gold'}</p></div>`;}
 const condition=(value,label,sub)=>btn('condition',value,`${label}<small>${sub}</small>`,state.ambiguous===value,'',cases.some(x=>str(x.pair_id)===state.pair&&truth(x.is_ambiguous)===value)?'':'disabled');
 set('main-panel',`<div class='panel-title'><h3>${icon('chat')} Active clarification</h3>${badge('Annotation-based simulation','amber')}</div><div class='group'>${pairs.map(id=>btn('pair',id,esc(pairNames[id]||id),state.pair===id)).join('')}</div><div class='condition'>${condition(true,'Ambiguous Query','Under-specified')}${condition(false,'Clear Query','Specified')}</div><div class='subhead'>Clarification policy</div><div class='policies'>${[['C0','Guess'],['C1','Always Ask'],['C2','Adaptive']].map(([p,name])=>{const asks=policyAsks(c,p);return btn('policy',p,`<span>${p} ${name}</span>${badge(asks?'ASK · 1':'DIRECT · 0',asks?'amber':'green')}`,state.policy===p);}).join('')}</div><div class='dialogue'><div class='row spread'><h3>Dialogue</h3>${badge(`ask_count = ${ask?1:0}`,ask?'amber':'green')}</div><div class='bubble user'>${esc(c.question)}</div>${dialogue}<div class='fine'>${arr(c.choices).map((x,i)=>`${String.fromCharCode(65+i)}. ${esc(x)}`).join(' · ')}</div></div>${scorecard()}`);
}
function renderCandidateCards(model){const c=caseNow();if(!c)return '';return `<div class='subhead'>Annotated candidate grounding</div>${arr(c.candidates).map(k=>{const valid=winList(k.temporal_windows);const clips=model.allowed.filter(x=>valid.some(w=>overlaps(x,w)));const possible=arr(c.plausible_ids).includes(k.id);const selected=state.reply===str(k.id);return `<div class='candidate-card ${possible?'plausible':''} ${selected?'selected':''}'><div class='row spread'><strong>${esc(k.description)}</strong>${badge(possible?'Plausible':'Ruled out',possible?'amber':'')}</div><p class='mono'>${esc(winText(k.temporal_windows))}</p><div class='group'>${clips.map(x=>btn('focus',x.id,esc(fullLabel(x)),state.focus===x.id)).join('')||`<span class='fine'>This interval has no completed clip yet. The answer comes from the annotation.</span>`}</div>${selected?`<p>Annotation · ${answerBadge(c,k.answer)}</p>`:''}</div>`;}).join('')}<div class='subhead'>Overlapping completed clips</div>`;}
function traceCard(p,model){const good=truth(p.correct),hit=truth(p.target_hit);const total=finite(p.tokens)?p.tokens:finite(p.in_tok)&&finite(p.out_tok)?+p.in_tok + +p.out_tok:null;const parts=[['rewrite',p.rewrite_ms],['retrieval',p.retrieval_ms],['answer',p.answer_ms]].filter(x=>finite(x[1]));return `<article class='trace ${state.method===p.method?'active':''}'><div class='row spread'>${btn('method',p.method,esc(p.method),state.method===p.method,'trace-method')}<div class='row'>${badge(good?'PASS':'FAIL',good?'green':'rose')}${badge(hit?'Evidence Hit':'Evidence Miss',hit?'green':'amber')}</div></div><div class='status-line'>Prediction <b>${esc(p.pred||'—')}</b> · Gold <b>${esc(p.gold||'—')}</b> ${p.temporal_valid!=null?badge(truth(p.temporal_valid)?'Causal':'Invalid time',truth(p.temporal_valid)?'green':'rose'):''}</div><p class='mono'>${ms(p.latency_ms)} · ${fmt(total)} tokens${finite(p.in_tok)&&finite(p.out_tok)?` (${fmt(p.in_tok)} in / ${fmt(p.out_tok)} out)`:''}${parts.length?`<br>${parts.map(([name,value])=>`${name} ${ms(value)}`).join(' + ')}`:''}</p><p>${esc(p.reason||'No reasoning exported.')}</p><div class='group'>${arr(p.ev_ids).map(id=>{const c=model.safe(id);return c?btn('trace-focus',`${p.method}|${c.id}`,esc(fullLabel(c)),state.focus===c.id,'',`title='${esc(c.id)}'`):`<span class='badge'>${esc(str(id).split('_').pop())} · unavailable</span>`;}).join('')||`<span class='fine'>${noIdsLabel(p)}</span>`}</div></article>`;}
function countQuadrant(key){const n=G.quadrant_counts?.[key];return finite(n)?+n:data[0].questions.filter(q=>quadrant(q.rows.find(p=>p.method==='M2'))===key).length;}
function renderReplay(model){const all=db().questions,list=filteredQuestions(),q=questionNow();const names=state.ds?['M0','M1','M2_flat','M2','M2+']:['M0','M1','M2'];let html=`<div class='panel-title'><h3>${icon('film')} Benchmark QA replay</h3>${badge('Recorded traces · offline','blue')}</div><div class='group'>${names.map(m=>btn('method',m,esc(m),state.method===m)).join('')}</div>`;
 if(!state.ds)html+=`<div class='subhead'>M2 diagnostic quadrant</div><div class='group filter'>${btn('filter','all',`All (${all.length})`,state.filter==='all')}${Object.entries(quad).map(([key,[label]])=>btn('filter',key,`${esc(label)} (${countQuadrant(key)})`,state.filter===key)).join('')}</div>`;
 html+=`<div class='qgrid'>${list.map(item=>{const p=item.rows.find(x=>x.method===state.method);return btn('question',item.qid,`<span class='dot ${!p?'unknown':truth(p.correct)?'':'fail'}'></span>Q${item.n}`,item.qid===state.qid,'',`title='${esc(p?(truth(p.correct)?'PASS':'FAIL'):'No trace')}'`);}).join('')}</div>`;
 if(!q){set('main-panel',html+empty('No matching questions','No prediction records match this selection.'));return;}
 const ref=q.rows.find(p=>p.method==='M2')||q.base,p=predNow(),question=ref.question||q.rows.find(x=>x.question)?.question,choices=arr(ref.choices);const gold=str(ref.gold||p?.gold).toUpperCase(),pred=str(p?.pred).toUpperCase();
 html+=`<div class='row spread'>${badge(`${state.ds?'DAY1':ref.video_label||state.video} · Q${q.n}`,'blue')}<span class='mono fine'>t = ${tm(ref.qtime)}</span></div><h3 class='question'>${esc(question||`Recorded question ${q.n}`)}</h3>`;
 if(choices.length)html+=choices.map((text,i)=>{const letter=String.fromCharCode(65+i),isGold=gold===letter,isPred=pred===letter;return `<div class='choice ${isGold?'correct':isPred?'wrong':''}'><b>${letter}</b><span>${esc(text)}</span>${isGold?badge('Gold','green'):''}${isPred?badge(`${state.method} predicted`,isGold?'green':'rose'):''}</div>`;}).join('');else html+=`<p>${badge(`Gold: ${gold||'—'}`,'green')} ${badge(`${state.method}: ${pred||'—'}`,truth(p?.correct)?'green':'rose')}</p><p class='hint'>Question wording and choices are not included in this prediction export.</p>`;
 if(p&&!choices.some((_,i)=>String.fromCharCode(65+i)===pred)&&choices.length)html+=`<p class='fine'>${esc(state.method)} prediction: ${esc(pred||'—')}</p>`;
 if(winList(ref.target_windows).length)html+=`<div class='note warn'><b>Gold target window</b> · <span class='mono'>${esc(winText(ref.target_windows))}</span></div>`;
 if(arr(ref.rewritten_queries).length)html+=`<div class='rewrites'><h4>M2 · Qwen query rewrites</h4>${ref.rewritten_queries.map((x,i)=>`<p><span class='mono muted'>${i+1}.</span> ${esc(x)}</p>`).join('')}</div>`;
 if(!p)html+=`<div class='note warn'>No ${esc(state.method)} trace for this question.</div>`;
 html+=`<div class='subhead'>Execution traces</div>${names.map(m=>q.rows.find(x=>x.method===m)).filter(Boolean).map(p=>traceCard(p,model)).join('')}`;set('main-panel',html);
}
function empty(title,body){return `<div class='empty'>${icon('memory')}<h3>${esc(title)}</h3><p>${esc(body)}</p></div>`;}
function evidenceCard(c,model){const index=model.ranked.findIndex(x=>x.id===c.id);const title=index<0?'Inspected clip':state.mode===0?`#${index+1} ${index===0?'Top Match':'Match'}`:state.mode===1?'Window overlap':`Evidence #${index+1}`;const hi=text=>highlighted(text,model.terms);const segments=arr(c.segments),changes=arr(c.state_changes),objects=arr(c.objects);const score=model.live?.hits.find(x=>x.c.id===c.id)?.score;
 return `<article class='ev-card ${state.focus===c.id?'selected':''}' data-card='${esc(c.id)}' tabindex='-1'><div class='row spread'>${badge(title,index<0?'':index===0?'green':'blue')}<span class='ev-time'>${range(c.start,c.end)}</span></div><div class='row spread' style='margin-top:8px'><span class='ev-id' title='${esc(c.id)}'>${esc(fullLabel(c))}</span>${finite(score)?`<span class='fine mono'>BM25 ${score.toFixed(2)}</span>`:''}</div>${c.short_id?`<details><summary>Full clip ID</summary><code class='fine'>${esc(c.id)}</code></details>`:''}${c.caption?`<p>${hi(c.caption)}</p>`:!textOf(c)?`<p class='fine'>Timing metadata only. No visual or transcript text is exported for this clip.</p>`:''}${objects.length?`<div class='label'>Tracked objects</div><div class='tags'>${objects.map(x=>`<span class='tag'>${hi(x)}</span>`).join('')}</div>`:''}${changes.length?`<div class='label'>Before → After · State changes</div><ul class='changes'>${changes.map(x=>`<li><b>${hi(x.obj)}</b>: ${hi(x.before)}<span class='arrow'>→</span>${hi(x.after)}${x.frames?`<small>[${esc(x.frames)}]</small>`:''}</li>`).join('')}</ul>`:''}${segments.length?`<details><summary>1-FPS fine-grained segments (${segments.length})</summary>${segments.map(x=>`<div class='segment'><code>${esc(x.frames)}</code><span>${hi(x.text)}</span></div>`).join('')}</details>`:''}${c.transcript?`<details><summary>Transcript</summary><p class='transcript'>${hi(c.transcript)}</p></details>`:''}<div class='row spread' style='margin-top:12px'>${badge('✓ Completed before cutoff','green')}${btn('focus',c.id,'Focus clip',state.focus===c.id)}</div></article>`;
}
function noIdsLabel(p){
 if(!p)return 'No recorded trace for this selection.';
 if(p.method==='M0'||p.method==='M1'){
   return (truth(p.target_hit)?'Target hit. ':'Target missed. ')+
     'This frame-based run did not export individual frame timestamps or clip IDs.';
 }
 return 'No evidence IDs were recorded for this run.';
}
function renderEvidence(model){
 let cards=model.cards.slice(),extra='';
 const trace=state.mode===2?predNow():null;
 const noIds=trace&&!arr(trace.ev_ids).length;
 if(state.mode===0&&!cards.length&&model.live?.past.length&&!model.live.searchable.length){
   cards=model.live.corpus.slice(-3).reverse();
   if(cards.length)extra='<div class="note">Recent clips for inspection only.</div>';
 }
 const title=state.mode===1?'Candidate evidence':state.mode===2?state.method+' evidence':'Retrieved evidence';
 const n=model.ranked.length;
 const count=noIds?(truth(trace.target_hit)?'Evidence Hit':'Evidence Miss'):n+' '+(state.mode===1?'overlapping':'matched')+' clip'+(n===1?'':'s');
 const top=`<div class="panel-title"><h3>${icon('memory')} ${esc(title)}</h3>${badge(count,'blue')}</div>`;
 const missing=arr(trace?.ev_ids).filter(id=>!model.safe(id)).length;
 if(missing)extra+=`<div class="note warn">${missing} recorded evidence ID(s) could not be resolved to an eligible clip in this stream.</div>`;
 if(noIds)extra+='<div class="note">'+noIdsLabel(trace)+'</div>';
 const body=cards.length?cards.map(c=>evidenceCard(c,model)).join(''):noIds?'':empty('No eligible evidence',
   state.mode===2?'No accessible evidence clips are recorded for this trace.':state.mode===1?'No completed clip overlaps these annotated windows.':'The current query has no matching completed clip.');
 set('evidence',top+(state.mode===1?renderCandidateCards(model):'')+extra+`<div class="ev-list">${body}</div>`);
}
let currentModel=null;
function renderWorkbench(){renderNavigation();currentModel=evidenceModel();renderTimeline(currentModel);$('notice').textContent=state.notice;if(state.mode===0)renderLive(currentModel);else if(state.mode===1)renderClarify();else renderReplay(currentModel);renderEvidence(currentModel);}
function focusClip(id,scroll=true){const c=currentModel?.safe(id);if(!c)return;state.focus=c.id;renderWorkbench();if(scroll){const card=[...document.querySelectorAll('[data-card]')].find(el=>el.dataset.card===c.id);if(card){card.focus({preventScroll:true});card.scrollIntoView({behavior:'smooth',block:'nearest'});}}seekClip(c);}
function moveClock(value,focus=''){
 if(state.mode!==0)returnToSearch();
 else state.notice='';
 // Manual time changes leave the scripted example. Let the actual hits decide.
 state.lock=null;
 setTime(value);state.focus=focus;renderWorkbench();
}
function runQuery(){const input=$('query');if(!input)return;state.query=input.value.trim();state.lock=null;state.focus='';state.notice='';renderWorkbench();}
function table(headers,rows,cls=''){return `<div class='table-wrap'><table class='${cls}'><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;}
function benchmarkTable(d){
 const columns = [
  ['method','Method'],['questions','Qs'],['answer_accuracy','Accuracy'],
  ['evidence_recall','Recall@3'],['temporal_validity','Past only'],
  ['avg_retrieval_latency_ms','Search (ms)'],['avg_answer_latency_ms','Answer (ms)'],
  ['avg_end_to_end_latency_ms','Total (ms)'],['avg_query_tokens','Tokens / Q'],
  ['memory_storage_bytes','Index (bytes)'],['answer_errors','Errors']
 ].filter(([key])=>d.metrics.some(m=>m[key]!=null));
 const rates = ['answer_accuracy','evidence_recall','temporal_validity'];
 return table(columns.map(([,label])=>label),d.metrics.map(m=>{
  const cells=columns.map(([key])=>key==='method' ? `<td>${esc(m[key])}</td>`
   : `<td class='num'>${rates.includes(key)?pct(m[key]):fmt(m[key],2)}</td>`);
  return `<tr class='${m.method==='M2'?'featured':''}'>${cells.join('')}</tr>`;
 }));
}
function diagnostics(){const total=Object.keys(quad).reduce((n,k)=>n+countQuadrant(k),0);const ablations=arr(G.ablations);return `<div class='diagnostics'><div><h3>M2 · Error quadrants</h3><div class='matrix'>${Object.entries(quad).map(([key,[label,cls]])=>btn('diagnose',key,`<strong>${countQuadrant(key)}</strong><span>${esc(label)}</span><small>${total?pct(countQuadrant(key)/total):'—'} · Replay ↗</small>`,null,cls)).join('')}</div><p class='hint'>Rows: evidence hit / miss. Columns: answer correct / wrong.</p></div><div><h3>Retrieval ablations</h3>${ablations.length?table(['Retrieval variant','Recall@3','QA'],ablations.map(a=>`<tr class='${str(a.name).startsWith('Full M2')?'featured':''}'><td>${esc(a.name)}${a.note?`<small>${esc(a.note)}</small>`:''}</td><td class='num'>${pct(a.recall_at_3)}</td><td class='num'>${pct(a.accuracy)}</td></tr>`),'ablation'):empty('No ablation rows','The export contains no ablation measurements.')}</div></div>`;}
function keyframe(file,time,label,alt,kind=''){
 const blocked=kind==='blocked';
 return `<figure class='keyframe ${kind}'>
  <div class='still'><img loading='lazy' src='assets/keyframes/${file}.jpg' alt='${esc(alt)}' ${blocked?"draggable='false'":''}></div>
  <figcaption><span>${time} s</span>${blocked?icon('lock'):''}${esc(label)}</figcaption>
 </figure>`;
}
function replayStrip(rc){
 if(rc.video_label==='test_1'){
  return `<div class='filmstrip causal' role='group' aria-label='Sauce retrieval'>
   ${keyframe('test1_082s_mixer',82,'Plain dough','Gloved hands shaping plain dough')}
   ${keyframe('test1_145s_sauce',145,'Sauce','Red sauce being spooned onto dough','evidence')}
   ${keyframe('test1_150s_sauce2',150,'Clip ends','Sauce on both trays')}
   ${keyframe('test1_172s_query',172,'Recent frame','Two trays just before the question')}
   ${keyframe('test1_195s_future',195,'After query','','blocked')}
  </div>`;
 }
 return `<div class='filmstrip counting' role='group' aria-label='Wire pickups'>
  ${keyframe('count_test4_125s_cables',125,'Before pickup','Cables hanging over the edge of the table')}
  ${keyframe('count_test4_128s_wire1',127.8,'On the floor','A hand reaches for overlapping wires')}
  ${keyframe('count_test4_129s_wire2',129.4,'In hand','Several strands held together above the floor')}
 </div>`;
}

function retrievalCase(rc){
 if(!rc)return '';
 const rows=Object.entries(rc.traces_8b).map(([method,t])=>{
  const answer=rc.choices[t.predicted.charCodeAt(0)-65] || t.predicted;
  return `<tr class='${method==='M3-Focus'?'featured':''}'>
   <td>${esc(method)}</td><td>${esc(answer)}</td><td>${t.target_hit?'Yes':'No'}</td>
   <td class='num'>${t.frames_used}</td><td class='num'>${fmt(t.total_tokens)}</td>
   <td class='num'>${seconds(t.total_ms)}</td></tr>`;
 });
 return `<div class='row spread'>
   <h4>${esc(rc.question.charAt(0).toUpperCase()+rc.question.slice(1))}</h4>
   <span class='mono muted'>t = ${rc.query_time} s · Answer: ${esc(rc.answer)}</span>
  </div>
  <p>${rc.is_counting?'M3-Focus found the right three seconds but counted only two of the three wires.':'M1 and M3-Focus both covered the right interval. M1 answered “sugar”; M3-Focus answered “sauce.”'}</p>
  ${replayStrip(rc)}
  ${table(['Method (8B)','Answer','Evidence Hit','Frames','Tokens','Latency'],rows)}`;
}

function doughCase(replays){
 const pair=arr(replays).filter(r=>r.pair_id==='test_1_dough_location');
 const ambiguous=pair.find(r=>r.is_ambiguous),clear=pair.find(r=>!r.is_ambiguous);
 if(!ambiguous||!clear)return '';
 const rows=[ambiguous,clear].map(r=>{
  const trace=r['8B'];
  const answer=key=>esc(r.choices[trace[key].charCodeAt(0)-65]);
  return `<tr><td>${r.is_ambiguous?'Ambiguous':'Clear'}</td><td>${answer('guess')}</td>
   <td>${trace.guarded_ask?'Yes':'No'}</td><td>${answer('guarded_rewrite')}</td>
   <td>${trace.grounded_guarded_ask?'Yes':'No'}</td><td>${answer('grounded_guarded')}</td></tr>`;
 });
 return `<div class='row spread'>
   <h4>${esc(ambiguous.question)}</h4>
   <span class='mono muted'>t = ${ambiguous.query_time} s · Answer: ${esc(ambiguous.gold_answer)}</span>
  </div>
  <p>The user means the round piece. C2 asked again even for “${esc(clear.question)}” Checking the video first avoided that extra question.</p>
  <div class='filmstrip dough' role='group' aria-label='Two pieces of dough'>
   ${keyframe('amb_dough_long_041s','34–48','Long piece on board','Elongated dough to the right of the hands')}
   ${keyframe('amb_dough_round_084s','80–87','Round piece on table','Gloved hands rounding the dough')}
  </div>
  ${table(['Question (8B)','No follow-up','C2 asked','C2 answer','Video check: asked','Answer'],rows)}`;
}

function renderCases(T){
 const cases=['Sauce retrieval','Dough ambiguity','Wire counting'];
 const replayNav=cases.map((label,i)=>btn('replay-case',i,label,i===state.replayIdx)).join('');
 const rc=arr(T.curated_replays).find(r=>state.replayIdx===0
  ? r.video_label==='test_1' && r.num===4 : r.video_label==='test_4' && r.num===27);
 return `<h3 id="m3-replay" tabindex="-1">M3-Focus replay · Qwen3-VL-8B</h3>
  <div class='tabs' role='group' aria-label='Qwen3-VL-8B cases'>${replayNav}</div>
  <div class='trace'>${state.replayIdx===1?doughCase(T.rq2_replays):retrievalCase(rc)}</div>`;
}
function testDiagnostics(T,md,method){
 const names={guess:'Answer directly',always_append:'Always ask',ask_if_proposed:'Ask if suggested',
  guarded_rewrite:'C2 · Selective',grounded_raw:'Check video',grounded_guarded:'Check video + C2'};
 const policies=table(['Policy','Accuracy','Ambiguous (14)','Clear (14)','Asked','Extra asks','Missed ambiguity'],
  arr(md.rq2_summary).map(r=>`<tr class='${r.method==='guarded_rewrite'?'featured':''}'>
   <td>${esc(names[r.method]||r.method)}</td><td>${pct(r.accuracy)} (${r.correct}/28)</td>
   <td>${pct(r.ambiguous_accuracy)}</td><td>${pct(r.clear_accuracy)}</td><td>${r.asked}/28</td>
   <td>${pct(r.unnecessary_followup_rate)}</td><td>${pct(r.missed_ambiguity_rate)}</td></tr>`));
 const breakdown=(label,rows)=>table([label,'Qs','Accuracy','Evidence Hit'],arr(rows).map(r=>
  `<tr><td>${esc(r.bucket||r.category)}</td><td>${r.n}</td><td>${pct(r.accuracy)}</td><td>${pct(r.evidence_hit_rate)}</td></tr>`));
 const costs=Object.entries(T.breakeven.methods).map(([name,v])=>
  `<li>${esc(name)}: ${v.break_even_queries_per_hour} questions per hour of video (${v.break_even_queries_per_8min_video} per 8 minutes).</li>`).join('');
 return `<details class='full-table'>
  <summary>Additional diagnostics (Clarification Test-28, Lookback Age &amp; Break-Even Cost)</summary>
  <h3 id="clarification-test" tabindex="-1">Clarification · Test-28 · ${esc(state.testModel)}</h3>
  <p class='hint'>Extra asks are follow-ups on clear questions. Missed ambiguity means the model did not ask when it should have.</p>
  ${policies}
  <h3>Evidence age and question type · ${esc(method)}</h3>
  <div class='diagnostics'>
   ${breakdown('Evidence age',md.lookback?.[method])}
   ${breakdown('Question type',md.qtype?.[method])}
  </div>
  <h3>Indexing cost · Qwen3-VL-8B</h3>
  <p>Indexing ${T.meta.clips} clips used ${fmt(T.meta.memory_storage_bytes/1048576,2)} MB and ${fmt(T.breakeven.index_tokens_per_hour)} tokens per hour of video. Compared with M1 (${fmt(T.breakeven.m1_tokens_per_query)} tokens per question), the token savings cover that cost at:</p>
  <ul>${costs}</ul>
 </details>`;
}

function renderFrozenTest(){
 const T=window.TEST_BENCHMARK_DATA;
 if(!T?.models)return empty('No Test-150 export','Run scripts/build_final_artifacts.py to export docs/test_benchmark_data.js.');
 const mk=T.models[state.testModel]?state.testModel:'8B';
 const md=T.models[mk];
 const best=md.metrics.reduce((a,b)=>b.accuracy>a.accuracy?b:a);
 const models=[['8B','Qwen3-VL-8B'],['4B','Qwen3-VL-4B (Edge)'],
  ['30B-A3B','Qwen3-VL-30B-A3B (3B active)'],['Gemma-3-12B','Gemma-3-12B']];
 const modelBtns=models.map(([k,label])=>btn('test-model',k,label,mk===k)).join('');
 const results=table(['Method','Accuracy (95% CI)','Evidence Hit','Frames','Median Latency','Tokens / Q'],
  md.metrics.map(m=>`<tr class='${m===best?'featured':''}'>
   <td>${esc(m.method)}</td>
   <td>${pct(m.accuracy)} <small class='muted'>[${m.wilson_ci95.map(pct).join(', ')}]</small></td>
   <td>${pct(m.evidence_hit_rate)}</td><td>${fmt(m.avg_frames,1)}</td>
   <td>${seconds(m.median_latency_ms)}</td><td>${fmt(m.avg_query_tokens)}</td></tr>`));
 return `<div class='tabs models' role='group' aria-label='Test model'>${modelBtns}</div>
  ${results}
  <p class='hint'>The shaded row has the highest accuracy. Brackets show 95% confidence intervals. Evidence Hit measures how often the selected evidence overlaps the target time. Frames and tokens are averages per question.</p>
  ${renderCases(T)}
  ${testDiagnostics(T,md,best.method)}`;
}

function renderResults(){
 const labels=['Test-150 · 4 Models','Dev · 20 Qs','DAY1 · 1.14h'];
 set('result-tabs',labels.map((label,i)=>btn('result',i,label,state.result===i)).join(''));
 if(state.result===0){set('result-body',renderFrozenTest());return;}
 const d=data[state.result-1],m=d.metric('M2'),base=d.metric('M1');
 if(!m||!base){set('result-body',empty('No benchmark metrics','The selected data export lacks M1 or M2 metrics.'));return;}
 const dev=state.result===1;
 const summary=dev
  ? `On 20 development questions, M2 answered ${pct(m.answer_accuracy)} correctly, compared with ${pct(base.answer_accuracy)} for M1.`
  : `On DAY1, M2 matched M1 at ${pct(m.answer_accuracy)} accuracy, using ${Math.round(100*(1-m.avg_query_tokens/base.avg_query_tokens))}% fewer tokens and taking ${seconds(m.avg_end_to_end_latency_ms)} instead of ${seconds(base.avg_end_to_end_latency_ms)} per question on average.`;
 set('result-body',`<p class='result-summary'>${summary}</p>${benchmarkTable(d)}
  ${dev?`<details class='full-table'><summary>Dev diagnostics: errors and retrieval methods</summary>${diagnostics()}</details>`:''}`);
}
let localURL='',localSource='',previewReady=false;
const video=$('local-video');
function clearVideo(){video.pause();video.removeAttribute('src');video.load();if(localURL)URL.revokeObjectURL(localURL);localURL='';localSource='';previewReady=false;video.hidden=true;$('local-file').value='';$('remove-video').hidden=true;$('video-controls').hidden=true;$('video-status').textContent='Select a local MP4 aligned with the active timeline. No upload or network request.';}
function previewLimit(){const [lo]=bounds();return previewReady?Math.max(0,Math.min(num(video.duration),state.time-lo)):0;}
function paintVideoTime(){const lo=bounds()[0];$('video-time').textContent=`${tm(lo+num(video.currentTime))} / ${tm(lo+previewLimit())}`;$('video-scrub').value=Math.min(previewLimit(),num(video.currentTime));}
function seekLocal(t){if(!previewReady)return;const cap=previewLimit();video.pause();try{video.currentTime=clamp(num(t),0,Math.max(0,cap-.001));}catch{}paintVideoTime();}
function seekClip(c){if(c&&previewReady&&c.end<=state.time)seekLocal(c.start-bounds()[0]);}
function syncPreview(){if(!previewReady)return;const limit=previewLimit();$('video-scrub').max=limit;$('video-scrub').disabled=limit<=0;$('play-video').disabled=limit<=0;$('seek-video').disabled=limit<=0;video.hidden=limit<=0;if(video.currentTime>=limit)seekLocal(limit);paintVideoTime();}
$('local-file').addEventListener('change',e=>{const file=e.target.files?.[0];if(!file)return;clearVideo();try{localURL=URL.createObjectURL(file);localSource=`${state.ds}|${state.video}`;video.src=localURL;video.load();$('video-status').textContent=`${file.name} · ${state.video} · local only`;$('remove-video').hidden=false;}catch{$('video-status').textContent='This browser could not open the selected file.';}});
video.addEventListener('loadedmetadata',()=>{if(!localURL||video.src!==localURL||localSource!==`${state.ds}|${state.video}`)return;previewReady=true;$('video-controls').hidden=false;syncPreview();const c=currentModel?.cards[0];if(c)seekClip(c);else seekLocal(0);});
video.addEventListener('error',()=>{if(localURL){video.hidden=true;previewReady=false;$('video-controls').hidden=true;$('video-status').textContent='The selected file could not be decoded. Choose a browser-compatible MP4.';}});
video.addEventListener('timeupdate',()=>{if(!previewReady)return;if(video.currentTime>=previewLimit()){video.pause();if(video.currentTime>previewLimit())seekLocal(previewLimit());}paintVideoTime();});
video.addEventListener('play',()=>{$('play-video').textContent='Pause';});video.addEventListener('pause',()=>{$('play-video').textContent='Play';});
$('play-video').addEventListener('click',()=>{if(!previewReady)return;if(!video.paused){video.pause();return;}if(video.currentTime>=previewLimit()-.05)seekLocal(0);video.play().catch(()=>{$('video-status').textContent='Playback was unavailable for this file.';});});
$('remove-video').addEventListener('click',clearVideo);$('seek-video').addEventListener('click',()=>{const c=currentModel?.focus||currentModel?.cards[0];if(c)seekClip(c);else seekLocal(0);});$('video-scrub').addEventListener('input',e=>seekLocal(e.target.value));
window.addEventListener('pagehide',e=>{if(!e.persisted&&localURL)URL.revokeObjectURL(localURL);});
function captureDraft(){const input=$('query');if(state.mode===0&&input&&input.value.trim()!==state.query){state.query=input.value.trim();state.lock=null;}}
$('clock').addEventListener('input',e=>{captureDraft();moveClock(+e.target.value);});
document.addEventListener('submit',e=>{if(e.target.id==='search-form'){e.preventDefault();runQuery();}});
function showTip(e){const block=e.target.closest?.('[data-tip]');if(block)$('clip-status').textContent=block.dataset.tip;}
$('track').addEventListener('pointerover',showTip);$('track').addEventListener('focusin',showTip);
 $('track').addEventListener('pointerleave',()=>{$('clip-status').textContent=clockHint();});
function selectResult(e){
 const button=e.target.closest('button[data-act]');
 if(!button)return;
 const {act,v}=button.dataset;
 if(act==='result')state.result=+v;
 else if(act==='test-model')state.testModel=v;
 else if(act==='replay-case')state.replayIdx=+v;
 else return;
 renderResults();
 if(e.detail===0)e.currentTarget.querySelector(`[data-act="${act}"][aria-pressed="true"]`)?.focus({preventScroll:true});
}
$('result-tabs').addEventListener('click',selectResult);
$('result-body').addEventListener('click',selectResult);
document.addEventListener('click',e=>{
 const button=e.target.closest?.('button[data-act]');if(!button||button.disabled)return;const a=button.dataset.act,v=button.dataset.v;const keyboard=e.detail===0;
 if(['result','test-model','replay-case'].includes(a))return;
 if(a==='diagnose'){changeDataset(0);state.method='M2';state.filter=v;setMode(2);renderWorkbench();$('demo').scrollIntoView({behavior:'smooth',block:'start'});return;}
 captureDraft();
 switch(a){
 case 'ds':if(+v!==state.ds)changeDataset(+v);break;
 case 'mode':setMode(+v);break;
 case 'video':
   if(v===state.video)return;
   if(state.mode!==0)returnToSearch();
   state.notice='';state.lock=null;setVideo(v);
   state.query=presets()[0]?.q||'';
   break;
 case 'jump':{
   const [lo,hi]=bounds();
   const targets={start:lo,end:hi,prev:boundary(-1),next:boundary(1)};
   moveClock(targets[v]??state.time+num(v));
   if(keyboard)$('jumps').querySelector('[data-v="'+v+'"]:enabled')?.focus({preventScroll:true});
   return;
 }
 case 'clip':{const clip=db().byID.get(v);if(!clip||!pool().includes(clip))return;if(clip.end>state.time){moveClock(clip.end,clip.id);seekClip(clip);}else focusClip(clip.id);return;}
 case 'focus':focusClip(v);return;
 case 'trace-focus':{const cut=v.indexOf('|');state.method=v.slice(0,cut);const id=v.slice(cut+1);renderWorkbench();focusClip(id);return;}
 case 'method':
   if(state.method!==v){state.lock=null;state.notice='';}
   state.method=v;state.focus='';
   if(state.mode===2)syncQuestion(state.qid);
   break;
 case 'preset':runPreset(presets()[+v]);break;
 case 'unlock':if(state.lock){setTime(state.lock.to);state.notice="";state.focus='';}break;
 case 'pair':state.pair=v;openCase();break;
 case 'condition':state.ambiguous=v==='true';openCase();break;
 case 'policy':state.policy=v;state.reply='';state.focus='';break;
 case 'reply':{state.reply=v;const option=arr(caseNow()?.candidates).find(k=>str(k.id)===v);const windows=winList(option?.temporal_windows);state.focus=eligible().find(c=>windows.some(w=>overlaps(c,w)))?.id||'';break;}
 case 'reset-reply':state.reply='';state.focus='';break;
 case 'filter':state.filter=v;syncQuestion('');break;
 case 'question':syncQuestion(v);break;
 default:return;
 }
 renderWorkbench();
 if(keyboard){const next=[...document.querySelectorAll('button[data-act]')].find(x=>x.dataset.act===a&&x.dataset.v===v);next?.focus({preventScroll:true});}
});
const walkthrough=$('walkthrough-video');
const chapters=[...document.querySelectorAll('#walkthrough [data-seek]')];
function updateChapter(){
 const active=chapters.filter(button=>Number(button.dataset.seek)<=walkthrough.currentTime).pop();
 chapters.forEach(button=>{
  if(button===active)button.setAttribute('aria-current','true');
  else button.removeAttribute('aria-current');
 });
}
let pendingChapter=null;
function seekChapter(){
 if(pendingChapter===null||walkthrough.readyState<1)return;
 const target=pendingChapter;
 try{walkthrough.currentTime=target;}catch{return;}
 if(Math.abs(walkthrough.currentTime-target)<0.5)pendingChapter=null;
 updateChapter();
}
['loadedmetadata','loadeddata','canplay'].forEach(ev=>walkthrough.addEventListener(ev,seekChapter));
walkthrough.addEventListener('seeked',()=>{
 if(pendingChapter!==null&&Math.abs(walkthrough.currentTime-pendingChapter)<0.5)pendingChapter=null;
 updateChapter();
});
chapters.forEach(button=>button.addEventListener('click',()=>{
 pendingChapter=Number(button.dataset.seek);
 chapters.forEach(b=>b===button?b.setAttribute('aria-current','true'):b.removeAttribute('aria-current'));
 seekChapter();
 // Start loading within the click gesture, even before metadata is available.
 if(walkthrough.paused)walkthrough.play().then(seekChapter).catch(error=>{
  if(error.name!=='AbortError')walkthrough.focus({preventScroll:true});
 });
}));
walkthrough.addEventListener('timeupdate',updateChapter);
updateChapter();
defaultLive();
if(!window.GROUNDVQA_DATA||!window.EGOMEMORY_DATA||!window.DAY1_DETAILS)state.notice='A data export is missing. Check the demo files.';
renderWorkbench();renderResults();

function showResultsAnchor(hash){
 if(!['#m3-replay','#clarification-test'].includes(hash))return;
 state.result=0;
 if(hash==='#m3-replay'){state.testModel='8B';state.replayIdx=0;}
 renderResults();
 const heading=$(hash.slice(1));
 if(!heading)return;
 const details=heading.closest('details');
 if(details)details.open=true;
 heading.focus({preventScroll:true});
 heading.scrollIntoView({block:'start'});
}
document.addEventListener('click',e=>{
 const link=e.target.closest('a[href="#m3-replay"],a[href="#clarification-test"]');
 if(!link||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
 e.preventDefault();
 if(location.hash!==link.hash)history.pushState(null,'',link.hash);
 showResultsAnchor(link.hash);
});
window.addEventListener('hashchange',()=>showResultsAnchor(location.hash));
showResultsAnchor(location.hash);
})();
