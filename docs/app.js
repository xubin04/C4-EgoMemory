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
const pct = n => finite(n) ? `${fmt(Number(n)*100,1)}%` : '—';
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
const data=[normalize(G,false),normalize(E,true)];
const cases=arr(G.ambiguity_cases).filter(c=>c&&c.pair_id!=null);
const pairs=uniq(cases.map(c=>str(c.pair_id)));
const state={ds:0,mode:0,video:data[0].videos[0]?.label||'',time:0,method:'M2',query:'What did I put in the suitcase?',focus:'',lock:null,pair:pairs[0]||'',ambiguous:true,policy:'C2',reply:'',filter:'all',qid:'',result:0,testModel:'8B',replayIdx:0,notice:''};
const db=()=>data[state.ds];
const tm=t=>clockText(t,!!state.ds);
const range=(a,b)=>`${tm(a)}–${tm(b)}`;
const activeVideo=()=>db().videos.find(v=>v.label===state.video)||db().videos[0]||{};
const clipsFor=(d,label)=>{ const v=d.videos.find(x=>x.label===label);return d.ego?d.clips:d.clips.filter(c=>c.video_label===label||(v?.video_id&&c.video_id===v.video_id)); };
const pool=()=>clipsFor(db(),state.video);
function bounds(){const clips=pool(),v=activeVideo();const lo=state.ds?(clips[0]?.start??0):0;const end=clips.reduce((m,c)=>Math.max(m,c.end),lo);const hi=state.ds?end:Math.max(end,num(v.duration));return [lo,Math.max(lo,hi)];}
const eligible = () => pool().filter(c=>c.end<=state.time);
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
function defaultLive(){state.mode=0;state.method='M2';state.notice='';state.focus='';state.lock=null;state.video=db().videos[0]?.label||'';state.query=state.ds?'Who used the screwdriver?':'What did I put in the suitcase?';const [lo,hi]=bounds();setTime(state.ds?hi:Math.min(hi,Math.max(lo,150)));}
function changeDataset(index){if(index!==state.ds)clearVideo();state.ds=index;state.filter='all';state.qid='';state.reply='';defaultLive();}
function openCase(){const c=caseNow();if(!c)return;state.ambiguous=truth(c.is_ambiguous);state.reply='';state.lock=null;state.focus='';state.notice='';setVideo(c.video_label,c.query_time);}
function quadrant(p){if(!p)return '';return p.quadrant||(truth(p.target_hit)?(truth(p.correct)?'retrieved_and_correct':'retrieved_but_wrong'):(truth(p.correct)?'missed_but_correct':'missed_and_wrong'));}
const filteredQuestions = () => db().questions.filter(q=>state.ds||state.filter==='all'||quadrant(q.rows.find(p=>p.method==='M2'))===state.filter);
function syncQuestion(id){const list=filteredQuestions();const q=list.find(x=>x.qid===id)||list[0];state.qid=q?.qid||'';state.focus='';state.lock=null;state.notice='';if(!q)return;const p=q.rows.find(p=>p.method===state.method)||q.base;if(!state.ds){const v=db().videos.find(v=>v.video_id===p.video_id);setVideo(p.video_label||v?.label,p.qtime);}else setVideo('DAY1',p.qtime);}
function setMode(mode){state.notice='';state.focus='';state.lock=null;if(mode===1&&state.ds){changeDataset(0);}state.mode=mode;if(mode===1){openCase();}else if(mode===2){if(!state.ds&&!['M0','M1','M2'].includes(state.method))state.method='M2';syncQuestion(state.qid);}else{if(state.method==='M2_flat')state.method='M2';if(!state.query)state.query=state.ds?'Who used the screwdriver?':'What did I put in the suitcase?';}}
const stop=new Set('a an the and or but in at on to of from for by with about into out up down off over under near through where when what which who whom whose how why was were is are am be been being do does did have has had can could would should may might will shall i me my mine we our you your he she it its they them this that these those there here then earlier later first last after before during please tell show find give color'.split(' '));
const tokens = text => (str(text).toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]).filter(w=>!stop.has(w)&&w.length>1);
const textOf = c => [c.caption,c.transcript,...arr(c.objects),...arr(c.segments).map(s=>s?.text)].filter(Boolean).join(' ');
function highlighted(text,terms){const words=new Set(terms);return str(text).split(/([\p{L}\p{N}]+)/gu).map(x=>words.has(x.toLowerCase())?`<mark>${esc(x)}</mark>`:esc(x)).join('');}
function bm25(clips,terms){
 if(!clips.length||!terms.length)return [];
 const docs=clips.map(c=>{const words=tokens(textOf(c));const counts=new Map();words.forEach(w=>counts.set(w,(counts.get(w)||0)+1));return {c,counts,length:words.length};});
 const avg=docs.reduce((n,d)=>n+d.length,0)/docs.length||1;
 const idf=new Map(terms.map(w=>{const df=docs.filter(d=>d.counts.has(w)).length;return [w,Math.log(1+(docs.length-df+.5)/(df+.5))];}));
 return docs.map(d=>{let score=0;for(const w of terms){const f=d.counts.get(w)||0;if(f)score+=idf.get(w)*f*2.2/(f+1.2*(.25+.75*d.length/avg));}return {c:d.c,score};}).filter(x=>x.score>0).sort((a,b)=>b.score-a.score||b.c.end-a.c.end).slice(0,3);
}
function liveSearch(){
 // Build the corpus only after applying the causal gate. No future text enters BM25 statistics.
 const past=eligible(),terms=uniq(tokens(state.query));let corpus=past;
 if(state.method==='M0')corpus=past.slice(-1);
 if(state.method==='M1'&&past.length){const lo=past[0].start,hi=past[past.length-1].end;const samples=Array.from({length:64},(_,i)=>lo+(hi-lo)*(i+.5)/64);corpus=past.filter(c=>samples.some(t=>t>=c.start&&t<c.end));}
 if(state.method==='M2+')corpus=past.filter(c=>arr(c.state_changes).length>0);
 const searchable=corpus.filter(c=>textOf(c).trim());const hits=bm25(searchable,terms);
 return {past,corpus,searchable,terms,hits};
}
function evidenceModel(){
 const allowed=eligible();const allowedKeys=new Set(allowed.map(c=>c.id));const safe=id=>{const c=db().byID.get(str(id));return c&&allowedKeys.has(c.id)?c:null;};let cards=[],windows=[],terms=[],live=null;
 if(state.mode===0){live=liveSearch();cards=live.hits.map(x=>x.c);terms=live.terms;}
 if(state.mode===1){const c=caseNow();if(c){windows=arr(c.candidates).flatMap(k=>winList(k.temporal_windows).map(w=>({w,kind:k.id===c.intended_id&&state.reply?'intended':'candidate'})));cards=allowed.filter(clip=>windows.some(x=>overlaps(clip,x.w)));terms=uniq(tokens(c.question));}}
 if(state.mode===2){const q=questionNow(),p=predNow();const ref=q?.rows.find(x=>x.method==='M2')||q?.base;windows=winList(ref?.target_windows).map(w=>({w,kind:''}));cards=arr(p?.ev_ids).map(safe).filter(Boolean);terms=uniq(tokens(ref?.question));}
 cards=uniq(cards);const ranked=cards.slice();const focus=safe(state.focus);if(focus){cards=[focus,...cards.filter(c=>c.id!==focus.id)];}else state.focus='';
 return {cards,ranked,focus,windows,terms,live,allowed,safe};
}
function renderNavigation(){
 const g=data[0],e=data[1];const count=(d)=>d.metric('M2')?.questions??d.questions.length;
 set('datasets',btn('ds',0,`<span>GroundVQA / Ego4D Dev</span><small>Primary · ${g.clips.length} 1-FPS clips · ${esc(count(g))} Qs · ${cases.length} cases / ${pairs.length} pairs</small>`,!state.ds)+btn('ds',1,`<span>EgoLife DAY1 Stream</span><small>1.14h · ${e.clips.length} clips · ${esc(count(e))} pilot Qs</small>`,!!state.ds));
 set('modes',['1. Causal Memory Retrieval','2. Active Clarification (C0 / C1 / C2)','3. Benchmark QA Replay & Diagnostics'].map((name,i)=>btn('mode',i,esc(name),state.mode===i,'',i===1&&state.ds?`title='Open paired GroundVQA cases'`:'')).join(''));
}
function renderTimeline(model){
 const [lo,hi]=bounds(),span=hi-lo||1,clips=pool();const pos=t=>clamp((t-lo)/span*100,0,100);const x=pos(state.time);const selected=new Set(model.ranked.map(c=>c.id));
 const videoHTML=state.ds?badge(`DAY1 · ${range(lo,hi)}`,'blue'):db().videos.map(v=>{const end=clipsFor(db(),v.label).reduce((m,c)=>Math.max(m,c.end),num(v.duration));return btn('video',v.label,`${esc(v.label)} · ${clockText(end,false,true)}`,v.label===state.video);}).join('');
 set('videos',videoHTML||badge('No video metadata','amber'));
 set('clock-label',`${icon('clock')}<span>Query time</span><strong class='clock'>${tm(state.time)}</strong>${badge(`${model.allowed.length} / ${clips.length} eligible`,'green')}`);
 set('track',clips.map(c=>{const locked=c.end>state.time;const title=clipTitle(c)+(locked?' · Locked future':' · Eligible');const cls=`block${locked?' locked':selected.has(c.id)?' retrieved':''}${state.focus===c.id?' focused':''}`;return btn('clip',c.id,'',null,cls,`style='left:${pos(c.start)}%;width:${Math.max(0,pos(c.end)-pos(c.start))}%' title='${esc(title)}' aria-label='${esc(title)}' data-tip='${esc(title)}'`);}).join(''));
 $('wall').style.left=`${x}%`;$('wall-tag').textContent=`CAUSAL WALL · t ≤ ${tm(state.time)}`;
 $('wall-tag').style.left=`clamp(0px,calc(${x}% - 92px),max(0px,100% - 190px))`;
 set('windows',model.windows.map(({w,kind})=>{const left=pos(w[0]),right=pos(w[1]);return right>left?`<span class='window ${kind}' style='left:${left}%;width:${right-left}%' title='${esc(range(...w))}'></span>`:'';}).join(''));
 const slider=$('clock');slider.min=lo;slider.max=hi>lo?hi:lo+1;slider.value=state.time;slider.disabled=hi<=lo;slider.setAttribute('aria-valuetext',tm(state.time));
 set('ticks',[0,.25,.5,.75,1].map(f=>`<span>${tm(lo+span*f)}</span>`).join(''));
 set('jumps',btn('jump','start','Start')+btn('jump','-30','−30s')+btn('jump','30','+30s')+btn('jump','end','End'));
 $('clip-status').textContent=state.mode===0?`${clips.length-model.allowed.length} locked future · clip.end ≤ query time`:`${state.mode===1?'Paired annotation':'Recorded query'} · Moving the clock opens live retrieval.`;
 syncPreview();
}
function strategyHint(){const metric=db().metric(state.method);const description={M0:'Latest completed clip only.',M1:'Local approximation: text from clips intersecting 64 uniformly spaced past samples.',M2:'BM25 over all eligible caption, speech, object and segment text.','M2+':'Event-focused proxy: BM25 over completed clips with annotated state changes.'}[state.method]||'';return `<p class='hint'>${esc(description)}<br>${metric?`Recorded ${esc(state.method)} mean: <b>${seconds(metric.avg_end_to_end_latency_ms)}</b> · <b>${fmt(metric.avg_query_tokens,1)} tokens</b>.`:'No measured cost for this strategy on this split.'}</p>`;}
function presets(){if(state.ds)return [{q:'Who used the screwdriver?'},{q:'Who wrote on the whiteboard?'},{q:'Who worked on the hard drive?'},{q:'Who brought the puzzle?',label:'Who brought the puzzle? (Locked @ 11:35)',lock:true}];const known=[{q:'What did I put in the suitcase?',video:'dev_1'},{q:'Where was my file?',video:'dev_1'}];const source=data[0].questions.filter(q=>q.base.video_label===state.video&&q.base.question).slice(0,2).map(q=>({q:q.base.question,video:q.base.video_label}));return [...known,...source.filter(x=>!known.some(y=>y.q.toLowerCase()===x.q.toLowerCase())),{q:'What color was the yellow file?',video:'dev_1',lock:true}];}
function runPreset(p){if(!p)return;state.notice='';state.focus='';state.lock=null;state.query=p.q;state.method='M2';if(p.video)setVideo(p.video);const [lo,hi]=bounds();if(p.lock){const t=state.ds?11*3600+35*60:lo;setTime(t);const unlock=state.ds?11*3600+48*60:150;state.lock={from:state.time,to:clamp(unlock,lo,hi)};}else if(state.ds)setTime(hi);else setTime(hi);}
function renderLive(model){const {past,corpus,searchable,terms,hits}=model.live;const m=state.method;const locked=state.lock&&state.time<state.lock.to;let reply='';
 if(locked){reply=`${badge('Causal lock active','rose')}<p>Only observations completed by <b class='mono'>${tm(state.time)}</b> can support this query. Later observations are excluded.</p>${hits.length?`<p class='fine'>${hits.length} earlier lexical match${hits.length===1?'':'es'} exist; they do not establish a later event.</p>`:''}${btn('unlock','',`⏩ Advance clock to unlock future evidence`,null,'unlock')}<p class='fine'>Advance to ${tm(state.lock.to)} · the same query will run again.</p>`;}
 else if(!past.length)reply=`${badge('No completed observations','rose')}<p>The causal wall excludes every clip at this time.</p>`;
 else if(!corpus.length)reply=`${badge('No eligible events','amber')}<p>No completed clips meet this strategy's selection rule.</p>`;
 else if(!searchable.length)reply=`${badge('Metadata-only memory','amber')}<p>${corpus.length} completed clips are available to inspect, but no searchable clip text is exported for this selection. A lexical answer cannot be established.</p>${state.ds?btn('mode',2,'Open recorded QA replay →'):''}`;
 else if(!terms.length)reply=`${badge('No content keywords','amber')}<p>Enter an object, action or other content word.</p>`;
 else if(!hits.length)reply=`${badge('No grounded match','amber')}<p>No eligible clip text matches the query keywords. The system abstains.</p>`;
 else {const top=hits[0].c;const excerpts=[...arr(top.segments).map(s=>s?.text),top.caption,top.transcript,...arr(top.objects)].filter(Boolean);const excerpt=excerpts.sort((a,b)=>tokens(b).filter(w=>terms.includes(w)).length-tokens(a).filter(w=>terms.includes(w)).length)[0];reply=`${badge('Grounded retrieval','green')} ${badge(`${hits.length} matching clips`,'blue')}<p class='answer-quote'>${highlighted(excerpt,terms)}</p><p class='fine'>Extractive evidence · ${esc(clipTitle(top))}</p>`;}
 if(state.lock&&!locked)reply=`<div class='note good'>Clock advanced to ${tm(state.time)}. ${past.filter(c=>c.end>state.lock.from).length} additional completed clips are now eligible.</div>`+reply;
 const p=presets();set('main-panel',`<div class='panel-title'><h3>${icon('search')} Query memory</h3>${badge('Local lexical search','blue')}</div><div class='group'>${['M0','M1','M2','M2+'].map(x=>btn('method',x,esc(methods[x]),m===x)).join('')}</div>${strategyHint()}<form class='search' id='search-form'><input id='query' type='search' maxlength='600' autocomplete='off' aria-label='Memory query' value='${esc(state.query)}' placeholder='Ask about an object or event…'><button class='primary' type='submit'>${icon('search')} Search</button></form><div class='presets'>${p.map((x,i)=>btn('preset',i,x.lock?`${icon('lock')} Causal Lock Demo${state.ds?` · ${esc(x.label)}`:''}`:esc(x.label||x.q),null,x.lock?'lock-chip':'')).join('')}</div><div class='response'><div class='row spread'><h3>Evidence response</h3><span class='fine mono'>${tm(state.time)}</span></div><div class='hint'>${esc(state.query)}</div>${reply}<div class='note'>Local retrieval is an extractive demonstration. Recorded model answers and costs are available in QA Replay.</div></div>`);
}
function policyAsks(c,p){return p==='C1'||(p==='C2'&&truth(c.is_ambiguous));}
function plausible(c){const ids=arr(c?.plausible_ids);return arr(c?.candidates).filter(k=>ids.includes(k.id));}
function correctAnswer(a,b){return a!=null&&b!=null&&str(a).trim().toLowerCase()===str(b).trim().toLowerCase();}
function scorePolicy(policy){let asks=0,unnecessary=0,correct=0,ambRisk=0,ambN=0,clearN=0;for(const c of cases){const ask=policyAsks(c,policy),amb=truth(c.is_ambiguous),opts=plausible(c);const reference=arr(c.candidates).find(k=>k.id===c.intended_id);let chance=0;if(ask){asks++;if(!amb)unnecessary++;chance=correctAnswer(reference?.answer,c.gold_answer)?1:0;}else if(opts.length)chance=opts.filter(k=>correctAnswer(k.answer,c.gold_answer)).length/opts.length;correct+=chance;if(amb){ambRisk+=1-chance;ambN++;}else clearN++;}return {accuracy:cases.length?correct/cases.length:null,asks:cases.length?asks/cases.length:null,unnecessary,clearN,risk:ambN?ambRisk/ambN:null};}
function scorecard(){const policies=['C0','C1','C2'];const scores=policies.map(scorePolicy);return `<div class='score'><h4 class='subhead'>${cases.length}-case paired dev scorecard</h4><div class='table-wrap'><table><thead><tr><th>Policy</th><th>Accuracy</th><th>Asks / Q</th><th>Extra asks</th></tr></thead><tbody>${policies.map((p,i)=>{const s=scores[i];return `<tr><td>${p}</td><td>${pct(s.accuracy)}</td><td>${s.asks==null?'—':s.asks.toFixed(2)}</td><td>${s.unnecessary} / ${s.clearN}</td></tr>`;}).join('')}</tbody></table></div><p class='fine'>C0: ${pct(scores[0].risk)} expected error on ambiguous queries under uniform guessing. C1: ${pct(scores[1].clearN?scores[1].unnecessary/scores[1].clearN:null)} unnecessary asks on clear queries.</p><p class='fine'>Simulation uses annotated candidate answers and intended replies. C0 is an expectation, not a measured VLM result.</p></div>`;}
function answerBadge(c,answer){const i=arr(c.choices).findIndex(x=>correctAnswer(x,answer));return `${i>=0?badge(String.fromCharCode(65+i),'green'):''} <strong>${esc(answer??'No answer annotation')}</strong>`;}
function renderClarify(){const c=caseNow();if(!c){set('main-panel',empty('No paired cases','The GroundVQA ambiguity_cases export is unavailable.'));return;}
 const opts=plausible(c),ask=policyAsks(c,state.policy);const selected=arr(c.candidates).find(k=>str(k.id)===state.reply);const amb=truth(c.is_ambiguous);let dialogue='';
 if(ask){dialogue=`<div class='bubble'><b>Which one do you mean?</b><p class='fine'>${opts.map(k=>`${esc(k.description)} · ${esc(winText(k.temporal_windows))}`).join('<br>')}</p></div>${(opts.length?opts:arr(c.candidates)).map(k=>btn('reply',k.id,`<span>${esc(k.description)}<br><small class='mono'>${esc(winText(k.temporal_windows))}</small></span>${k.id===c.intended_id?badge('Recorded reply','blue'):badge('Alternative')}`,str(k.id)===state.reply,'reply')).join('')}`;
 if(selected){const intended=selected.id===c.intended_id;dialogue+=`<div class='bubble user'>${esc(intended?c.clarification_reply:selected.description)}</div><div class='bubble final'>${answerBadge(c,intended?c.gold_answer:selected.answer)}<p class='fine'>${intended?'Grounded final answer · recorded intent':'Counterfactual choice · not the recorded intent'}</p></div>${btn('reset-reply','','Reset dialogue')}`;}}
 else{const chosen=opts[0];if(amb&&state.policy==='C0')dialogue+=`<div class='note warn'>Multiple plausible references. C0 guesses without asking; this illustration selects the first candidate.</div>`;const answer=chosen?.answer;dialogue+=`<div class='bubble final'>${answerBadge(c,answer)}<p class='fine'>${esc(chosen?.description||'No matching candidate')} · ${correctAnswer(answer,c.gold_answer)?'Matches gold':'Does not match gold'}</p></div>`;}
 const condition=(value,label,sub)=>btn('condition',value,`${label}<small>${sub}</small>`,state.ambiguous===value,'',cases.some(x=>str(x.pair_id)===state.pair&&truth(x.is_ambiguous)===value)?'':'disabled');
 set('main-panel',`<div class='panel-title'><h3>${icon('chat')} Active clarification</h3>${badge(`${pairs.length} paired references`,'amber')}</div><div class='group'>${pairs.map(id=>btn('pair',id,esc(pairNames[id]||id),state.pair===id)).join('')}</div><div class='condition'>${condition(true,'Ambiguous Query','Under-specified')}${condition(false,'Clear Query','Specified')}</div><div class='subhead'>Clarification policy</div><div class='policies'>${[['C0','Guess'],['C1','Always Ask'],['C2','Adaptive']].map(([p,name])=>{const asks=policyAsks(c,p);return btn('policy',p,`<span>${p} ${name}</span>${badge(asks?'ASK · 1':'DIRECT · 0',asks?'amber':'green')}`,state.policy===p);}).join('')}</div><div class='dialogue'><div class='row spread'><h3>Dialogue</h3>${badge(`ask_count = ${ask?1:0}`,ask?'amber':'green')}</div><div class='bubble user'>${esc(c.question)}</div>${dialogue}<div class='fine'>${arr(c.choices).map((x,i)=>`${String.fromCharCode(65+i)}. ${esc(x)}`).join(' · ')}</div></div>${scorecard()}`);
}
function renderCandidateCards(model){const c=caseNow();if(!c)return '';return `<div class='subhead'>Annotated candidate grounding</div>${arr(c.candidates).map(k=>{const valid=winList(k.temporal_windows);const clips=model.allowed.filter(x=>valid.some(w=>overlaps(x,w)));const possible=arr(c.plausible_ids).includes(k.id);const selected=state.reply===str(k.id);return `<div class='candidate-card ${possible?'plausible':''} ${selected?'selected':''}'><div class='row spread'><strong>${esc(k.description)}</strong>${badge(possible?'Plausible':'Ruled out',possible?'amber':'')}</div><p class='mono'>${esc(winText(k.temporal_windows))}</p><div class='group'>${clips.map(x=>btn('focus',x.id,esc(fullLabel(x)),state.focus===x.id)).join('')||`<span class='fine'>No completed overlapping memory clip.</span>`}</div>${selected?`<p>${answerBadge(c,k.answer)}</p>`:''}</div>`;}).join('')}<div class='subhead'>Overlapping completed clips</div>`;}
function traceCard(p,model){const good=truth(p.correct),hit=truth(p.target_hit);const total=finite(p.tokens)?p.tokens:finite(p.in_tok)&&finite(p.out_tok)?+p.in_tok + +p.out_tok:null;const parts=[['rewrite',p.rewrite_ms],['retrieval',p.retrieval_ms],['answer',p.answer_ms]].filter(x=>finite(x[1]));return `<article class='trace ${state.method===p.method?'active':''}'><div class='row spread'>${btn('method',p.method,esc(p.method),state.method===p.method,'trace-method')}<div class='row'>${badge(good?'PASS':'FAIL',good?'green':'rose')}${badge(hit?'Retrieval Hit':'Retrieval Miss',hit?'green':'amber')}</div></div><div class='status-line'>Prediction <b>${esc(p.pred||'—')}</b> · Gold <b>${esc(p.gold||'—')}</b> ${p.temporal_valid!=null?badge(truth(p.temporal_valid)?'Causal':'Invalid time',truth(p.temporal_valid)?'green':'rose'):''}</div><p class='mono'>${ms(p.latency_ms)} · ${fmt(total)} tokens${finite(p.in_tok)&&finite(p.out_tok)?` (${fmt(p.in_tok)} in / ${fmt(p.out_tok)} out)`:''}${parts.length?`<br>${parts.map(([name,value])=>`${name} ${ms(value)}`).join(' + ')}`:''}</p><p>${esc(p.reason||'No reasoning exported.')}</p><div class='group'>${arr(p.ev_ids).map(id=>{const c=model.safe(id);return c?btn('trace-focus',`${p.method}|${c.id}`,esc(fullLabel(c)),state.focus===c.id,'',`title='${esc(c.id)}'`):`<span class='badge'>${esc(str(id).split('_').pop())} · unavailable</span>`;}).join('')||`<span class='fine'>No evidence IDs recorded.</span>`}</div></article>`;}
function countQuadrant(key){const n=G.quadrant_counts?.[key];return finite(n)?+n:data[0].questions.filter(q=>quadrant(q.rows.find(p=>p.method==='M2'))===key).length;}
function renderReplay(model){const all=db().questions,list=filteredQuestions(),q=questionNow();const names=state.ds?['M0','M1','M2_flat','M2','M2+']:['M0','M1','M2'];let html=`<div class='panel-title'><h3>${icon('film')} Benchmark QA replay</h3>${badge('Recorded traces','blue')}</div><div class='group'>${names.map(m=>btn('method',m,esc(m),state.method===m)).join('')}</div>`;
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
function renderEvidence(model){let cards=model.cards.slice();let extra='';if(state.mode===0&&!cards.length&&model.live?.past.length&&!model.live.searchable.length){cards=model.live.corpus.slice(-3).reverse();extra=`<div class='note'>Recent completed clips for inspection, not ranked retrieval matches.</div>`;}const title=state.mode===1?'Candidate evidence':state.mode===2?`${state.method} evidence`:'Retrieved evidence';const top=`<div class='panel-title'><h3>${icon('memory')} ${esc(title)}</h3>${badge(`${model.ranked.length} grounded clips`,'blue')}</div>`;
 const missing=state.mode===2?arr(predNow()?.ev_ids).filter(id=>!model.safe(id)).length:0;if(missing)extra+=`<div class='note warn'>${missing} recorded evidence ID(s) could not be resolved to an eligible clip in this stream.</div>`;
 set('evidence',top+(state.mode===1?renderCandidateCards(model):'')+extra+`<div class='ev-list'>${cards.length?cards.map(c=>evidenceCard(c,model)).join(''):empty('No eligible evidence',state.mode===2?'No accessible evidence clips are recorded for this trace.':state.mode===1?'No completed clip overlaps these annotated windows.':'The current query has no matching completed clip.')}</div>`);
}
let currentModel=null;
function renderWorkbench(){renderNavigation();currentModel=evidenceModel();renderTimeline(currentModel);$('notice').textContent=state.notice;if(state.mode===0)renderLive(currentModel);else if(state.mode===1)renderClarify();else renderReplay(currentModel);renderEvidence(currentModel);}
function focusClip(id,scroll=true){const c=currentModel?.safe(id);if(!c)return;state.focus=c.id;renderWorkbench();if(scroll){const card=[...document.querySelectorAll('[data-card]')].find(el=>el.dataset.card===c.id);if(card){card.focus({preventScroll:true});card.scrollIntoView({behavior:'smooth',block:'nearest'});}}seekClip(c);}
function moveClock(value,focus=''){if(state.mode!==0){state.mode=0;state.method='M2';state.lock=null;state.notice='Live retrieval · recorded query time released.';}else state.notice='';setTime(value);state.focus=focus;renderWorkbench();}
function runQuery(){const input=$('query');if(!input)return;state.query=input.value.trim();state.lock=null;state.focus='';state.notice='';renderWorkbench();}
function table(headers,rows,cls=''){return `<div class='table-wrap'><table class='${cls}'><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;}
function chart(d,key,title,rate=false){const metrics=d.metrics;const max=rate?1:Math.max(1,...metrics.map(m=>num(m[key])));const format=x=>rate?pct(x):key==='avg_end_to_end_latency_ms'?seconds(x):fmt(x,1);return `<article class='chart'><h3>${esc(title)}</h3><p class='fine'>${rate?'Higher is better · 0–100%':'Lower is better · zero-based scale'}</p>${metrics.map(m=>{const value=m[key],width=clamp(num(value)/max*100,0,100);const cls=m.method==='M2'?'main':m.method==='M1'?'baseline':m.method==='M2+'?'extra':'';return `<div class='bar-row ${cls}' tabindex='0' data-series='${esc(m.method)}' title='${esc(m.method)} · ${esc(title)}: ${esc(format(value))}'><span>${esc(m.method)}</span><div class='bar-bg'><div class='bar' style='width:${width}%'></div></div><span class='bar-value'>${esc(format(value))}</span></div>`;}).join('')}</article>`;}
function benchmarkTable(d){const columns=[['method','Method'],['questions','Qs'],['answer_accuracy','Accuracy'],['evidence_recall','Recall@3'],['temporal_validity','Temporal validity'],['avg_retrieval_latency_ms','Retrieval ms'],['avg_answer_latency_ms','Answer ms'],['avg_end_to_end_latency_ms','End-to-end ms'],['avg_query_tokens','Tokens / Q'],['memory_storage_bytes','Memory bytes'],['answer_errors','Answer errors']].filter(([key])=>d.metrics.some(m=>m[key]!=null));return table(columns.map(x=>x[1]),d.metrics.map(m=>`<tr class='${m.method==='M2'?'featured':''}'>${columns.map(([key])=>`<td class='num'>${key==='method'?esc(m[key]):['answer_accuracy','evidence_recall','temporal_validity'].includes(key)?pct(m[key]):fmt(m[key],2)}</td>`).join('')}</tr>`));}
function diagnostics(){const total=Object.keys(quad).reduce((n,k)=>n+countQuadrant(k),0);const ablations=arr(G.ablations);return `<div class='diagnostics'><div><h3>M2 · Error quadrants</h3><div class='matrix'>${Object.entries(quad).map(([key,[label,cls]])=>btn('diagnose',key,`<strong>${countQuadrant(key)}</strong><span>${esc(label)}</span><small>${total?pct(countQuadrant(key)/total):'—'} · Replay ↗</small>`,null,cls)).join('')}</div><p class='hint'>Rows: evidence hit / miss. Columns: answer correct / wrong.</p></div><div><h3>Retrieval ablations</h3>${ablations.length?table(['Retrieval variant','Recall@3','QA'],ablations.map(a=>`<tr class='${str(a.name).startsWith('Full M2')?'featured':''}'><td>${esc(a.name)}${a.note?`<small>${esc(a.note)}</small>`:''}</td><td class='num'>${pct(a.recall_at_3)}</td><td class='num'>${pct(a.accuracy)}</td></tr>`),'ablation'):empty('No ablation rows','The export contains no ablation measurements.')}</div></div>`;}
function keyframe(file,time,label,alt,kind=''){
 const blocked=kind==='blocked';
 return `<figure class='keyframe ${kind}'>
  <div class='still'><img loading='lazy' src='assets/keyframes/${file}.jpg' alt='${esc(alt)}' ${blocked?"draggable='false'":''}></div>
  <figcaption><span>${time} s</span>${blocked?icon('lock'):''}${esc(label)}</figcaption>
 </figure>`;
}
function replayStrip(rc){
 if(rc.video_label==='test_1' && rc.num===4){
  return `<p class='fine'>${esc(rc.note)}</p>
  <div class='filmstrip causal' role='group' aria-label='Causal evidence at ${rc.query_time} seconds'>
   ${keyframe('test1_082s_mixer',82,'Mixer (distractor)','Gloved hands shaping plain dough')}
   ${keyframe('test1_145s_sauce',145,'Sauce (clip_0005)','Red sauce being spooned onto dough','evidence')}
   ${keyframe('test1_150s_sauce2',150,'Clip end','Sauce on both trays at the end of the indexed clip')}
   ${keyframe('test1_172s_query',172,'Active prefix','Two trays just before the question')}
   ${keyframe('test1_195s_future',195,'Future blocked','','blocked')}
  </div>`;
 }
 if(rc.video_label==='test_4' && rc.num===27){
  return `<p class='fine'>M3-Focus hit 100% of the counting intervals, but separate pickups can fall between frames. Here 8B counted <b>2 wires</b> instead of <b>3</b>.</p>
  <div class='filmstrip counting' role='group' aria-label='Wire pickups'>
   ${keyframe('count_test4_125s_cables',125,'Before pickup','Cables hanging over the edge of the table')}
   ${keyframe('count_test4_128s_wire1',127.8,'On the floor','A hand reaches for overlapping wires')}
   ${keyframe('count_test4_129s_wire2',129.4,'In hand','Several strands held together above the floor')}
  </div>`;
 }
 return '';
}
function pairSpotlight(replays){
 const pair=arr(replays).filter(r=>r.pair_id==='test_1_dough_location');
 const ambiguous=pair.find(r=>r.is_ambiguous),clear=pair.find(r=>!r.is_ambiguous);
 if(!ambiguous||!clear)return '';
 return `<section class='spotlight'>
  <div class='row spread'><h4>Visual Pair Spotlight</h4><span class='mono fine'>test_1 · ${ambiguous.query_time} s</span></div>
  <div class='pair-comparison'>
   <div class='filmstrip'>
    ${keyframe('amb_dough_long_041s','34–48','Long piece on board','Elongated dough to the right of the hands')}
    ${keyframe('amb_dough_round_084s','80–87','Round piece on counter','Gloved hands rounding the dough')}
   </div>
   <div class='pair-prompts'>
    <p><b>Ambiguous</b> “${esc(ambiguous.question)}”<br><strong>8B C2 asks: “Which piece?”</strong></p>
    <p><b>Clear</b> “${esc(clear.question)}”<br><strong>4B C2: 0 extra asks</strong> <span>· Lexical guard</span></p>
   </div>
  </div>
 </section>`;
}
function renderFrozenTest(){
 const T=window.TEST_BENCHMARK_DATA;
 if(!T||!T.models)return empty('No Test-150 export','Run scripts/build_final_artifacts.py to export docs/test_benchmark_data.js.');
 const mk=T.models[state.testModel]?state.testModel:'8B';
 const md=T.models[mk];
 const metrics=arr(md.metrics).map(m=>({...m,answer_accuracy:m.accuracy,evidence_recall:m.evidence_hit_rate,avg_end_to_end_latency_ms:m.median_latency_ms}));
 const best=metrics.reduce((a,b)=>num(b.answer_accuracy)>num(a.answer_accuracy)?b:a,metrics[0]);
 const m1=metrics.find(x=>x.method==='M1')||metrics[0];
 const speed=best&&num(best.median_latency_ms)>0?num(m1.median_latency_ms)/num(best.median_latency_ms):null;
 const tokRatio=best&&num(best.avg_query_tokens)>0?num(m1.avg_query_tokens)/num(best.avg_query_tokens):null;
 const barChart=(key,title,rate=false)=>{
  const max=rate?1:Math.max(1,...metrics.map(m=>num(m[key])));
  const fmtVal=x=>rate?pct(x):key==='median_latency_ms'?seconds(x):fmt(x,1);
  return `<article class='chart'><h3>${esc(title)}</h3><p class='fine'>${rate?'Higher is better · 0–100%':'Lower is better · zero-based'}</p>${metrics.map(m=>{const v=m[key],w=clamp(num(v)/max*100,0,100);const cls=m.method===best.method?'main':m.method==='M1'?'baseline':m.method.startsWith('M3')?'extra':'';return `<div class='bar-row ${cls}' tabindex='0' data-series='${esc(m.method)}'><span>${esc(m.method.replace('M3-Focus-no-rerank','M3-nr'))}</span><div class='bar-bg'><div class='bar' style='width:${w}%'></div></div><span class='bar-value'>${esc(fmtVal(v))}</span></div>`;}).join('')}</article>`;
 };
 const modelBtns=[['8B','Qwen3-VL-8B (Mid)'],['4B','Qwen3-VL-4B (Edge)'],['30B-A3B','Qwen3-VL-30B-A3B (MoE)'],['Gemma-3-12B','Gemma-3-12B (Cross-Family)']].map(([k,lbl])=>btn('test-model',k,lbl,mk===k)).join('');
 const kpis=[[pct(best.accuracy),`Best (${best.method}) · ${best.correct_count}/150`],[pct(m1.accuracy),'M1 64-Frame baseline'],[finite(tokRatio)?`${tokRatio.toFixed(1)}×`:'—',`Fewer tokens vs M1 (${fmt(best.avg_query_tokens,0)} vs ${fmt(m1.avg_query_tokens,0)})`],[finite(speed)?`${speed.toFixed(1)}×`:'—',`Lower median latency (${seconds(best.median_latency_ms)} vs ${seconds(m1.median_latency_ms)})`]];
 const rq1Table=table(['Method','Acc (95% CI)','Mem Recall@3','Evid Hit','Avg Frames','Med Lat','Tok / Q','Temporal Valid'],metrics.map(m=>`<tr class='${m.method===best.method?'featured':''}'><td>${esc(m.method)}</td><td class='num'>${pct(m.accuracy)} <small class='muted'>[${pct(m.wilson_ci95[0])}, ${pct(m.wilson_ci95[1])}]</small></td><td class='num'>${pct(m.memory_recall_at_3)}</td><td class='num'>${pct(m.evidence_hit_rate)}</td><td class='num'>${fmt(m.avg_frames,1)}</td><td class='num'>${seconds(m.median_latency_ms)}</td><td class='num'>${fmt(m.avg_query_tokens,0)}</td><td class='num'>${pct(m.temporal_validity)}</td></tr>`));
 const rq2Rows=arr(md.rq2_summary);
 const rq2Table=table(['Policy','Acc (n=28)','Amb (/14)','Clear (/14)','Asked','Unnec. Rate','Missed Amb'],rq2Rows.map(r=>`<tr class='${r.method==='guarded_rewrite'?'featured':''}'><td>${esc(r.method)}</td><td class='num'>${pct(r.accuracy)} (${r.correct}/28)</td><td class='num'>${pct(r.ambiguous_accuracy)}</td><td class='num'>${pct(r.clear_accuracy)}</td><td class='num'>${r.asked}/28</td><td class='num'>${pct(r.unnecessary_followup_rate)}</td><td class='num'>${pct(r.missed_ambiguity_rate)}</td></tr>`));
 const lbMeth=mk==='30B-A3B'?'M2-causal':'M3-Focus';
 const lbRows=arr(md.lookback?.[lbMeth]);
 const qtRows=arr(md.qtype?.[lbMeth]);
 const lbTable=table(['Evidence Age','Qs','Acc','Hit Rate'],lbRows.map(r=>`<tr><td>${esc(r.bucket)}</td><td class='num'>${r.n}</td><td class='num'>${pct(r.accuracy)}</td><td class='num'>${pct(r.evidence_hit_rate)}</td></tr>`));
 const qtTable=table(['Question Type','Qs','Acc','Hit Rate'],qtRows.map(r=>`<tr><td>${esc(r.category)}</td><td class='num'>${r.n}</td><td class='num'>${pct(r.accuracy)}</td><td class='num'>${pct(r.evidence_hit_rate)}</td></tr>`));
 const replays=arr(T.curated_replays);
 const rc=replays[clamp(state.replayIdx,0,Math.max(0,replays.length-1))];
 const replayNav=replays.map((c,i)=>btn('replay-case',i,`Q${c.num} · ${esc(c.category.replace(/^Failure: /,'').split(' ')[0])}`,i===replays.indexOf(rc))).join('');
 const replayHTML=rc?`<div class='trace active'><div class='row spread'>${badge(rc.category,rc.category.startsWith('Failure')?'rose':'green')}<span class='mono fine'>${esc(rc.video_label)} · t=${tm(rc.query_time)} · target=${esc(winText(rc.temporal_windows))}</span></div><h4 style='margin:10px 0 6px'>${esc(rc.question.charAt(0).toUpperCase()+rc.question.slice(1))}</h4><p class='fine'>Choices: ${rc.choices.map((x,i)=>`<b>${String.fromCharCode(65+i)}.</b> ${esc(x)}`).join(' · ')} · ${badge(`Gold: ${rc.gold} (${rc.answer})`,'green')}</p>${replayStrip(rc)||`<p class='fine'>${esc(rc.note)}</p>`}<div class='table-wrap'><table><thead><tr><th>Method (8B)</th><th>Pred</th><th>Result</th><th>Target Hit</th><th>Frames</th><th>Tokens</th><th>Latency</th></tr></thead><tbody>${['M0','M1','M2','M2-causal','M3-Focus-no-rerank','M3-Focus'].filter(m=>rc.traces_8b[m]).map(m=>{const t=rc.traces_8b[m];return `<tr class='${m==='M3-Focus'?'featured':''}'><td>${esc(m)}</td><td><b>${esc(t.predicted)}</b></td><td>${t.correct?badge('PASS','green'):badge('FAIL','rose')}</td><td>${t.target_hit?badge('Hit','green'):badge('Miss','amber')}</td><td class='num'>${t.frames_used}</td><td class='num'>${fmt(t.total_tokens)}</td><td class='num'>${seconds(t.total_ms)}</td></tr>`;}).join('')}</tbody></table></div></div>`:'';
 const be=T.breakeven?.methods||{};
 const beList=Object.entries(be).map(([k,v])=>`<li><b>${esc(k)}</b>: break-even at <b>${v.break_even_queries_per_hour} queries/video-hour</b> (${v.break_even_queries_per_8min_video} queries per 8-min clip).</li>`).join('');
 return `<div class='row spread'><div class='group'>${modelBtns}</div>${badge('100% temporal validity · 2 VLM families','green')}</div><div class='kpis'>${kpis.map(([v,l])=>`<div><strong>${esc(v)}</strong><span>${esc(l)}</span></div>`).join('')}</div><div class='charts'>${barChart('answer_accuracy','Test-150 Answer Accuracy',true)}${barChart('evidence_hit_rate','Target Window Coverage (Evid Hit)',true)}${barChart('median_latency_ms','Median Latency (lower better)')}${barChart('avg_query_tokens','Mean Tokens / Query (lower better)')}</div><details class='full-table' open><summary>Frozen Test-150 Full Table (${esc(mk)}, n=150)</summary>${rq1Table}</details><div class='diagnostics'><div><h3>Lookback Age &amp; Question Type (${esc(lbMeth)})</h3>${lbTable}<div style='margin-top:12px'>${qtTable}</div></div><div><h3>RQ2 Measured Clarification (${esc(mk)}, 28 questions)</h3>${rq2Table}<p class='hint'>Naive <b>always_append</b> triggers 100% unnecessary follow-ups on clear queries (and drops 8B accuracy 57.1% → 50.0%). <b>guarded_rewrite</b> cuts unnecessary asks to ${pct(rq2Rows.find(r=>r.method==='guarded_rewrite')?.unnecessary_followup_rate)}.</p>${pairSpotlight(T.rq2_replays)}</div></div><div class='takeaway'><b>Amortized Memory Cost.</b> Building the 398-clip memory bank once takes 1.24 MB JSON (647,948 tok/video-hour). Compared against 64-frame M1 (12,488 tok/q):<ul>${beList}</ul></div><h3 style='margin-top:20px'>Curated Test-150 Success &amp; Failure Replays</h3><div class='group' style='margin:10px 0'>${replayNav}</div>${replayHTML}`;
}
function renderResults(){
 if(state.result===0){set('result-tabs',btn('result',0,'Frozen Test 150 · 4 Models',true)+btn('result',1,'GroundVQA Dev · 20 Qs',false)+btn('result',2,'EgoLife DAY1 · 1.14h Pilot',false));set('result-body',renderFrozenTest());return;}
 const d=data[state.result-1],m=d.metric('M2'),base=d.metric('M1');
 set('result-tabs',btn('result',0,'Frozen Test 150 · 4 Models',false)+btn('result',1,'GroundVQA Dev · 20 Qs',state.result===1)+btn('result',2,'EgoLife DAY1 · 1.14h Pilot',state.result===2));
 if(!m){set('result-body',empty('No benchmark metrics','The selected data export has no M2 metrics.'));return;}
 const speed=base&&num(m.avg_end_to_end_latency_ms)>0?num(base.avg_end_to_end_latency_ms)/num(m.avg_end_to_end_latency_ms):null;const reduction=base&&num(base.avg_query_tokens)>0?1-num(m.avg_query_tokens)/num(base.avg_query_tokens):null;
 const kpis=[[pct(m.answer_accuracy),'M2 · QA accuracy'],[pct(m.evidence_recall),'M2 · Evidence recall@3'],[seconds(m.avg_end_to_end_latency_ms),'M2 · End-to-end latency'],[fmt(m.avg_query_tokens,1),'M2 · Query tokens']];
 const devOrPilot=state.result-1;
 const insight=devOrPilot?`M2 matches M1 answer accuracy at ${pct(m.answer_accuracy)} while using ${finite(speed)?speed.toFixed(1)+'×':'—'} less wall-clock time by the latency ratio and ${finite(reduction)?Math.round(reduction*100)+'%':'—'} fewer query tokens. M2+ improves evidence recall but not answer accuracy. The pilot does not establish a general advantage for hierarchy over the flat index.`:`M2 reaches ${pct(m.answer_accuracy)} QA accuracy on Dev (n=20), compared with ${pct(base?.answer_accuracy)} for M1. See Tab 1 for Frozen Test-150 (n=150) across 4B, 8B, 30B-A3B, and Gemma-3-12B.`;
 set('result-body',`<div class='row spread'><p class='muted'>${devOrPilot?'Efficiency on a continuous first-day stream.':'Answer accuracy and evidence quality on the 20-question development split.'}</p>${badge(`${pct(m.temporal_validity)} temporal validity`,'green')}</div><div class='kpis'>${kpis.map(([value,label])=>`<div><strong>${esc(value)}</strong><span>${esc(label)}</span></div>`).join('')}</div><div class='charts'>${chart(d,'answer_accuracy','Answer accuracy',true)}${chart(d,'evidence_recall','Evidence recall@3',true)}${chart(d,'avg_end_to_end_latency_ms','End-to-end latency')}${chart(d,'avg_query_tokens','Query tokens')}</div>${devOrPilot?'':diagnostics()}<div class='takeaway'><b>Reading the results.</b> ${esc(insight)}</div><details class='full-table'><summary>Full numeric benchmark table · ${d.metrics.length} methods</summary>${benchmarkTable(d)}</details>`);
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
$('track').addEventListener('pointerleave',()=>{$('clip-status').textContent=`${pool().length-eligible().length} locked future · clip.end ≤ query time`;});
function highlightSeries(e){const bar=e.target.closest?.('[data-series]');if(!bar)return;document.querySelectorAll('[data-series]').forEach(el=>el.classList.toggle('highlight',el.dataset.series===bar.dataset.series));}
function clearSeries(){document.querySelectorAll('[data-series].highlight').forEach(el=>el.classList.remove('highlight'));}
$('result-body').addEventListener('pointerover',highlightSeries);$('result-body').addEventListener('focusin',highlightSeries);$('result-body').addEventListener('pointerleave',clearSeries);$('result-body').addEventListener('focusout',clearSeries);
document.addEventListener('click',e=>{
 const button=e.target.closest?.('button[data-act]');if(!button||button.disabled)return;const a=button.dataset.act,v=button.dataset.v;const keyboard=e.detail===0;
 if(a==='result'){state.result=+v;renderResults();return;}
 if(a==='test-model'){state.testModel=v;renderResults();return;}
 if(a==='replay-case'){state.replayIdx=+v;renderResults();return;}
 if(a==='diagnose'){changeDataset(0);state.method='M2';state.filter=v;setMode(2);renderWorkbench();$('demo').scrollIntoView({behavior:'smooth',block:'start'});return;}
 captureDraft();
 switch(a){
 case 'ds':if(+v!==state.ds)changeDataset(+v);break;
 case 'mode':setMode(+v);break;
 case 'video':if(v===state.video)return;if(state.mode!==0){state.mode=0;state.method='M2';state.notice='Live retrieval · video changed.';}state.lock=null;setVideo(v);break;
 case 'jump':{const [lo,hi]=bounds();moveClock(v==='start'?lo:v==='end'?hi:state.time+num(v));return;}
 case 'clip':{const clip=db().byID.get(v);if(!clip||!pool().includes(clip))return;if(clip.end>state.time){moveClock(clip.end,clip.id);seekClip(clip);}else focusClip(clip.id);return;}
 case 'focus':focusClip(v);return;
 case 'trace-focus':{const cut=v.indexOf('|');state.method=v.slice(0,cut);const id=v.slice(cut+1);renderWorkbench();focusClip(id);return;}
 case 'method':state.method=v;state.focus='';if(state.mode===2)syncQuestion(state.qid);break;
 case 'preset':runPreset(presets()[+v]);break;
 case 'unlock':if(state.lock){setTime(state.lock.to);state.focus='';}break;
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
 walkthrough.currentTime=pendingChapter;
 pendingChapter=null;
 updateChapter();
}
walkthrough.addEventListener('loadedmetadata',seekChapter);
chapters.forEach(button=>button.addEventListener('click',()=>{
 pendingChapter=Number(button.dataset.seek);
 seekChapter();
 // Start loading within the click gesture, even before metadata is available.
 if(walkthrough.paused)walkthrough.play().catch(error=>{
  if(error.name!=='AbortError')walkthrough.focus({preventScroll:true});
 });
}));
walkthrough.addEventListener('timeupdate',updateChapter);
updateChapter();
defaultLive();
if(!window.GROUNDVQA_DATA||!window.EGOMEMORY_DATA)state.notice='A local data export is missing. Check demo_data.js and groundvqa_data.js.';
renderWorkbench();renderResults();
})();
