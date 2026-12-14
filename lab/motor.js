/* Modelo de investigación sintético. Las políticas solo reciben el historial permitido. */
const Lab=(()=>{
'use strict'
const sites='ABCDEFGHIJ',policies=['H','R25','U','E','T','R10','R50'],zeros=(n=10)=>Array(n).fill(0),sum=x=>x.reduce((s,y)=>s+y,0)
const scenarios={
 base:{title:'Demanda alta',p:.5,limit:6},
 baja:{title:'Demanda baja',p:.5,low:true,limit:6},
 falla:{title:'Cierre parcial de A',p:.5,close:45,limit:6},
 mezcla:{title:'Regresos mixtos',p:.5,mix:.2,limit:6},
 aislada:{title:'Sin sustitución',p:0,limit:6},
 total:{title:'Sustitución total',p:1,limit:6},
 fijo:{title:'Sin rebalanceo',p:.5,limit:0},
 libre:{title:'Hasta 60 traslados',p:.5,limit:60}
}
function rng(seed){return ()=>{let t=seed=(seed+0x6D2B79F5)|0;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return ((t^t>>>14)>>>0)/4294967296}}
function means(c){let x=c.low?3:12;return [x,5,x,5,8,8,6,6,4,4]}
function generate(c,seed,days=42){
 const mu=means(c),out=[]
 for(let j=0;j<days;j++){
  const sub=k=>rng(Math.imul(seed,2654435761)^Math.imul(j+1,19349663)^Math.imul(k+1,83492791)),tie=sub(10)
  let events=[]
  for(let i=0;i<10;i++){
   let rand=sub(i),t=0
   for(;;){
    t+=-Math.log(1-rand())*120/mu[i]
    if(t>=120)break
    const u=rand()
    events.push({i,t,d:u<.4?0:u<.7?1:u<.9?2:3,at:t+8+8*rand(),walk:rand(),mix:rand(),to:Math.floor(10*rand())})
   }
  }
  events.sort((a,b)=>a.t-b.t)
  const order=events.map((_,i)=>i).sort((i,k)=>events[i].at-events[k].at)
  out.push({events,order,tie:zeros().map(tie)})
 }
 return out
}
function shares(v){const z=sum(v);return z?v.map(x=>x/z):Array(10).fill(.1)}
function distribute(w,tie){
 let q=w.map(x=>Math.floor(x*60+1e-10))
 let order=zeros().map((_,i)=>i).sort((i,j)=>(Math.round(1e9*(60*w[j]-q[j]))-Math.round(1e9*(60*w[i]-q[i])))||tie[i]-tie[j])
 for(let i=0,n=60-sum(q);i<n;i++)q[order[i]]++
 return q
}
function plan(rule,history,tie,round=distribute){
 if(rule==='D1'||rule==='D7')rule=history.length<7+Number(rule[1])?'U':'H'
 const h=zeros(),e=zeros(),empty=zeros(),s=zeros()
 for(let j=history.length-7;j<history.length;j++){
  let a=history[j]
  for(let i=0;i<10;i++){
   h[i]+=a.k[i];e[i]+=a.exp[i];empty[i]+=a.dry[i]
   if(rule==='T')s[i]+=a.want[i]
  }
 }
 let w=shares(h),forecast=h.map(x=>x/7)
 if(rule==='T'){w=shares(s);forecast=s.map(x=>x/7)}
 else if(rule==='U'){w=Array(10).fill(.1);forecast=null}
 else if(rule==='S25'){w=w.map(v=>.75*v+.025);forecast=null}
 else if(rule==='P'){forecast=h.map(v=>(6+v)/8);w=shares(forecast)}
 else if(rule==='E'){forecast=e.map((v,i)=>(6+h[i])/(1+v/120));w=shares(forecast)}
 else if(rule[0]==='R'){
  let f=Number(rule.slice(1))/100
  if(sum(empty)>0){let g=shares(empty);w=w.map((v,i)=>v*(1-f)+f*g[i])}
  forecast=null
 }
 return {q:round(w,tie),forecast}
}
function move(v,q,limit,tie){
 let n=0
 while(n<limit){
  let lo=0,hi=0
  for(let i=1;i<10;i++){
   let d=v[i]-q[i],dl=v[lo]-q[lo],dh=v[hi]-q[hi]
   if(d<dl||(d===dl&&tie[i]<tie[lo]))lo=i
   if(d>dh||(d===dh&&tie[i]>tie[hi]))hi=i
  }
  if(v[hi]<=q[hi])break
  v[lo]++;v[hi]--;n++
 }
 return n
}
function step(c,tape,start,trace=false){
 const v=start.slice(),close=c.close||0,until=start.map(x=>x?120:0)
 const want=zeros(),served=zeros(),direct=zeros(),k=zeros(),used=zeros(4),destFull=Array(4).fill(136),back=zeros()
 let chosen=[],walks=0,divert=0,far=0,legs=0,records=trace?[]:null
 for(let j=0;j<tape.events.length;j++){
  const o=tape.events[j],i=o.i
  want[i]++
  let r=(v[i]>0&&(i!==0||o.t>=close))?i:-1
  if(r<0&&o.walk<c.p&&v[i^1]>0&&((i^1)!==0||o.t>=close))r=i^1
  chosen.push(r)
  if(trace)records.push({t:o.t,i,r,d:o.d,at:o.at})
  if(r<0)continue
  k[r]++;v[r]--;served[i]++;legs++
  if(r===i)direct[i]++;else walks++
  if(v[r]===0)until[r]=o.t
  back[o.mix<(c.mix||0)?o.to:r]++
 }
 for(const j of tape.order){
  if(chosen[j]<0)continue
  const o=tape.events[j];let d=o.d
  if(used[d]===17){
   divert++;d^=1
   if(used[d]===17){far++;d=used.findIndex(x=>x<17)}
  }
  if(d<0)throw Error('No hay anclaje de respaldo')
  if(++used[d]===17)destFull[d]=o.at
  if(trace)records[j].dock=d
 }
 const exp=until.map((x,i)=>Math.max(0,x-(i===0?close:0)))
 const dry=exp.map((x,i)=>Math.max(0,120-(i===0?close:0)-x))
 let noBike=0,noDock=0
 for(let i=0;i<10;i+=2){
   // Medida de la unión de intervalos disponibles, A puede abrir tarde.
   let u=until[i+1];noBike+=120-u-Math.max(0,until[i]-Math.max(u,i===0?close:0))
 }
 for(let i=0;i<4;i+=2)noDock+=136-Math.max(destFull[i],destFull[i+1])
 const end=v.map((x,i)=>x+back[i])
 if(sum(end)!==60||sum(used)!==legs||sum(k)!==legs||legs!==sum(direct)+walks||v.some(x=>x<0)||used.some(x=>x>17))throw Error('Balance inválido')
 return {start,end,k,want,served,direct,exp,dry,walks,legs,divert,far,noBike,noDock,used,records}
}
function run(c,tape,rule,first=1,trace=-1){
 const hist=[],mu=means(c),req=zeros(),done=zeros(),dir=zeros(),avgStock=zeros(),avgK=zeros()
 let v=Array(10).fill(6);v[0]=first;v[2]=12-first
 let legs=0,walks=0,divert=0,far=0,moves=0,empty=0,full=0,mae=0,errA=0,days=0
 for(let j=0;j<tape.length;j++){
  const day=tape[j],decision=j<7?{q:v.slice(),forecast:null}:plan(rule,hist,day.tie,c.round)
  const m=move(v,decision.q,j<7?0:c.limit,day.tie)
  const a=step(c,day,v,j===trace)
  a.moves=m;a.target=decision.q;a.forecast=decision.forecast
  hist.push(a);v=a.end.slice()
  if(j<21)continue
  days++;legs+=a.legs;walks+=a.walks;divert+=a.divert;far+=a.far;moves+=m;empty+=a.noBike;full+=a.noDock
  for(let i=0;i<10;i++){
   req[i]+=a.want[i];done[i]+=a.served[i];dir[i]+=a.direct[i];avgStock[i]+=a.start[i];avgK[i]+=a.k[i]
   if(a.forecast)mae+=Math.abs(a.forecast[i]-mu[i])
  }
  if(a.forecast)errA+=Math.abs(a.forecast[0]-mu[0])
 }
 let total=sum(req),service=req.map((x,i)=>100*done[i]/x)
 const score={viajes:legs/days,solicitudes:total/days,servicio:100*legs/total,peor:Math.min(...service),A:service[0],C:service[2],directoA:100*dir[0]/req[0],directoC:100*dir[2]/req[2],bicisA:avgStock[0]/days,retirosA:avgK[0]/days,movimientos:moves/days,sustitutos:walks/days,desvios:divert/days,fuera:far/days,min_sin_bici:empty/days/5,min_sin_anclaje:full/days/2,mae:hist.at(-1).forecast?mae/days/10:null,errorA:hist.at(-1).forecast?errA/days:null}
 return {hist,score}
}
return {sites,scenarios,policies,means,generate,run,step,distribute,plan,move}
})()
if(typeof module!=='undefined')module.exports=Lab
