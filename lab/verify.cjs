'use strict'
const assert = require('node:assert/strict')
const Lab = require('./motor.js')
const references = require('./reference.json')
const base = Lab.scenarios.base
const shared = Lab.generate(base, 501)
const [a,b] = [1,11].map(first => Lab.run(base,shared,'D1',first).hist)
assert.deepEqual([a,b].map(h=>h.slice(6,9).map(d=>d.start[0])), [[1,6,2],[11,6,11]])
assert.deepEqual(a[7].start,b[7].start)
assert.deepEqual(a[7].k,b[7].k)
assert.deepEqual([a[7].want[0],a[7].direct[0],a[7].served[0]], [13,6,7])
assert.deepEqual(references.map(r=>r.rule).sort(),['D1','D7','H','R25','U'])
for (const {rule,start,...reference} of references) {
  const total = Object.fromEntries(Object.keys(reference).map(k=>[k,0]))
  for(let seed=start;seed<start+500;seed++){
    const tape = Lab.generate(base,seed)
    const [low,high] = [1,11].map(first=>Lab.run(base,tape,rule,first))
    for(let day=0;day<42;day++){
      const x=low.hist[day], y=high.hist[day]
      assert.deepEqual(x.want,y.want)
      assert.ok(x.moves<=6 && y.moves<=6)
      if(rule==='D7' && day>=7) assert.deepEqual(x.start,y.start)
    }
    total.A1+=low.score.A
    total.A11+=high.score.A
    total.brecha+=high.score.A-low.score.A
    if('parejo' in total) total.parejo+=Lab.run(base,tape,rule,6).score.viajes
    for(const key of ['viajes','movimientos','desvios','min_sin_bici']){
      total[key]+=(low.score[key]+high.score[key])/2
    }
  }
  for(const key of Object.keys(reference)){
    assert.ok(Math.abs(total[key]/500-reference[key])<1e-6,rule+' '+key+' '+total[key]/500+' vs '+reference[key])
  }
  console.log(rule, 'OK ·',start,'…',start+499,'·',total.brecha/500)
}
