let maxDifference=0,maxMeasurementError=0;
function difference(a,b){return Math.max(...a.map((x,i)=>Math.abs(x-b[i])))}
for(let category=0;category<6;category++){
 const fixture=name=>decode(fixtures[category+name]);
 const sim=render(category,fixture('z'),noiseBands(fixture('noise')));
 maxDifference=Math.max(maxDifference,difference(sim.out,fixture('pixels')));
 maxMeasurementError=Math.max(maxMeasurementError,difference(measure(sim.out),fixture('y')));
 $('cats').children[category].onclick();$('reset').onclick();
 assert.equal($('out').toDataURL(),$('base').toDataURL());
 $('all').onclick();assert.equal($('out').toDataURL(),$('donor').toDataURL());
 $('reset').onclick();
 for(let j=1;j<5;j++){
   $('toggle'+j).onclick();
   assert.deepEqual(swap(A,B,choice).mask,reference.mask);
   $('toggle'+j).onclick()
 }
 $('material').value='1';$('material').onchange();
 assert.deepEqual(swap(A,B,choice,1).mask,reference.mask);
 $('editTab').onclick();$('amount').value='.6';
 for(let s of ['16','16b','12','12b']){
   $('scope').value=s;$('scope').onchange();renderPage();
   assert(!$('stats').innerHTML.includes('NaN'));assert($('save').href);
   assert.equal($('stats').innerHTML.split('class="reading ').length,17)
 }
 $('swapTab').onclick();
}
console.log({maxDifference,maxMeasurementError});
assert(maxDifference<.0001);assert(maxMeasurementError<.01);
console.log('All six categories passed.');
