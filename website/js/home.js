// Homepage interactions — extracted from index.html so the page can carry
// the same Content-Security-Policy as every other page (script-src 'self'
// blocks inline scripts).
document.documentElement.classList.add('js');
(function(){
  // dark / light mode

  // mobile nav
  var nav=document.getElementById('mainNav'), btn=document.getElementById('menuBtn');
  if(btn&&nav){ btn.addEventListener('click',function(){ var o=nav.classList.toggle('open'); nav.setAttribute('data-open',String(o)); btn.setAttribute('aria-expanded',String(o)); }); }

  // install tabs
  var CMDS={
    pip:'pip install "distributed-llm[cli,self-hosted]" && distllm quickstart',
    docker:"docker run -d --gpus all -p 8000:8000 ghcr.io/dev25bansal-ops/distributed-llm:latest distllm-api --model meta-llama/Llama-3.2-1B --local --host 0.0.0.0 --port 8000",
    source:'git clone https://github.com/dev25bansal-ops/distributed-llm.git && cd distributed-llm && pip install -e ".[cli,self-hosted]"'
  };
  var code=document.getElementById('installCmd');
  var tabBtns=Array.prototype.slice.call(document.querySelectorAll('.tabs button[data-tab]'));
  function selectTab(btn){
    tabBtns.forEach(function(o){
      var on = o===btn;
      o.setAttribute('aria-selected', on?'true':'false');
      o.tabIndex = on?0:-1;
    });
    if(code){ code.textContent=CMDS[btn.getAttribute('data-tab')]||CMDS.pip; code.setAttribute('aria-labelledby',btn.id); }
  }
  tabBtns.forEach(function(b,idx){
    b.addEventListener('click',function(){ selectTab(b); });
    // Arrow keys move focus and selection together (WAI-ARIA tabs, automatic
    // activation); Home/End jump to the ends. Roving tabindex: only the
    // selected tab stays in the tab order.
    b.addEventListener('keydown',function(e){
      var i=tabBtns.indexOf(b), n=tabBtns.length, next=null;
      if(e.key==='ArrowRight') next=tabBtns[(i+1)%n];
      else if(e.key==='ArrowLeft') next=tabBtns[(i-1+n)%n];
      else if(e.key==='Home') next=tabBtns[0];
      else if(e.key==='End') next=tabBtns[n-1];
      if(!next) return;
      e.preventDefault();
      selectTab(next); next.focus();
    });
  });

  // copy button
  var copy=document.getElementById('copyBtn');
  if(copy){ copy.addEventListener('click',function(){
    var t=(code?code.textContent:'').trim();
    function done(){ copy.textContent='Copied'; var cs=document.getElementById('copyStatus'); if(cs) cs.textContent='Install command copied.'; setTimeout(function(){copy.textContent='Copy';},1600); }
    if(navigator.clipboard&&navigator.clipboard.writeText){ navigator.clipboard.writeText(t).then(done,done); }
    else{ var ta=document.createElement('textarea'); ta.value=t; document.body.appendChild(ta);
      ta.select(); try{document.execCommand('copy');}catch(e){} ta.remove(); done(); }
  }); }

  // ── Will it run? ──────────────────────────────────────────────────
  // A visitor's real question: does this model fit on the cards I already own?
  // The cards need not match — a mixed pool (24 GB + 12 GB + 8 GB) is the
  // common case, so each device carries its own VRAM and layers are allocated
  // in proportion to each device's free memory, which is what the scheduler
  // actually does. No hand-assignment: removing that job is the product.
  //
  // Arithmetic: 4-bit weights (~0.5 bytes/param) plus a 4k-context KV cache,
  // expressed as GB per layer over the model's real layer count.
  (function(){
    var bar=document.getElementById('assignBar');
    var devs=document.getElementById('assignDevices');
    var verdict=document.getElementById('assignVerdict');
    var note=document.getElementById('assignNote');
    var meta=document.getElementById('assignMeta');
    var selModel=document.getElementById('assignModel');
    var selCount=document.getElementById('assignCount');
    var poolEl=document.getElementById('assignPool');
    if(!bar||!devs||!verdict||!poolEl) return;

    var MODELS = {
      '8':  {name:'Llama 3 8B',  layers:32, gb:5.5},
      '32': {name:'Qwen 2.5 32B',layers:64, gb:19},
      '70': {name:'Llama 3 70B', layers:80, gb:40}
    };
    // Runtime reserve per device: CUDA context, activations, fragmentation.
    var RESERVE_GB = 0.5;
    var SIZES = [8,12,14,16,24,48];

    // Device VRAM values, preserved across device-count changes so a pool you
    // set up is not silently reset when you add or remove a card.
    var vrams = [14,14,14,14];

    function renderPool(){
      var n=+selCount.value;
      poolEl.innerHTML='';
      for(var i=0;i<n;i++){
        var label=document.createElement('label');
        label.className='assign__poolitem';
        var span=document.createElement('span');
        span.textContent='GPU '+i;
        var sel=document.createElement('select');
        sel.setAttribute('aria-label','VRAM on GPU '+i);
        for(var k=0;k<SIZES.length;k++){
          var o=document.createElement('option');
          o.value=String(SIZES[k]);
          o.textContent=SIZES[k]+' GB';
          if(SIZES[k]===vrams[i]) o.selected=true;
          sel.appendChild(o);
        }
        sel.addEventListener('change',function(idx){ return function(ev){
          vrams[idx]=+ev.target.value; render();
        };}(i));
        label.appendChild(span);
        label.appendChild(sel);
        poolEl.appendChild(label);
      }
    }

    // Allocate `totalLayers` across devices in proportion to each device's free
    // memory, then repair rounding so the per-device counts sum exactly.
    function allocateWeights(totalLayers, weights){
      var sum=0, i;
      for(i=0;i<weights.length;i++){ sum+=weights[i]; }
      if(sum<=0) return weights.map(function(){ return 0; });
      var out=[], assigned=0;
      for(i=0;i<weights.length;i++){
        var n=Math.floor(totalLayers*(weights[i]/sum));
        out.push(n); assigned+=n;
      }
      // Hand out the rounding remainder, largest fractional share first.
      var fracs=[];
      for(i=0;i<weights.length;i++){
        if(weights[i]>0) fracs.push({i:i, f: totalLayers*(weights[i]/sum)-out[i]});
      }
      fracs.sort(function(a,b){ return b.f-a.f; });
      var guard=0;
      while(assigned<totalLayers && fracs.length && guard<totalLayers*4){
        out[fracs[guard%fracs.length].i]++; assigned++; guard++;
      }
      return out;
    }

    function render(){
      var m=MODELS[selModel.value];
      var n=+selCount.value;
      if(poolEl.children.length!==n) renderPool();

      var parts=[], free=[], poolGb=0, i;
      for(i=0;i<n;i++){
        free.push(Math.max(0, vrams[i]-RESERVE_GB));
        poolGb+=vrams[i];
      }
      parts=allocateWeights(m.layers, free);

      var perLayerGb=m.gb/m.layers;
      var over=0, idle=0;
      bar.innerHTML=''; devs.innerHTML='';
      for(i=0;i<n;i++){
        var usable=vrams[i]-RESERVE_GB;
        var gb=parts[i]*perLayerGb;
        if(gb>usable) over++;
        if(parts[i]===0) idle++;

        var seg=document.createElement('div');
        seg.className='assign__seg';
        seg.style.flexGrow=String(parts[i]||0.001);
        seg.textContent = n<=4 && parts[i]>0 ? ('GPU '+i) : '';
        bar.appendChild(seg);

        var lo=0; for(var j=0;j<i;j++) lo+=parts[j];
        var card=document.createElement('div');
        card.className='assign__dev'+(gb>usable?' assign__dev--over':'')+(parts[i]===0?' assign__dev--idle':'');
        card.innerHTML =
          '<div class="assign__dev-name">GPU '+i+' <span class="assign__dev-cap">'+vrams[i]+' GB</span></div>'+
          '<div class="assign__dev-range">'+(parts[i]===0 ? 'no layers' : 'layers '+lo+'–'+(lo+parts[i]-1)+' ('+parts[i]+')')+'</div>'+
          '<div class="assign__dev-vram">'+gb.toFixed(1)+' / '+vrams[i]+' GB</div>';
        devs.appendChild(card);
      }

      var fits = over===0 && idle===0;
      // A pool whose total equals the model size looks like it should fit, but
      // every device keeps a runtime reserve. Say so, or the arithmetic reads
      // as a bug rather than a limit.
      var usableGb=0;
      for(i=0;i<n;i++){ usableGb+=Math.max(0,vrams[i]-RESERVE_GB); }
      var shortBy=(m.gb-usableGb).toFixed(1);

      verdict.className='assign__verdict '+(fits?'assign__verdict--yes':'assign__verdict--no');
      if(fits){
        verdict.textContent='Fits. '+m.name+' at 4-bit needs '+m.gb+' GB; your pool has '+poolGb+' GB across '+n+' devices.';
      }else if(poolGb>=m.gb){
        verdict.textContent='Just misses. '+m.name+' needs '+m.gb+' GB and you have '+poolGb+
          ' GB, but '+n+' cards keep '+RESERVE_GB+' GB each for runtime overhead — short by about '+shortBy+' GB.';
      }else if(idle>0 || over===n){
        verdict.textContent='Does not fit. '+m.name+' at 4-bit needs '+m.gb+' GB; your pool has '+poolGb+' GB.';
      }else{
        verdict.textContent='Does not fit evenly. '+m.name+' needs '+m.gb+' GB; your pool has '+poolGb+
          ' GB, and '+over+(over===1?' device is':' devices are')+' over its usable limit.';
      }

      meta.textContent = n+' devices · '+poolGb+' GB pooled';
      note.textContent = fits
        ? 'Layers are apportioned to each card by its free VRAM, so the split is not equal when the cards differ.'
        : 'Add a card or a larger one. Allocation is proportional to free VRAM, so no split of these cards can hold this model.';

      bar.setAttribute('aria-label','Automatic split of '+m.name+' across '+n+' devices: '+parts.join(', ')+' layers');
    }

    selModel.addEventListener('change',render);
    selCount.addEventListener('change',function(){ renderPool(); render(); });
    renderPool();
    render();
  })();

  // scroll-reveal: feature cards + section blocks. One batched observer, one
  // beat per element (no long staggered cascades), reveal-once.
  var revealTargets=document.querySelectorAll('.card, .reveal');
  if('IntersectionObserver' in window && !window.matchMedia('(prefers-reduced-motion: reduce)').matches){
    var io=new IntersectionObserver(function(es){ es.forEach(function(e){ if(e.isIntersecting){ e.target.classList.add('revealed'); io.unobserve(e.target); } }); },{threshold:.12});
    revealTargets.forEach(function(c){ io.observe(c); });
  }else{
    revealTargets.forEach(function(c){ c.classList.add('revealed'); });
  }

  // cost calculator
  var gpus=document.getElementById('ccGpus'), hours=document.getElementById('ccHours'), watts=document.getElementById('ccWatts');
  if(gpus&&hours&&watts){
    var A100=2.5, KWH=0.13, DAYS=30;
    function fmt(n){ return '$' + Math.round(n).toLocaleString('en-US'); }
    function calc(){
      var g=+gpus.value, h=+hours.value, w=+watts.value;
      document.getElementById('ccGpusOut').textContent=g;
      document.getElementById('ccHoursOut').textContent=h;
      document.getElementById('ccWattsOut').textContent=w;
      var cloud=g*A100*h*DAYS;
      var home=g*(w/1000)*h*DAYS*KWH;
      document.getElementById('ccCloud').textContent=fmt(cloud);
      document.getElementById('ccHome').textContent=fmt(home);
      /* Same base as the two figures above: per month, for the same GPU count
         and hours. The old code annualised only this one, so a page showed
         $3,600 next to $42,751 for what looked like the same comparison. */
      document.getElementById('ccSave').textContent=fmt(cloud-home);
    }
    [gpus,hours,watts].forEach(function(el){ el.addEventListener('input',calc); });
    calc();
  }
})();
