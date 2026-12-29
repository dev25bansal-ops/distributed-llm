// Homepage interactions — extracted from index.html so the page can carry
// the same Content-Security-Policy as every other page (script-src 'self'
// blocks inline scripts).
document.documentElement.classList.add('js');
(function(){
  // mobile nav
  var nav=document.getElementById('mainNav'), btn=document.getElementById('menuBtn');
  if(btn&&nav){ btn.addEventListener('click',function(){ var o=nav.classList.toggle('open'); nav.setAttribute('data-open',String(o)); btn.setAttribute('aria-expanded',String(o)); }); }

  // install tabs
  var CMDS={
    source:'git clone --branch launch/readiness https://github.com/dev25bansal-ops/distributed-llm.git && cd distributed-llm',
    install:'python -m pip install ".[cli,self-hosted]"',
    verify:'python scripts/verify_launch.py --tls --reliability --access-control --revision 77f1b168e219585646439073245fe87e56b3023e'
  };
  var code=document.getElementById('installCmd');
  var tabBtns=Array.prototype.slice.call(document.querySelectorAll('.tabs button[data-tab]'));
  function selectTab(btn){
    tabBtns.forEach(function(o){
      var on = o===btn;
      o.setAttribute('aria-selected', on?'true':'false');
      o.tabIndex = on?0:-1;
    });
    if(code){ code.textContent=CMDS[btn.getAttribute('data-tab')]||CMDS.source; code.setAttribute('aria-labelledby',btn.id); }
  }
  tabBtns.forEach(function(b){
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
    function done(){ copy.textContent='Copied'; var cs=document.getElementById('copyStatus'); if(cs) cs.textContent='Setup command copied.'; setTimeout(function(){copy.textContent='Copy';},1600); }
    function failed(){ copy.textContent='Copy failed'; var cs=document.getElementById('copyStatus'); if(cs) cs.textContent='Select the setup command and copy it manually.'; }
    if(navigator.clipboard&&navigator.clipboard.writeText){ navigator.clipboard.writeText(t).then(done,failed); }
    else{ var ta=document.createElement('textarea'); ta.value=t; document.body.appendChild(ta);
      ta.select(); var copied=false; try{copied=document.execCommand('copy');}catch{copied=false;} ta.remove(); if(copied) done(); else failed(); }
  }); }

  // Configured launch-demo ranges, not a hardware/capacity estimator.
  (function(){
    var bar=document.getElementById('assignBar');
    var devs=document.getElementById('assignDevices');
    var verdict=document.getElementById('assignVerdict');
    var note=document.getElementById('assignNote');
    var meta=document.getElementById('assignMeta');
    var select=document.getElementById('assignModel');
    if(!bar||!devs||!verdict||!note||!meta||!select) return;
    var MODELS={
      '30':{name:'SmolLM2-135M-Instruct',layers:30,revision:'12fd25f77366fa6b3b4b768ec3050bf629380bac'},
      '8':{name:'TinyStories-1M',layers:8,revision:'77f1b168e219585646439073245fe87e56b3023e'}
    };
    function render(){
      var model=MODELS[select.value];
      if(!model) return;
      bar.replaceChildren();
      devs.replaceChildren();
      var split=model.layers/2;
      for(var i=0;i<2;i++){
        var range='layers '+(i*split)+'–'+((i+1)*split-1);
        var segment=document.createElement('div');
        segment.className='assign__seg';
        segment.style.flexGrow='1';
        segment.textContent='Worker '+i;
        bar.appendChild(segment);
        var card=document.createElement('div');
        card.className='assign__dev';
        var name=document.createElement('div');
        name.className='assign__dev-name';
        name.textContent='Worker '+i;
        var layers=document.createElement('div');
        layers.className='assign__dev-range';
        layers.textContent=range;
        var device=document.createElement('div');
        device.className='assign__dev-vram';
        device.textContent='CPU · same computer';
        card.append(name,layers,device);
        devs.appendChild(card);
      }
      meta.textContent='2 workers · '+model.layers+' layers · 1 computer';
      verdict.textContent=model.name+' · two explicit layer ranges';
      note.textContent='Pinned revision: '+model.revision;
      bar.setAttribute('aria-label',model.name+': worker 0 layers 0–'+(split-1)+', worker 1 layers '+split+'–'+(model.layers-1));
    }
    select.addEventListener('change',render);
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

})();
