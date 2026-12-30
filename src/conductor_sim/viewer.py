"""Offline, dependency-free HTML canvas viewer for visualization.v1 bundles."""
from html import escape
import json
import re
from math import isfinite


def render_html(bundle, *, title='Conductor simulation'):
    """Render a standalone offline interactive HTML+SVG viewer for a visualization.v1 bundle."""
    if bundle.get('schema') != 'conductor_sim.visualization.v1' or not bundle.get('frames'):
        raise ValueError('expected a nonempty conductor_sim.visualization.v1 bundle')
    # Older v1 exports get safe display metadata without mutating their data.
    from .potential_display import potential_interpolation, potential_colour_scale
    frames = [dict(f) for f in bundle['frames']]
    for frame in frames:
        if 'potential_interpolation' not in frame:
            frame['potential_interpolation'] = potential_interpolation(frame)
    display = dict(bundle, frames=frames)
    sweep = display.get('position_sweep')
    if sweep is not None:
        if (sweep.get('schema') != 'conductor_sim.position_sweep.v1' or
                len(sweep.get('samples', ())) != len(frames) or
                any(f.get('force_energy') != row for f, row in
                    zip(frames, sweep['samples']))):
            raise ValueError('position sweep samples must match displayed frames exactly')
    motion = display.get('motion_1d')
    if motion is not None:
        if sweep is not None or not isinstance(motion, dict) or motion.get('schema') != 'conductor_sim.motion_viewer.v1':
            raise ValueError('elapsed-time motion cannot also be a position sweep')
        samples = motion.get('samples')
        indices = motion.get('frame_sample_indices')
        if (not isinstance(samples, list) or len(samples) < 2 or
                not isinstance(indices, list) or len(indices) != len(frames) or
                not all(type(i) is int for i in indices) or
                indices[0] != 0 or indices[-1] != len(samples)-1 or
                any(a >= b for a,b in zip(indices, indices[1:]))):
            raise ValueError('motion frame indices must span ordered real trajectory samples')
        last = -float('inf')
        for row in samples:
            if (not isinstance(row, dict) or not all(type(row.get(k)) in (int,float) and isfinite(row[k])
                         for k in ('time_s','displacement_m','velocity_m_s','force_n',
                                   'kinetic_energy_j','interaction_energy_j','total_energy_j')) or
                    row['time_s'] <= last):
                raise ValueError('motion samples require strictly increasing finite elapsed times')
            last = row['time_s']
        if samples[0]['time_s'] != 0:
            raise ValueError('motion playback must begin at t=0')
        for frame, index in zip(frames,indices):
            row=samples[index]
            if (frame.get('motion_sample_index') != index or
                    len(frame.get('charges',())) != 1 or
                    list(frame['charges'][0]['position_m']) != list(row['position_m'])):
                raise ValueError('every displayed field must match its actual trajectory position')
        from ._motion_validation import validate_motion_1d_gravity
        validate_motion_1d_gravity(motion)
    planar_motion = display.get('motion_2d')
    if planar_motion is not None:
        if (sweep is not None or motion is not None or
                not isinstance(planar_motion, dict) or
                planar_motion.get('schema') != 'conductor_sim.motion_viewer_2d.v1'):
            raise ValueError('planar elapsed-time motion cannot mix with static sweeps or M16 motion')
        from ._motion_validation import validate_planar_motion, planar_path_breaks
        validate_planar_motion(planar_motion, frames=frames)
        # Older saved M17b exports get the same honest sparse-path treatment.
        display['motion_2d'] = dict(planar_motion,
            trajectory_break_indices=planar_path_breaks(planar_motion, frames[0]))
    if display.get('prescribed_motion') is not None:
        from .prescribed_viewer_validation import validate_prescribed_viewer
        validate_prescribed_viewer(display)
    if display.get('static_fixed_source_view') is not None:
        from .jee_potential_explorer import validate_fixed_potential_map
        validate_fixed_potential_map(display)
    display.setdefault('potential_colour_scale', potential_colour_scale(frames))
    data = json.dumps(display,allow_nan=False,separators=(',',':'))
    # JSON lives inside a script element: HTML escaping alone is insufficient.
    data = data.replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    replacements = {'__TITLE__':escape(str(title),quote=True),'__DATA__':data}
    html = re.sub(r'__(?:TITLE|DATA)__',lambda m:replacements[m.group(0)],TEMPLATE)
    if (display.get('prescribed_motion') or {}).get('gravity') is not None:
        from .gravity_viewer import append_gravity_presentation
        html = append_gravity_presentation(html)
    return html


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light;--ink:#142334;--muted:#526579;--line:#d9e2eb;--blue:#165884}*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}header{background:#122b40;color:white;padding:24px max(20px,calc((100vw - 1260px)/2));border-bottom:4px solid #3ca5b0}h1{font-size:26px;margin:4px 0}h2{font-size:17px;margin:0 0 14px}p{margin:8px 0}.kicker{font-size:11px;letter-spacing:.16em;text-transform:uppercase;opacity:.75}.sub{color:#cbd9e4;max-width:850px;font-size:13px}main{max-width:1300px;margin:auto;padding:22px;display:grid;grid-template-columns:minmax(440px,1.6fr) minmax(310px,1fr);gap:20px}.card{background:white;border:1px solid var(--line);border-radius:10px;padding:20px;box-shadow:0 4px 16px #14233406}.wide{grid-column:1/-1}.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}.chip{font:12px ui-monospace,monospace;background:#e7f3f6;color:#17556a;padding:5px 9px;border-radius:5px}canvas{display:block;width:100%;height:auto}#scene{background:#f9fbfd;border:1px solid var(--line);border-radius:5px}#profile{border:1px solid var(--line);margin-top:12px}label{font-size:13px;cursor:pointer}select,button{padding:7px;border:1px solid #bbcbd7;border-radius:4px;background:white;color:var(--ink)}input[type=range]{flex:1;min-width:160px}input[type=checkbox]{accent-color:#176488}#case{font-weight:650;font-size:18px}#probe{font:12px/1.6 ui-monospace,monospace;min-height:42px;margin-top:9px;color:#344d65}table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:7px 5px;text-align:right;border-bottom:1px solid #e6ebf0}th:first-child,td:first-child{text-align:left}.small{font-size:12px;color:var(--muted)}#scale{height:12px;background:linear-gradient(90deg,#3476ae,#f8f9fb,#d95b43);border:1px solid var(--line);margin-top:10px}.ticks{display:flex;justify-content:space-between;font:11px ui-monospace,monospace;color:var(--muted)}.line-density-control{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:8px 0 12px}.motion-playback{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:12px 0 5px}.motion-playback select{font-size:13px}.motion-playback button{cursor:pointer;min-width:72px}.motion-playback button:focus-visible{outline:3px solid #14809a;outline-offset:2px}.motion-legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--muted)}.line-density-control input{min-width:100px;flex:1 1 120px}.line-density-control output{font-size:12px;min-width:96px}.controls{margin:14px 0 12px;display:flex;gap:18px;flex-wrap:wrap}#notes p{padding-left:12px;border-left:2px solid #d9e6ef;font-size:12px;color:var(--muted)}aside .card{margin-bottom:20px}.error{color:#b52222}[hidden]{display:none!important}.force-plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.force-plots canvas{border:1px solid var(--line);border-radius:5px;background:#fbfcfe}.force-plots h3{font-size:14px;margin:4px 0 8px}@media(max-width:850px){main{grid-template-columns:1fr}.wide{grid-column:auto}header{padding:18px}h1{font-size:22px}.card{padding:15px}.force-plots{grid-template-columns:1fr}}
</style></head><body>
<header><div class="kicker">CONDUCTOR_SIM / M5 VISUALIZATION</div><h1>__TITLE__</h1><p class="sub">Potential, field geometry and induced surface charge from one reusable sampling pipeline. No server or solver is needed to inspect this exported file.</p></header>
<main><section class="card wide"><div class="row"><span id="case"></span><span id="backend" class="chip"></span></div><div class="row" style="margin-top:14px"><label for="frame" id="position-label">Stored state</label><input id="frame" type="range" min="0" step="1" value="0"><span id="counter" class="small"></span></div><p id="static-playback-note" class="small">The slider selects precomputed solutions. It does not recompute FEMM or simulate charge motion in the browser.</p><div id="motion-controls" hidden><div class="motion-playback"><button id="motion-play" type="button" aria-pressed="false">Play</button><button id="motion-reset" type="button">Restart</button><label for="motion-speed">Playback speed</label><select id="motion-speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select><output id="motion-clock" role="status" aria-live="off"></output></div><p class="small" id="motion-playback-scope">Actual numerical elapsed-time trajectory. Playback selects only saved physical-time field snapshots; seconds on screen are compressed for viewing. There is no browser integrator or interpolated electrostatic field.</p></div></section>
<section class="card" id="scene-panel"><div class="row"><h2 id="scene-heading">Planar cross-section</h2><span class="small">metres · V · V/m</span></div><div class="controls" id="scene-controls"><label><input type="checkbox" id="heat" checked> Potential</label><label><input type="checkbox" id="contours" checked> Equipotentials</label><label><input type="checkbox" id="lines" checked> Field lines</label><label id="force-toggle" hidden><input type="checkbox" id="force-arrow" checked> Selected-charge force arrow</label><label id="velocity-toggle" hidden><input type="checkbox" id="velocity-arrow" checked> Velocity arrow</label><label id="trajectory-toggle" hidden><input type="checkbox" id="trajectory" checked> Trajectory</label></div><div class="line-density-control" id="line-density-control"><label for="line-density">Field-line density</label><input id="line-density" type="range" min="1" max="5" step="1" value="3" aria-describedby="line-density-value"><output id="line-density-value" for="line-density" aria-live="polite"></output></div><canvas id="scene" width="720" height="720" aria-label="Potential map and electric field lines"></canvas><p id="scene-world-axes" class="small" hidden></p><div id="potential-key"><div id="scale"></div><div class="ticks"><span id="lo"></span><span id="lo-mid"></span><span>0 V</span><span id="hi-mid"></span><span id="hi"></span></div></div><p id="potential-method" class="small">Smooth sampled potential · asinh colour scale, shared across states. No blur. Blank cells are excluded or unresolved.</p><div id="probe">Move the pointer over the cross-section to inspect the nearest stored sample.</div><p class="small" id="scene-scope">Grey regions: conducting metal. Dashed source discs: excluded regions. Arrows follow E; line count does not represent flux. Contours are sampled interpolations, not exact curves.</p></section>
<aside><section class="card" id="conductor-panel"><h2>Conductor results</h2><div style="overflow:auto"><table><thead><tr><th>Name</th><th>V</th><th>Net nC</th><th>Inner nC</th><th>Outer nC</th></tr></thead><tbody id="conductors"></tbody></table></div><p class="small" id="totals-note"></p></section><section class="card" id="density-panel"><h2>Induced surface-charge profile</h2><div class="row"><label for="density">Conductor / face</label><select id="density"></select></div><canvas id="profile" width="450" height="260" aria-label="Induced charge density along a great circle"></canvas><p id="method" class="small"></p><p class="small">For spherical conductors the horizontal axis is polar angle; for planes it is signed distance (m) along the cross-section. These lines are not area integrals.</p></section><section class="card"><h2>Source and sampling details</h2><div id="sources" class="small"></div><div id="notes"></div></section></aside>
<section class="card wide" id="force-panel" hidden><h2>Force and mechanical interaction energy</h2>
<p class="small" id="force-summary" aria-live="polite"></p>
<div class="force-plots"><section><h3>Force along displacement (µN)</h3><canvas id="force-chart" width="560" height="270" aria-label="Force component versus charge position"></canvas></section>
<section><h3>Mechanical interaction energy (nJ)</h3><canvas id="energy-chart" width="560" height="270" aria-label="Interaction energy versus charge position"></canvas></section></div>
<p class="small" id="work-summary" aria-live="polite"></p>
<details><summary>Direct, induced and background contributions</summary><p class="small" id="force-components"></p></details>
<p class="small" id="force-method"></p><p class="small">The position slider selects precomputed static equilibria, not elapsed time or simulated motion. Force arrows show the in-slice component and their lengths are display-normalized; graphs carry the physical scales. Work assumes all other charges, electrode constraints and voltage references are unchanged.</p></section>
<section class="card wide" id="prescribed-panel" hidden><h2 id="prescribed-title">Electric field and potential of fixed sources</h2>
<p class="small" id="prescribed-description">Field and potential are computed from fixed sources, not from a charge-induced conductor equilibrium.</p>
<div class="force-plots"><section><h3 id="fixed-field-heading">Axial electric field (V/m)</h3><canvas id="fixed-field-chart" width="560" height="270" aria-label="Electric field along certified symmetry axis"></canvas></section>
<section><h3 id="fixed-potential-heading">Electric potential (V)</h3><canvas id="fixed-potential-chart" width="560" height="270" aria-label="Electric potential along certified symmetry axis"></canvas></section></div>
<p class="small" id="prescribed-profile-note">The field graph has explicit gaps where an ideal source is singular or its field is discontinuous.</p></section>
<section class="card wide" id="motion-panel" hidden><h2>Elapsed-time charged-particle dynamics</h2><p class="small" id="motion-summary" aria-live="polite"></p><p class="small" id="motion-event"></p>
<div class="force-plots"><section><h3>Displacement versus time</h3><canvas id="motion-position-chart" width="560" height="270" aria-label="Particle displacement versus elapsed time"></canvas></section><section><h3>Signed velocity versus time</h3><canvas id="motion-velocity-chart" width="560" height="270" aria-label="Particle signed velocity versus elapsed time"></canvas></section></div>
<h3 id="motion-energy-heading" style="font-size:14px;margin-top:15px">Kinetic and mechanical interaction energy versus time</h3><canvas id="motion-energy-chart" width="1120" height="290" aria-label="Kinetic, electrostatic interaction and total mechanical energy versus elapsed time" style="border:1px solid var(--line);border-radius:5px"></canvas>
<div class="motion-legend"><span style="color:#1965a5">● Kinetic K</span><span style="color:#ca6a35">● Interaction U</span><span style="color:#168875">● Total K + U</span></div><div id="motion-vector-legend" class="motion-legend" hidden><span style="color:#1766a2">● Slice u component</span><span style="color:#d07834">● Slice v component</span></div><p class="small" id="motion-scope-note">Signed velocity and force arrows are relative to the authored 1D axis. Arrow lengths are normalized for display. The total energy trace is not a claim of exact conservation; the readout reports measured numerical drift. Surface guard means an approach cutoff, not an exact impact time. The model is Newtonian, with a strict speed limit below 0.1c.</p></section>
</main><script id="simulation-data" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('simulation-data').textContent);
const $=id=>document.getElementById(id), canvas=$('scene'),ctx=canvas.getContext('2d');
let frame=data.frames[0],map=null;
const fmt=x=>Number(x)===0?'0':Number(x).toPrecision(5);
const resetProbe=()=>{$('probe').textContent='Move the pointer over the cross-section to inspect the nearest stored sample.'};
const escText=(parent,text,tag='p')=>{const e=document.createElement(tag);e.textContent=text;parent.appendChild(e);return e};
$('frame').max=data.frames.length-1;
const colourSpec=data.potential_colour_scale, lim=colourSpec.max_abs_v, soft=colourSpec.softening_v;
const colourExtent=Math.asinh(lim/soft);
const halfColourValue=soft*Math.sinh(colourExtent/2);
$('lo').textContent=fmt(-lim)+' V';$('hi').textContent=fmt(lim)+' V';
$('lo-mid').textContent=fmt(-halfColourValue);$('hi-mid').textContent=fmt(halfColourValue);
function colourComponents(value){
 const t=Math.max(-1,Math.min(1,Math.asinh(value/soft)/colourExtent));
 const a=[248,249,251],b=t<0?[52,118,174]:[217,91,67];
 return a.map((x,i)=>Math.round(x+Math.abs(t)*(b[i]-x)));
}
function colour(value){return `rgb(${colourComponents(value).join(',')})`}
const interpolationCache=new WeakMap();
function stencilIndex(spec,nx){
 const boundary=new Map();
 for(const item of spec.boundary)boundary.set(item.cell[1]*(nx-1)+item.cell[0],item.triangles);
 return {cells:spec.cells,boundary};
}
function interpolationFor(f){
 let index=interpolationCache.get(f);if(index)return index;
 index=stencilIndex(f.potential_interpolation,f.grid.x_m.length);
 index.patches=(f.potential_refinements||[]).map(p=>({grid:p.grid,
  stencil:stencilIndex(p.potential_interpolation,p.grid.x_m.length)}));
 interpolationCache.set(f,index);return index;
}
function gridSample(g,index,x,y){
 const nx=g.x_m.length,ny=g.y_m.length;
 const fx=(x-g.x_m[0])/(g.x_m[1]-g.x_m[0]),fy=(y-g.y_m[0])/(g.y_m[1]-g.y_m[0]);
 if(fx<0||fy<0||fx>nx-1||fy>ny-1)return null;
 const i=Math.min(nx-2,Math.floor(fx)),j=Math.min(ny-2,Math.floor(fy)),tx=fx-i,ty=fy-j;
 if(index.cells[j][i]){
  const a=g.potential_v[j][i],b=g.potential_v[j][i+1],c=g.potential_v[j+1][i],d=g.potential_v[j+1][i+1];
  return (1-ty)*((1-tx)*a+tx*b)+ty*((1-tx)*c+tx*d);
 }
 for(const [a,b,c] of index.boundary.get(j*(nx-1)+i)||[]){
  const det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
  if(!det)continue;
  const u=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/det;
  const v=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/det;
  if(u>=-1e-12&&v>=-1e-12&&u+v<=1+1e-12)return a[2]*(1-u-v)+b[2]*u+c[2]*v;
 }
 return null;
}
function potentialSample(f,x,y){
 const index=interpolationFor(f),coarse=gridSample(f.grid,index,x,y);
 for(const patch of index.patches){
  const g=patch.grid;
  if(x<g.x_m[0]||x>g.x_m[g.x_m.length-1]||y<g.y_m[0]||y>g.y_m[g.y_m.length-1])continue;
  const fine=gridSample(g,patch.stencil,x,y);
  if(fine===null)continue;
  if(coarse===null)return fine;
  // Blend to the original coarse interpolant near the patch perimeter.
  // This only blends two valid vacuum estimates; masked regions remain null.
  const margin=Math.min(x-g.x_m[0],g.x_m[g.x_m.length-1]-x,
                        y-g.y_m[0],g.y_m[g.y_m.length-1]-y);
  const d=Math.max(f.grid.x_m[1]-f.grid.x_m[0],f.grid.y_m[1]-f.grid.y_m[0]);
  const t=Math.max(0,Math.min(1,margin/d));
  return coarse*(1-t)+fine*t;
 }
 return coarse;
}
let heatCache=null,heatmapBuilds=0;
function drawHeatmap(W,H,p,ox,oy,scale){
 // Keep only the current frame's raster. Density/toggles reuse it immediately.
 if(!heatCache||heatCache.frame!==frame||heatCache.width!==W||heatCache.height!==H){
  const layer=document.createElement('canvas');layer.width=W;layer.height=H;
  const lc=layer.getContext('2d'),img=lc.createImageData(W,H),pixels=img.data;
  for(let py=Math.ceil(oy);py<H-oy;py++){
   const y=p.y_range_m[0]+(H-py-.5-oy)/scale;
   for(let px=Math.ceil(ox);px<W-ox;px++){
    const x=p.x_range_m[0]+(px+.5-ox)/scale,v=potentialSample(frame,x,y);
    if(v===null)continue;
    const rgb=colourComponents(v),k=4*(py*W+px);
    pixels[k]=rgb[0];pixels[k+1]=rgb[1];pixels[k+2]=rgb[2];pixels[k+3]=255;
   }
  }
  lc.putImageData(img,0,0);heatmapBuilds++;
  heatCache={frame,width:W,height:H,layer};
 }
 ctx.drawImage(heatCache.layer,0,0);
}
const lineFractions=[.15,.3,.5,.75,1],lineLabels=['Sparse','Light','Medium','Dense','Full'];
const lineIndex=()=>Math.max(0,Math.min(4,Number($('line-density').value)-1));
function shownFieldLines(){
 const pool=frame.field_lines||[];
 return pool.slice(0,pool.length?Math.max(1,Math.ceil(pool.length*lineFractions[lineIndex()])):0);
}
function updateLineDensityLabel(){
 const pool=frame.field_lines||[],on=$('lines').checked;
 $('line-density').disabled=!pool.length||!on;
 const label=!pool.length?'No traces':(!on?'Field lines off':lineLabels[lineIndex()]+' · '+shownFieldLines().length+' / '+pool.length);
 $('line-density-value').textContent=label;$('line-density').setAttribute('aria-valuetext',label);
}
const sweep=data.position_sweep||null;
const motion1=data.motion_1d||null, motion2=data.motion_2d||null;
const prescribed=data.prescribed_motion||null;
const motion=motion1||motion2||prescribed, motionIsVector=!!(motion2||prescribed);
const motionFrames=motion?motion.frame_sample_indices.map(i=>motion.samples[i]):null;
const heldMotion=!!motion2&&Array.isArray(motion.stationary_charges);
const fixedStatic=data.static_fixed_source_view||null;
if(fixedStatic){
 document.querySelector('header .kicker').textContent='CONDUCTOR_SIM / M21B VERIFIED STATIC FIELD';
 document.querySelector('header .sub').textContent='Actual sampled V and E from fixed point charges and/or an applied uniform field. No metal, induction, moving charges, browser solver or time evolution. Source masks are display exclusions.';
 $('conductor-panel').hidden=true;$('density-panel').hidden=true;
 $('frame').parentElement.hidden=true;
 $('static-playback-note').textContent='Exactly one computed static physical state. There is no elapsed-time playback or inferred trajectory.';
 $('scene-heading').textContent='Electric potential and field in the physical plane';
 $('scene-scope').textContent='This is a verified electrostatic slice, not a schematic trajectory. Colored points are fixed charges. Dashed white source discs mark deliberately excluded singularities and are not physical particle radii. Equipotentials are numerical contour approximations, not exact analytic paths; traced field lines do not count electric flux.';
 $('scene-world-axes').hidden=false;
 $('scene-world-axes').textContent='Slice axes are the authored physical coordinates saved in the model. Potential contour values and electric-field vectors were computed in Python, not in this browser.';
}
function timeUnit(seconds){if(seconds<1e-7)return [1e9,'ns'];if(seconds<1e-4)return [1e6,'µs'];if(seconds<.1)return [1e3,'ms'];return [1,'s']}
const [timeFactor,timeLabel]=motion?timeUnit(motionFrames[motionFrames.length-1].time_s):[1,'s'];
if(sweep){
 $('force-panel').hidden=false;$('force-toggle').hidden=false;
 $('position-label').textContent='Charge position';
}
const motionEnergyExtent=motion?Math.max(...motion.samples.map(r=>Math.max(Math.abs(r.kinetic_energy_j),Math.abs(r.interaction_energy_j),Math.abs(r.total_energy_j)))):0;
const motionEnergyUnits=motionEnergyExtent<1e-15?[1e18,'aJ']:motionEnergyExtent<1e-12?[1e15,'fJ']:motionEnergyExtent<1e-9?[1e12,'pJ']:motionEnergyExtent<1e-6?[1e9,'nJ']:motionEnergyExtent<1e-3?[1e6,'µJ']:motionEnergyExtent<1?[1e3,'mJ']:[1,'J'];
const [motionEnergyScale,motionEnergyLabel]=motionEnergyUnits;
if(motion){
 document.querySelector('#motion-energy-chart').setAttribute('aria-label','Kinetic, interaction and total mechanical energy in '+motionEnergyLabel+' versus elapsed time');
 $('motion-energy-heading').textContent='Kinetic and mechanical interaction energy ('+motionEnergyLabel+') versus time';
 $('motion-panel').hidden=false;$('motion-controls').hidden=false;
 $('static-playback-note').hidden=true;$('force-toggle').hidden=false;$('velocity-toggle').hidden=false;
 $('position-label').textContent='Elapsed time';
 $('force-toggle').lastChild.textContent=' Force arrow';
 document.querySelector('header .kicker').textContent=motionIsVector?'CONDUCTOR_SIM / M17 CURVED MOTION':'CONDUCTOR_SIM / M16 TIME DYNAMICS';
 if(motionIsVector){
  $('trajectory-toggle').hidden=false;$('motion-vector-legend').hidden=false;
  $('motion-position-chart').setAttribute('aria-label','Two planar displacement components in metres versus elapsed time');
  $('motion-velocity-chart').setAttribute('aria-label','Two planar velocity components in metres per second versus elapsed time');
  $('motion-position-chart').parentElement.querySelector('h3').textContent='Planar displacement components (m) versus time';
  $('motion-velocity-chart').parentElement.querySelector('h3').textContent='Planar velocity components (m/s) versus time';
  $('motion-scope-note').textContent='The full curved path and velocity/force vectors are projected into the proven invariant physical plane. The full stored M17a trajectory drives the traces; electrostatic fields are solved only at selected real time samples. Vector arrows are display-normalized. Surface guard means a pre-contact approach cutoff, not an exact impact. Classical speeds remain below 0.1c. Dashed path: saved-sample preview; orange: traversed samples. Connecting lines are display chords, not extra integration samples. '+((motion.trajectory_break_indices||[]).length?'Gaps omit chords that would cross conducting metal or a held-charge approach guard; refine output sampling to resolve the curve.':'');
  if(heldMotion){
   document.querySelector('header .kicker').textContent='CONDUCTOR_SIM / M18 HELD-SOURCE MOTION';
   $('motion-panel').querySelector('h2').textContent='One moving charge with externally held sources';
   $('motion-scope-note').textContent+=' Labels qN use original zero-based authored indices: circles mark the moving charge; squares mark externally held charges. Only the circle moves. K is its kinetic energy; U is the full configuration interaction energy, including constant held-source terms. Fixed supports have zero displacement; this is not a freely moving isolated many-particle system. Charge guard is a pre-contact cutoff, not a collision or a physical source radius.';
  }
 }
 if(prescribed){
  document.querySelector('header .kicker').textContent='CONDUCTOR_SIM / M19 PRESCRIBED FIELD';
  document.querySelector('header .sub').textContent='Static, externally prescribed charge distributions. The moving test particle never changes the field; ring and disc observations remain strictly axial. All playback data is computed in Python and works offline.';
  $('motion-panel').querySelector('h2').textContent='Test-charge motion in a fixed electric field';
  $('motion-energy-heading').textContent='Kinetic K, full potential qV and total energy ('+motionEnergyLabel+') versus time';
  $('motion-panel').querySelector('.motion-legend').children[1].textContent='● Full potential qV';
  $('motion-scope-note').textContent='One independent test particle, F=qE and U=qV. Fixed sources never respond to the particle. The geometry view is a schematic slice, not a simulated off-axis field map. Path lines connect saved samples only; gaps mark chords near a source guard. No browser ODE, conductor induction, collisions or finite-plate fringe field.';
  $('motion-playback-scope').textContent='Actual M19a elapsed-time trajectory. The field is immutable; playback selects precomputed particle positions and exact saved E/V, force, velocity and energy values. The display speed is a viewing control, not the physical clock rate.';
  $('scene-heading').textContent='Source geometry and test-particle path (schematic slice)';
  $('scene').setAttribute('aria-label','Fixed electrostatic source geometry and real test-charge path, not a potential heatmap');
  $('scene-controls').querySelectorAll('label').forEach(label=>{
   if(!label.contains($('force-arrow'))&&!label.contains($('velocity-arrow'))&&!label.contains($('trajectory')))label.hidden=true;
  });
  $('line-density-control').hidden=true;$('potential-key').hidden=true;
  $('potential-method').hidden=true;$('probe').hidden=true;
  $('scene-scope').textContent='Fixed source geometry is projected into the certified motion plane. The colored point is a test particle, not a contributor to the field. The purple/green arrows display saved F=qE and velocity, with length normalized for readability. No off-axis ring/disc fields are evaluated or painted.';
  const basis=data.frames[0].plane;
  const worldDir=v=>{
   const coordinate=['x','y','z'].findIndex((name,i)=>
    Math.abs(Math.abs(v[i])-1)<1e-10 && v.every((x,j)=>i===j||Math.abs(x)<1e-10));
   return coordinate>=0?(v[coordinate]>0?'+':'−')+['x','y','z'][coordinate]:
          '['+v.map(fmt).join(', ')+']';
  };
  $('scene-world-axes').hidden=false;
  $('scene-world-axes').textContent='Schematic orientation: screen right = world '+worldDir(basis.u)+
    '; screen up = world '+worldDir(basis.v)+'.'+
    (prescribed.axis?' Ring/disc signed symmetry axis = world '+worldDir(prescribed.axis)+
    ' (shown '+(prescribed.axis_display==='horizontal'?'right':'up')+').':'')+
    ' Projection is a display choice, not a physical guide force.';
  $('conductor-panel').hidden=true;$('density-panel').hidden=true;
  $('prescribed-panel').hidden=false;
  $('prescribed-description').textContent=prescribed.profile_mode==='axis'?'Both spatial curves are sampled strictly on the shared certified symmetry axis; no off-axis field is invented. The vertical cursor marks the particle’s current axial coordinate.':'E components and potential are plotted against real elapsed time, sampled only at actual trajectory positions; no off-trajectory spatial field map is claimed.';
  $('prescribed-title').textContent=prescribed.profile_mode==='axis'?'Electric field and potential along the certified axis':'Electric field and potential at the moving test particle';
  $('fixed-field-heading').textContent=prescribed.profile_mode==='axis'?'Axial E (V/m) versus axial coordinate':'E components in physical plane (V/m) versus time';
  $('fixed-potential-heading').textContent=prescribed.profile_mode==='axis'?'Potential V (volts) versus axial coordinate':'Potential V (volts) versus time';
  $('prescribed-profile-note').textContent=prescribed.profile_mode==='axis'?'Field gaps mark actual ideal-source singularities or surface discontinuities; null is never treated as zero. Source locations and signed axial coordinates are metres.':'Only valid trajectory positions are sampled. The graphs never imply a two-dimensional potential map, source back-reaction or field variations caused by the test particle.';
  if(prescribed.profile_mode==='axis'){
   $('motion-vector-legend').hidden=true;
   $('motion-position-chart').parentElement.querySelector('h3').textContent='Axial displacement (m) versus time';
   $('motion-velocity-chart').parentElement.querySelector('h3').textContent='Signed axial velocity (m/s) versus time';
  }
 }
}
function forceArrow(p,X,Y,project){
 if((!sweep&&!motion)||!$('force-arrow').checked)return;
 const current=motion?motionFrames[Number($('frame').value)]:frame.force_energy;
 if(!current)return;
 const pos=project(current.position_m);
 if(Math.abs(pos[2])>1e-9)return;
 const F=motionIsVector?current.force_n:motion?motion.axis.map(a=>a*current.force_n):current.force_n;
 const fu=F.reduce((z,v,i)=>z+v*p.u[i],0),fv=F.reduce((z,v,i)=>z+v*p.v[i],0);
 const n=Math.hypot(fu,fv),max=motion?Math.max(...motionFrames.map(r=>motionIsVector?Math.hypot(...r.force_n):Math.abs(r.force_n))):Math.max(...sweep.samples.map(r=>Math.hypot(...r.force_n)));
 if(n<=Math.max(max*1e-11,1e-30)||max===0)return;
 const size=Math.max(9,Math.min(55,55*Math.sqrt(n/max))),dx=size*fu/n,dy=-size*fv/n;
 const x=X(pos[0]),y=Y(pos[1]);
 ctx.save();ctx.strokeStyle='#7225a4';ctx.fillStyle='#7225a4';ctx.lineWidth=3;
 ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+dx,y+dy);ctx.stroke();
 const a=Math.atan2(dy,dx);ctx.translate(x+dx,y+dy);ctx.rotate(a);
 ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(-11,-5);ctx.lineTo(-11,5);ctx.closePath();ctx.fill();
 ctx.restore();
}
function velocityArrow(p,X,Y,project){
 if(!motion||!$('velocity-arrow').checked)return;
 const r=motionFrames[Number($('frame').value)],pos=project(r.position_m);
 if(Math.abs(pos[2])>1e-9)return;
 const vector=motionIsVector?r.velocity_m_s:motion.axis.map(a=>a*r.velocity_m_s);
 const max=Math.max(...motionFrames.map(s=>motionIsVector?Math.hypot(...s.velocity_m_s):Math.abs(s.velocity_m_s)));
 const vx=vector.reduce((s,a,i)=>s+a*p.u[i],0),vy=vector.reduce((s,a,i)=>s+a*p.v[i],0);
 const speed=Math.hypot(vx,vy);
 if(max===0||speed<=Math.max(max*1e-12,1e-30))return;
 const L=Math.max(12,Math.min(54,54*Math.sqrt(speed/max))),dx=L*vx/speed,dy=-L*vy/speed;
 ctx.save();ctx.strokeStyle='#07877f';ctx.fillStyle='#07877f';ctx.lineWidth=3;
 ctx.beginPath();ctx.moveTo(X(pos[0]),Y(pos[1]));ctx.lineTo(X(pos[0])+dx,Y(pos[1])+dy);ctx.stroke();
 ctx.translate(X(pos[0])+dx,Y(pos[1])+dy);ctx.rotate(Math.atan2(dy,dx));
 ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(-9,-4);ctx.lineTo(-9,4);ctx.closePath();ctx.fill();ctx.restore();
}
function drawMotionGraph(canvasId,tracks){
 if(!motion)return;
 const canvas=$(canvasId),c=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
 const times=motion.samples.map(r=>r.time_s),last=times[times.length-1];
 const series=tracks.map(t=>motion.samples.map(r=>t.value(r)));
 const all=series.flat().concat([0]);let min=Math.min(...all),max=Math.max(...all);
 const gap=Math.max((max-min)*.10,Math.max(Math.abs(min),Math.abs(max))*1e-6,1e-20);min-=gap;max+=gap;
 const left=76,right=W-20,top=18,bottom=H-45;
 const X=t=>left+(right-left)*t/last,Y=v=>bottom-(bottom-top)*(v-min)/(max-min);
 c.clearRect(0,0,W,H);c.fillStyle='#fbfcfe';c.fillRect(0,0,W,H);
 c.font='12px system-ui';c.fillStyle='#51677b';c.strokeStyle='#d9e2eb';c.lineWidth=1;
 for(let k=0;k<=4;k++){
  let v=min+(max-min)*k/4,yy=Y(v);
  c.beginPath();c.moveTo(left,yy);c.lineTo(right,yy);c.stroke();
  c.textAlign='right';c.fillText(Number(v.toPrecision(3)).toString(),left-6,yy+4);
  const t=last*k/4;c.textAlign='center';c.fillText(Number((t*timeFactor).toPrecision(3)).toString(),X(t),H-25);
 }
 c.textAlign='center';c.fillText('Elapsed time ('+timeLabel+')',W/2,H-6);
 if(min<0&&max>0){c.strokeStyle='#a9b5c0';c.setLineDash([3,4]);c.beginPath();c.moveTo(left,Y(0));c.lineTo(right,Y(0));c.stroke();c.setLineDash([])}
 for(const e of motion.events){
  if(e.time_s>last)continue;
  c.strokeStyle='#b87740';c.setLineDash([2,5]);c.beginPath();c.moveTo(X(e.time_s),top);c.lineTo(X(e.time_s),bottom);c.stroke();c.setLineDash([]);
 }
 for(let k=0;k<tracks.length;k++){
  c.strokeStyle=tracks[k].color;c.lineWidth=k===2?2.5:2;c.beginPath();
  series[k].forEach((v,i)=>i?c.lineTo(X(times[i]),Y(v)):c.moveTo(X(times[i]),Y(v)));c.stroke();
  const row=motionFrames[Number($('frame').value)],v=tracks[k].value(row);
  c.fillStyle=tracks[k].color;c.beginPath();c.arc(X(row.time_s),Y(v),4.5,0,Math.PI*2);c.fill();
 }
 const t=motionFrames[Number($('frame').value)].time_s;
 c.strokeStyle='#273e57';c.setLineDash([3,4]);c.lineWidth=1;c.beginPath();c.moveTo(X(t),top);c.lineTo(X(t),bottom);c.stroke();c.setLineDash([]);
}
function drawMotionObservations(){
 if(!motion)return;
 const row=motionFrames[Number($('frame').value)];
 $('motion-clock').textContent='t = '+fmt(row.time_s*timeFactor)+' '+timeLabel;
 const vec=x=>'['+x.map(fmt).join(', ')+']';
 $('motion-summary').textContent=motionIsVector?'t = '+fmt(row.time_s*timeFactor)+' '+timeLabel+'  ·  displacement = '+vec(row.displacement_m)+' m  ·  v = '+vec(row.velocity_m_s)+' m/s  ·  a = '+vec(row.acceleration_m_s2)+' m/s²  ·  F = '+vec(row.force_n)+' N  ·  K = '+fmt(row.kinetic_energy_j)+' J  ·  U = '+fmt(row.interaction_energy_j)+' J  ·  energy drift = '+fmt(row.energy_drift_j)+' J':'t = '+fmt(row.time_s*timeFactor)+' '+timeLabel+'  ·  displacement = '+fmt(row.displacement_m)+' m  ·  v = '+fmt(row.velocity_m_s)+' m/s  ·  a = '+fmt(row.acceleration_m_s2)+' m/s²  ·  F = '+fmt(row.force_n)+' N  ·  K = '+fmt(row.kinetic_energy_j)+' J  ·  U = '+fmt(row.interaction_energy_j)+' J  ·  energy drift = '+fmt(row.energy_drift_j)+' J';
 if(prescribed)$('motion-summary').textContent='t = '+fmt(row.time_s*timeFactor)+' '+timeLabel+'  ·  r = '+vec(row.position_m)+' m  ·  v = '+vec(row.velocity_m_s)+' m/s  ·  E = '+vec(row.electric_field_v_m)+' V/m  ·  V = '+fmt(row.potential_v)+' V  ·  F=qE = '+vec(row.force_n)+' N  ·  K = '+fmt(row.kinetic_energy_j)+' J  ·  U=qV = '+fmt(row.potential_energy_j)+' J  ·  energy drift = '+fmt(row.energy_drift_j)+' J';
 const found=motion.events.filter(e=>e.time_s<=row.time_s+1e-14*Math.max(1,row.time_s));
 $('motion-event').textContent='Termination: '+motion.termination+(found.length?'  ·  Events: '+found.map(e=>e.kind+' at '+fmt(e.time_s*timeFactor)+' '+timeLabel).join('; '):'  ·  No events yet');
 const energyScale=motionEnergyScale;
 if(motionIsVector){
  const p=frame.plane,along=(a,b)=>a.reduce((sum,value,i)=>sum+value*b[i],0);
  // Axial graphs are always signed along the *physical* ring/disc axis,
  // independent of how the schematic slice is oriented on screen.
  drawMotionGraph('motion-position-chart',prescribed&&prescribed.profile_mode==='axis'?[{value:r=>along(r.displacement_m,prescribed.axis),color:'#1766a2'}]:[{value:r=>along(r.displacement_m,p.u),color:'#1766a2'},{value:r=>along(r.displacement_m,p.v),color:'#d07834'}]);
  drawMotionGraph('motion-velocity-chart',prescribed&&prescribed.profile_mode==='axis'?[{value:r=>along(r.velocity_m_s,prescribed.axis),color:'#1766a2'}]:[{value:r=>along(r.velocity_m_s,p.u),color:'#1766a2'},{value:r=>along(r.velocity_m_s,p.v),color:'#d07834'}]);
 }else{
  drawMotionGraph('motion-position-chart',[{value:r=>r.displacement_m,color:'#1766a2'}]);
  drawMotionGraph('motion-velocity-chart',[{value:r=>r.velocity_m_s,color:'#1766a2'}]);
 }
 drawMotionGraph('motion-energy-chart',[
  {value:r=>r.total_energy_j*energyScale,color:'#168875'},
  {value:r=>r.interaction_energy_j*energyScale,color:'#ca6a35'},
  {value:r=>r.kinetic_energy_j*energyScale,color:'#1965a5'}]);
 if(prescribed)drawPrescribedProfiles();
}
function drawSweepPlot(canvasId,key,scale,color){
 if(!sweep)return;
 const canvas=$(canvasId),c=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
 const samples=sweep.samples, values=samples.map(r=>r[key]*scale);
 const lo0=Math.min(...values,0),hi0=Math.max(...values,0),span=hi0-lo0;
 const pad=Math.max(span*.12,Math.max(Math.abs(lo0),Math.abs(hi0))*1e-6,1e-10),lo=lo0-pad,hi=hi0+pad;
 const left=67,right=W-18,top=20,bottom=H-48;
 const x=(s)=>left+(right-left)*(s/sweep.path_length_m);
 const y=(v)=>bottom-(bottom-top)*(v-lo)/(hi-lo);
 c.clearRect(0,0,W,H);c.fillStyle='#fbfcfe';c.fillRect(0,0,W,H);
 c.font='12px system-ui';c.fillStyle='#496074';c.strokeStyle='#d6dfe8';c.lineWidth=1;
 for(let i=0;i<=4;i++){
  const value=lo+(hi-lo)*i/4, yy=y(value);
  c.beginPath();c.moveTo(left,yy);c.lineTo(right,yy);c.stroke();
  c.textAlign='right';const displayed=Math.abs(value)<Math.max(Math.abs(lo),Math.abs(hi))*1e-10?0:value;c.fillText(Number(displayed.toPrecision(3)).toString(),left-7,yy+4);
 }
 c.textAlign='center';for(let i=0;i<=4;i++){
  const s=sweep.path_length_m*i/4;
  c.fillText(Number(s.toPrecision(3)).toString(),x(s),H-26);
 }
 c.fillText('Path position (m)',(left+right)/2,H-7);
 if(lo<0&&hi>0){c.strokeStyle='#a9b5c0';c.setLineDash([4,4]);c.beginPath();c.moveTo(left,y(0));c.lineTo(right,y(0));c.stroke();c.setLineDash([])}
 c.strokeStyle=color;c.lineWidth=2.5;c.beginPath();
 samples.forEach((r,i)=>i?c.lineTo(x(r.coordinate_m),y(values[i])):c.moveTo(x(r.coordinate_m),y(values[i])));c.stroke();
 const index=Number($('frame').value),current=samples[index],xx=x(current.coordinate_m),yy=y(values[index]);
 c.strokeStyle='#263e57';c.setLineDash([3,4]);c.lineWidth=1;c.beginPath();c.moveTo(xx,top);c.lineTo(xx,bottom);c.stroke();c.setLineDash([]);
 c.beginPath();c.arc(xx,yy,5,0,Math.PI*2);c.fillStyle=color;c.fill();
}
function drawSweepObservations(){
 if(!sweep)return;
 const r=sweep.samples[Number($('frame').value)];
 const magnitude=Math.hypot(...r.force_n),axis=[r.force_n[0]*sweep.direction[0]+r.force_n[1]*sweep.direction[1]+r.force_n[2]*sweep.direction[2]];
 $('force-summary').textContent='Path s = '+fmt(r.coordinate_m)+' m  ·  |F| = '+fmt(magnitude*1e6)+' µN  ·  F along path = '+fmt(axis[0]*1e6)+' µN  ·  U = '+fmt(r.energy_j*1e9)+' nJ';
 $('work-summary').textContent='External quasistatic work from the initial position: '+fmt(r.external_quasistatic_work_j*1e9)+' nJ; work by electric force: '+fmt(-r.external_quasistatic_work_j*1e9)+' nJ.';
 $('force-components').textContent='Force along path (µN): direct '+fmt(1e6*r.direct_force_n.reduce((v,f,i)=>v+f*sweep.direction[i],0))+'; induced '+fmt(1e6*r.induced_force_n.reduce((v,f,i)=>v+f*sweep.direction[i],0))+'; prescribed background '+fmt(1e6*r.background_force_n.reduce((v,f,i)=>v+f*sweep.direction[i],0))+'. Energy (nJ): direct '+fmt(r.energy_direct_j*1e9)+'; induced '+fmt(r.energy_induced_j*1e9)+'; background '+fmt(r.energy_background_j*1e9)+'.';
 const p=frame.plane,n=[p.u[1]*p.v[2]-p.u[2]*p.v[1],p.u[2]*p.v[0]-p.u[0]*p.v[2],p.u[0]*p.v[1]-p.u[1]*p.v[0]];
 const omitted=Math.abs(r.force_n.reduce((v,f,i)=>v+f*n[i],0));
 $('force-method').textContent=r.method+' · '+r.energy_reference+(omitted>Math.hypot(...r.force_n)*1e-6?' · Arrow shows in-slice projection; some force is out of plane.':'');
 drawSweepPlot('force-chart','force_parallel_n',1e6,'#7533a9');
 drawSweepPlot('energy-chart','energy_j',1e9,'#087b85');
}
function drawTrajectory(p,X,Y,project){
 if(!motionIsVector||!$('trajectory').checked)return;
 const points=motion.samples.map(row=>project(row.position_m));
 const lastIndex=motion.frame_sample_indices[Number($('frame').value)];
 const breaks=new Set(motion.trajectory_break_indices||[]);
 const path=(end)=>{ctx.beginPath();points.slice(0,end+1).forEach((q,i)=>
     i&&!breaks.has(i)?ctx.lineTo(X(q[0]),Y(q[1])):ctx.moveTo(X(q[0]),Y(q[1])));ctx.stroke()};
 ctx.save();ctx.lineWidth=2;ctx.lineCap='round';ctx.lineJoin='round';
 ctx.strokeStyle='#1965a5';ctx.globalAlpha=.44;ctx.setLineDash([5,5]);
 path(points.length-1);ctx.setLineDash([]);
 ctx.strokeStyle='#d17a29';ctx.globalAlpha=.95;ctx.lineWidth=3;
 path(lastIndex);
 if(breaks.size){ctx.fillStyle='#1965a5';for(const q of points){ctx.beginPath();ctx.arc(X(q[0]),Y(q[1]),2.5,0,2*Math.PI);ctx.fill()}}
 ctx.restore();
}

function drawPrescribedSources(p,X,Y,project){
 if(!prescribed)return;
 const c=ctx,origin=p.origin_m,u=p.u,v=p.v;
 const place=x=>project(x),dot=(a,b)=>a.reduce((s,z,i)=>s+z*b[i],0);
 const sign=q=>q>=0?'+':'−';
 const marker=(x,y,q,label)=>{
  c.beginPath();c.arc(X(x),Y(y),5,0,2*Math.PI);
  c.fillStyle=q>0?'#b83121':'#165ba3';c.fill();
  if(label){c.fillStyle='#243d52';c.font='bold 12px system-ui';c.fillText(sign(q)+' '+label,X(x)+8,Y(y)-7)}
 };
 c.save();c.lineWidth=2;
 prescribed.field.sources.forEach((src,index)=>{
  const kind=src.kind,q=src.charge_c||0;
  const annotation=prescribed.source_annotations&&prescribed.source_annotations[index];
  const tag=annotation?annotation.label:'S'+(index+1);
  if(kind==='UniformElectricField'){
   const E=src.field_v_m,ex=dot(E,u),ey=dot(E,v),n=Math.hypot(ex,ey);
   if(n===0)return;
   const a=p.x_range_m,b=p.y_range_m;
   for(let i=1;i<=3;i++)for(let j=1;j<=3;j++){
    const x=a[0]+i*(a[1]-a[0])/4,y=b[0]+j*(b[1]-b[0])/4;
    const dx=16*ex/n,dy=-16*ey/n;
    c.strokeStyle='#557ac2';c.fillStyle='#557ac2';c.lineWidth=1.6;
    c.beginPath();c.moveTo(X(x),Y(y));c.lineTo(X(x)+dx,Y(y)+dy);c.stroke();
    c.beginPath();c.moveTo(X(x)+dx,Y(y)+dy);c.lineTo(X(x)+dx-5*Math.cos(Math.atan2(dy,dx)-.55),Y(y)+dy-5*Math.sin(Math.atan2(dy,dx)-.55));c.lineTo(X(x)+dx-5*Math.cos(Math.atan2(dy,dx)+.55),Y(y)+dy-5*Math.sin(Math.atan2(dy,dx)+.55));c.closePath();c.fill();
   }
   return;
  }
  if(kind==='FixedPointField'){
   const point=place(src.position_m);if(Math.abs(point[2])<=1e-9)marker(point[0],point[1],q,tag);return;
  }
  if(kind==='UniformRodField'){
   // Only in newly certified mirror-rod models: omit true out-of-plane
   // sources rather than draw their misleading projection as an in-plane rod.
   if((prescribed.mirrored_rod_source_indices||[]).includes(index))return;
   const a=place(src.start_m),b=place(src.end_m);
   c.strokeStyle=q>0?'#ba5743':'#326bad';c.lineWidth=5;c.beginPath();
   c.moveTo(X(a[0]),Y(a[1]));c.lineTo(X(b[0]),Y(b[1]));c.stroke();
   c.fillStyle='#283b4e';c.font='12px system-ui';c.fillText(tag+' fixed rod',X((a[0]+b[0])/2)+7,Y((a[1]+b[1])/2)-7);return;
  }
  const center=place(src.center_m);
  if(kind==='UniformRingAxisField'||kind==='UniformDiskAxisField'){
   // Ring meridian intersections and disc diameter are PERPENDICULAR to
   // the physical symmetry axis, whether that axis is shown up or right.
   // No off-axis field/potential is sampled for this geometry-only drawing.
   const axialU=dot(src.axis,u),axialV=dot(src.axis,v);
   const norm=Math.hypot(axialU,axialV);
   const tx=-axialV/norm*src.radius_m,ty=axialU/norm*src.radius_m;
   const x=center[0],y=center[1];
   if(kind==='UniformRingAxisField'){
    marker(x+tx,y+ty,q,tag);marker(x-tx,y-ty,q,annotation?'':tag);
   }else{
    c.strokeStyle=q>0?'#b44e39':'#356dab';c.lineWidth=4;
    c.beginPath();c.moveTo(X(x-tx),Y(y-ty));c.lineTo(X(x+tx),Y(y+ty));c.stroke();
    c.fillStyle='#263a50';c.font='12px system-ui';c.fillText(tag+' disc',X(x)+7,Y(y)-8);
   }return;
  }
  if(kind==='UniformSphereField'||kind==='UniformShellField'){
   const radius=src.radius_m*Math.abs(X(1)-X(0));
   c.beginPath();c.arc(X(center[0]),Y(center[1]),radius,0,2*Math.PI);
   c.strokeStyle=q>0?'#bb6347':'#416da6';c.lineWidth=2.4;
   if(kind==='UniformSphereField'){c.fillStyle=q>0?'#de998535':'#7eacd035';c.fill()}
   c.stroke();c.fillStyle='#263a50';c.font='12px system-ui';c.fillText(tag,X(center[0])+radius+5,Y(center[1]));
  }
 });c.restore();
}
function drawAxialChart(id,key,color){
 const canvas=$(id),c=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
 const points=prescribed.profile_samples,valid=points.filter(x=>x[key]!==null);
 if(!valid.length)return;
 const values=valid.map(x=>x[key]).concat([0]);
 let lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.1,Math.max(Math.abs(hi),Math.abs(lo))*1e-6,1e-20);
 lo-=pad;hi+=pad;
 const left=76,right=W-20,top=18,bottom=H-45;
 const x0=points[0].coordinate_m,x1=points[points.length-1].coordinate_m;
 const X=x=>left+(right-left)*(x-x0)/(x1-x0),Y=y=>bottom-(bottom-top)*(y-lo)/(hi-lo);
 c.clearRect(0,0,W,H);c.fillStyle='#fbfcfe';c.fillRect(0,0,W,H);
 c.strokeStyle='#d9e2eb';c.fillStyle='#51677b';c.lineWidth=1;c.font='12px system-ui';
 for(let i=0;i<=4;i++){
  const yy=lo+(hi-lo)*i/4,z=x0+(x1-x0)*i/4;
  c.beginPath();c.moveTo(left,Y(yy));c.lineTo(right,Y(yy));c.stroke();
  c.textAlign='right';c.fillText(Number(yy.toPrecision(3)).toString(),left-7,Y(yy)+4);
  c.textAlign='center';c.fillText(Number(z.toPrecision(3)).toString(),X(z),H-25);
 }
 c.textAlign='center';c.fillText('Signed axial coordinate (m)',W/2,H-6);
 c.strokeStyle=color;c.lineWidth=2.5;c.beginPath();let connected=false;
 for(const row of points){
  if(row[key]===null){connected=false;continue}
  if(!connected)c.moveTo(X(row.coordinate_m),Y(row[key]));
  else c.lineTo(X(row.coordinate_m),Y(row[key]));connected=true;
 }c.stroke();
 const row=motionFrames[Number($('frame').value)],p=frame.plane;
 const z=row.position_m.reduce((s,a,i)=>s+(a-p.origin_m[i])*prescribed.axis[i],0);
 c.save();c.strokeStyle='#273e57';c.setLineDash([3,4]);
 c.beginPath();c.moveTo(X(z),top);c.lineTo(X(z),bottom);c.stroke();c.setLineDash([]);
 const value=key==='potential_v'?row.potential_v:row.electric_field_v_m.reduce((s,a,i)=>s+a*prescribed.axis[i],0);
 if(value!==null){c.fillStyle=color;c.beginPath();c.arc(X(z),Y(value),4.5,0,2*Math.PI);c.fill()}c.restore();
}
function drawPrescribedProfiles(){
 if(!prescribed)return;
 if(prescribed.profile_mode==='axis'){
  drawAxialChart('fixed-field-chart','field_parallel_v_m','#7a329a');
  drawAxialChart('fixed-potential-chart','potential_v','#13858a');
 }else{
  const p=frame.plane,along=(a,b)=>a.reduce((sum,value,i)=>sum+value*b[i],0);
  drawMotionGraph('fixed-field-chart',[
   {value:r=>along(r.electric_field_v_m,p.u),color:'#1766a2'},
   {value:r=>along(r.electric_field_v_m,p.v),color:'#d07834'}]);
  drawMotionGraph('fixed-potential-chart',[{value:r=>r.potential_v,color:'#13858a'}]);
 }
}

function drawScene(){
 const p=frame.plane,g=frame.grid,W=canvas.width,H=canvas.height,pad=46;
 const scale=Math.min((W-2*pad)/(p.x_range_m[1]-p.x_range_m[0]),(H-2*pad)/(p.y_range_m[1]-p.y_range_m[0]));
 const ox=(W-scale*(p.x_range_m[1]-p.x_range_m[0]))/2,oy=(H-scale*(p.y_range_m[1]-p.y_range_m[0]))/2;
 const X=x=>ox+(x-p.x_range_m[0])*scale,Y=y=>H-oy-(y-p.y_range_m[0])*scale;map={X,Y,scale,ox,oy};
 ctx.clearRect(0,0,W,H);ctx.fillStyle='#f9fbfd';ctx.fillRect(0,0,W,H);
 if(!prescribed&&$('heat').checked)drawHeatmap(W,H,p,ox,oy,scale);
 updateLineDensityLabel();
 ctx.strokeStyle='#d0dae4';ctx.lineWidth=1;ctx.setLineDash([3,5]);for(const z of [0]){ctx.beginPath();ctx.moveTo(X(z),oy);ctx.lineTo(X(z),H-oy);ctx.moveTo(ox,Y(z));ctx.lineTo(W-ox,Y(z));ctx.stroke()}ctx.setLineDash([]);
 if(!prescribed&&$('contours').checked){ctx.strokeStyle='#49677988';ctx.lineWidth=1;for(const c of frame.contours){
   ctx.strokeStyle=fixedStatic&&c.highlight===true?'#a22d74':'#49677988';
   ctx.lineWidth=fixedStatic&&c.highlight===true?3:1;
   ctx.beginPath();for(const seg of c.segments_m){ctx.moveTo(X(seg[0][0]),Y(seg[0][1]));ctx.lineTo(X(seg[1][0]),Y(seg[1][1]))}ctx.stroke()}}
 if(!prescribed&&$('lines').checked){ctx.strokeStyle='#183d56';ctx.fillStyle='#183d56';ctx.lineWidth=1.25;for(const l of shownFieldLines()){const q=l.points_m;if(q.length<2)continue;ctx.beginPath();q.forEach((v,i)=>i?ctx.lineTo(X(v[0]),Y(v[1])):ctx.moveTo(X(v[0]),Y(v[1])));ctx.stroke();const k=Math.floor((q.length-1)*.58),a=q[k],b=q[Math.min(k+1,q.length-1)];const angle=Math.atan2(Y(b[1])-Y(a[1]),X(b[0])-X(a[0]));ctx.save();ctx.translate(X(a[0]),Y(a[1]));ctx.rotate(angle);ctx.beginPath();ctx.moveTo(4,0);ctx.lineTo(-3,-2.8);ctx.lineTo(-3,2.8);ctx.closePath();ctx.fill();ctx.restore()}}
 for(const s of frame.geometry){
  if(!s.visible){
   if(s.kind==='plane'&&s.fills_metal){ctx.fillStyle='#afbdc9';ctx.fillRect(ox,oy,W-2*ox,H-2*oy)}
   continue;
  }
  if(s.kind==='plane'){
   // Clip the physical conducting half-space to the current view rectangle.
   const [px,py]=s.point_m,[nx,ny]=s.normal_xy;
   const xlo=p.x_range_m[0],xhi=p.x_range_m[1],ylo=p.y_range_m[0],yhi=p.y_range_m[1];
   const corners=[[xlo,ylo],[xhi,ylo],[xhi,yhi],[xlo,yhi]];
   const signed=q=>nx*(q[0]-px)+ny*(q[1]-py);
   let poly=corners;
   const clipped=[];
   for(let i=0;i<poly.length;i++){
    const a=poly[i],b=poly[(i+1)%poly.length],da=signed(a),db=signed(b);
    if(da<=0)clipped.push(a);
    if((da<0&&db>0)||(da>0&&db<0)){
     const t=da/(da-db);clipped.push([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]);
    }
   }
   if(clipped.length){ctx.beginPath();clipped.forEach((q,i)=>i?ctx.lineTo(X(q[0]),Y(q[1])):ctx.moveTo(X(q[0]),Y(q[1])));ctx.closePath();ctx.fillStyle='#afbdc9';ctx.fill()}
   const length=Math.hypot(xhi-xlo,yhi-ylo)*2,norm=Math.hypot(nx,ny),tx=-ny/norm,ty=nx/norm;
   ctx.save();ctx.beginPath();ctx.rect(ox,oy,W-2*ox,H-2*oy);ctx.clip();
   ctx.strokeStyle='#586d7f';ctx.lineWidth=2;ctx.beginPath();
   ctx.moveTo(X(px-length*tx),Y(py-length*ty));ctx.lineTo(X(px+length*tx),Y(py+length*ty));ctx.stroke();ctx.restore();
  }else if(s.kind==='multicavity_sphere'){
   const [x,y]=s.center_m;
   ctx.beginPath();
   ctx.arc(X(x),Y(y),s.outer_radius_m*scale,0,Math.PI*2);
   for(const cav of (s.cavities||[])){
    if(!cav.visible||cav.radius_m<=0)continue;
    const [cx,cy]=cav.center_m;
    ctx.moveTo(X(cx)+cav.radius_m*scale,Y(cy));
    ctx.arc(X(cx),Y(cy),cav.radius_m*scale,0,Math.PI*2,true);
   }
   ctx.fillStyle='#afbdc9';ctx.fill('evenodd');
   ctx.strokeStyle='#586d7f';ctx.lineWidth=1.25;
   ctx.beginPath();ctx.arc(X(x),Y(y),s.outer_radius_m*scale,0,Math.PI*2);ctx.stroke();
   for(const cav of (s.cavities||[])){
    if(!cav.visible||cav.radius_m<=0)continue;
    const [cx,cy]=cav.center_m;
    ctx.beginPath();ctx.arc(X(cx),Y(cy),cav.radius_m*scale,0,Math.PI*2);ctx.stroke();
   }
  }else if(s.kind==='thin_sphere'){
   const [x,y]=s.center_m;
   ctx.beginPath();ctx.arc(X(x),Y(y),s.radius_m*scale,0,Math.PI*2);
   ctx.strokeStyle='#586d7f';ctx.lineWidth=2;ctx.stroke();
  }else if(s.kind==='dielectric_interface'){
   const [x,y]=s.center_m;
   ctx.save();ctx.setLineDash([5,4]);ctx.strokeStyle='#0d7c75';ctx.lineWidth=1.5;
   ctx.beginPath();ctx.arc(X(x),Y(y),s.radius_m*scale,0,Math.PI*2);ctx.stroke();ctx.restore();
  }else{
   const [x,y]=s.center_m;ctx.beginPath();ctx.arc(X(x),Y(y),s.outer_radius_m*scale,0,Math.PI*2);
   if(s.inner_radius_m>0)ctx.arc(X(x),Y(y),s.inner_radius_m*scale,0,Math.PI*2,true);
   ctx.fillStyle='#afbdc9';ctx.fill('evenodd');ctx.strokeStyle='#586d7f';ctx.lineWidth=1;ctx.stroke();
  }
 }
 function project(v){const d=v.map((x,i)=>x-p.origin_m[i]);const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);const n=[p.u[1]*p.v[2]-p.u[2]*p.v[1],p.u[2]*p.v[0]-p.u[0]*p.v[2],p.u[0]*p.v[1]-p.u[1]*p.v[0]];return[dot(d,p.u),dot(d,p.v),dot(d,n)]}
 for(const m of frame.source_masks){const [x,y,h]=project(m.center_m);if(Math.abs(h)>=m.radius_m)continue;ctx.beginPath();ctx.arc(X(x),Y(y),Math.sqrt(m.radius_m*m.radius_m-h*h)*scale,0,Math.PI*2);ctx.fillStyle='#fff';ctx.fill();ctx.setLineDash([3,2]);ctx.strokeStyle='#7d8d9c';ctx.stroke();ctx.setLineDash([])}
 if(prescribed)drawPrescribedSources(p,X,Y,project);
 drawTrajectory(p,X,Y,project);
 function inMetal2D(x,y,shapes){
  for(const s of shapes){
   if(!s.visible){if(s.kind==='plane'&&s.fills_metal)return true;continue;}
   if(s.kind==='plane'){
    const [px,py]=s.point_m,[nx,ny]=s.normal_xy;
    if(nx*(x-px)+ny*(y-py)<=0)return true;
   }else if(s.kind==='multicavity_sphere'){
    const [cx,cy]=s.center_m,d=Math.hypot(x-cx,y-cy);
    if(d<=s.outer_radius_m){
     let inCav=false;
     for(const c of (s.cavities||[])){
      if(c.visible&&c.radius_m>0&&Math.hypot(x-c.center_m[0],y-c.center_m[1])<c.radius_m){inCav=true;break;}
     }
     if(!inCav)return true;
    }
   }else if(s.kind==='sphere'){
    const [cx,cy]=s.center_m,d=Math.hypot(x-cx,y-cy);
    if(d<=s.outer_radius_m&&!(s.inner_radius_m>0&&d<s.inner_radius_m))return true;
   }
  }
  return false;
 }
 function chargeOnSlice(q,f){
  const [x,y,h]=q.slice_position_m,fp=f.plane;
  const tol=Math.min(1e-10,1e-9*Math.min(fp.x_range_m[1]-fp.x_range_m[0],fp.y_range_m[1]-fp.y_range_m[0]));
  if(Math.abs(h)>tol)return false;
  if(h!==0&&inMetal2D(x,y,f.geometry))return false;
  return true;
 }
 for(const q of frame.charges){
  const [x,y,h]=q.slice_position_m;if(!chargeOnSlice(q,frame))continue;
  ctx.beginPath();
  if(heldMotion&&q.motion_role==='held')ctx.rect(X(x)-4,Y(y)-4,8,8);
  else ctx.arc(X(x),Y(y),4,0,Math.PI*2);
  ctx.fillStyle=q.charge_c>0?'#b83121':'#175ba3';ctx.fill();
  ctx.fillStyle='#10273a';ctx.font='bold 12px system-ui';
  const sign=q.charge_c>0?'+':'−';
  ctx.fillText(prescribed?sign+' test':heldMotion?sign+' q'+q.charge_index+' ('+q.motion_role+')':sign,X(x)+7,Y(y)-7);
 }
 forceArrow(p,X,Y,project);velocityArrow(p,X,Y,project);
 ctx.fillStyle='#f9fbfd';ctx.fillRect(0,0,W,oy-1);ctx.fillRect(0,H-oy+1,W,oy);ctx.fillRect(0,0,ox-1,H);ctx.fillRect(W-ox+1,0,ox,H);
 ctx.strokeStyle='#99acbc';ctx.strokeRect(ox,oy,W-2*ox,H-2*oy);ctx.fillStyle='#4c6274';ctx.font='12px system-ui';ctx.textAlign='center';
 for(let i=0;i<=4;i++){const x=p.x_range_m[0]+i*(p.x_range_m[1]-p.x_range_m[0])/4,y=p.y_range_m[0]+i*(p.y_range_m[1]-p.y_range_m[0])/4;ctx.fillText(x.toFixed(3),X(x),H-oy+18);ctx.textAlign='right';ctx.fillText(y.toFixed(3),ox-7,Y(y)+4);ctx.textAlign='center'}ctx.fillText('slice u (m)',W/2,H-7);ctx.save();ctx.translate(12,H/2);ctx.rotate(-Math.PI/2);ctx.fillText('slice v (m)',0,0);ctx.restore();ctx.textAlign='left';
}
function drawProfile(){
 const pc=$('profile'),c=pc.getContext('2d'),W=pc.width,H=pc.height;
 c.clearRect(0,0,W,H);
 const series=frame.profiles[Number($('density').value)];
 if(!series){$('method').textContent='Surface density unavailable for this state.';c.textAlign='left';c.fillStyle='#536a7e';c.font='12px system-ui';c.fillText('Surface-density API not available.',25,50);return}
 const isPlane=Array.isArray(series.coordinate_m);
 const xs=isPlane?series.coordinate_m:series.theta_rad;
 const left=xs[0],right=xs[xs.length-1],ys=series.sigma_c_per_m2.map(x=>x===null?null:x*1e9);
 const available=ys.filter(x=>x!==null);
 if(!available.length){$('method').textContent=series.method+' · no samples inside the numerical domain';c.textAlign='left';c.fillStyle='#536a7e';c.font='12px system-ui';c.fillText('No density samples in this view.',25,50);return}
 let lo=Math.min(0,...available),hi=Math.max(0,...available),span=hi-lo||1;lo-=.08*span;hi+=.08*span;
 const X=t=>64+(t-left)/(right-left)*(W-84),Y=v=>H-40-(v-lo)/(hi-lo)*(H-67);
 c.strokeStyle='#c5d1dc';c.beginPath();c.moveTo(64,20);c.lineTo(64,H-40);c.lineTo(W-20,H-40);c.stroke();
 c.font='11px system-ui';c.fillStyle='#536a7e';c.textAlign='right';
 for(let i=0;i<4;i++){const v=lo+i*(hi-lo)/3;c.fillText(v.toPrecision(3),58,Y(v)+4)}
 c.textAlign='center';for(let i=0;i<=4;i++){const x=left+i*(right-left)/4;
 c.fillText(isPlane?x.toPrecision(2):Math.round(x*180/Math.PI)+'°',X(x),H-22)}
 c.textAlign='left';c.fillText('σ  [nC/m²]',65,15);
 c.strokeStyle='#165884';c.lineWidth=2;c.beginPath();
 let connected=false;
 xs.forEach((x,i)=>{if(ys[i]===null){connected=false;return}if(connected)c.lineTo(X(x),Y(ys[i]));else c.moveTo(X(x),Y(ys[i]));connected=true});c.stroke();
 $('method').textContent=series.method+(isPlane?' · horizontal axis: signed distance (m)':'')+(available.length<ys.length?' · gaps: excluded samples':'');
}
function selectFrame(){frame=data.frames[Number($('frame').value)];resetProbe();$('case').textContent=frame.label;$('counter').textContent=(Number($('frame').value)+1)+' / '+data.frames.length;$('backend').textContent=frame.backend;$('conductors').replaceChildren();for(const q of frame.conductor_results){const tr=document.createElement('tr');for(const v of [q.name,fmt(q.potential_v),q.net_charge_c===null?'n/a':fmt(q.net_charge_c*1e9),q.inner_surface_charge_c===null?'n/a':fmt(q.inner_surface_charge_c*1e9),q.outer_surface_charge_c===null?'n/a':fmt(q.outer_surface_charge_c*1e9)])escText(tr,v,'td');$('conductors').appendChild(tr)}$('totals-note').textContent=frame.conductor_results_method||'Supplied solver conductor properties; provenance not specified.';$('density').replaceChildren();frame.profiles.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.conductor+' / '+s.surface;$('density').appendChild(o)});$('notes').replaceChildren();frame.notes.forEach(n=>escText($('notes'),n));if(!prescribed)escText($('notes'),'Trace terminations: '+Object.entries(frame.line_termination_counts||{}).map(([k,v])=>k+' '+v).join('; '));$('sources').replaceChildren();const inMetalInfo=(x,y,shapes)=>{for(const s of shapes){if(!s.visible){if(s.kind==='plane'&&s.fills_metal)return true;continue;}if(s.kind==='plane'){const [px,py]=s.point_m,[nx,ny]=s.normal_xy;if(nx*(x-px)+ny*(y-py)<=0)return true;}else if(s.kind==='multicavity_sphere'){const [cx,cy]=s.center_m,d=Math.hypot(x-cx,y-cy);if(d<=s.outer_radius_m){let inCav=false;for(const c of (s.cavities||[])){if(c.visible&&c.radius_m>0&&Math.hypot(x-c.center_m[0],y-c.center_m[1])<c.radius_m){inCav=true;break;}}if(!inCav)return true;}}else if(s.kind==='sphere'){const [cx,cy]=s.center_m,d=Math.hypot(x-cx,y-cy);if(d<=s.outer_radius_m&&!(s.inner_radius_m>0&&d<s.inner_radius_m))return true;}}return false;};const sliceTolInfo=Math.min(1e-10,1e-9*Math.min(frame.plane.x_range_m[1]-frame.plane.x_range_m[0],frame.plane.y_range_m[1]-frame.plane.y_range_m[0]));frame.charges.forEach(q=>{const [qx,qy,qh]=q.slice_position_m;const offSlice=Math.abs(qh)>sliceTolInfo||(qh!==0&&inMetalInfo(qx,qy,frame.geometry));escText($('sources'),(heldMotion?'q'+q.charge_index+' · '+q.motion_role+' · ':'')+fmt(q.charge_c*1e9)+' nC at ['+q.position_m.map(fmt).join(', ')+'] m'+(offSlice?' (outside this slice)':''));});frame.source_masks.forEach(m=>escText($('sources'),m.kind+': radius '+fmt(m.radius_m)+' m'));if(prescribed){prescribed.field.sources.forEach((s,i)=>{const a=prescribed.source_annotations&&prescribed.source_annotations[i];escText($('sources'),'Fixed source '+(i+1)+(a?' · '+a.label+' ['+a.id+']':'')+': '+s.kind+' · '+(s.charge_c===undefined?'prescribed E = ['+s.field_v_m.map(fmt).join(', ')+'] V/m':'charge '+fmt(s.charge_c*1e9)+' nC'));});escText($('sources'),'No conductor: the colored test particle is not included in any source field.')}drawScene();if(!prescribed)drawProfile();drawSweepObservations();drawMotionObservations()}
let motionPlaying=false,rafRequest=null,playClock=null,playStart=0;
function stopMotionPlayback(){
 motionPlaying=false;if(rafRequest!==null)cancelAnimationFrame(rafRequest);rafRequest=null;playClock=null;
 $('motion-play').textContent='Play';$('motion-play').setAttribute('aria-pressed','false');
}
function motionTick(now){
 if(!motionPlaying||!motion)return;
 if(playClock===null)playClock=now;
 const last=motionFrames[motionFrames.length-1].time_s;
 const speed=Number($('motion-speed').value);
 const goal=Math.min(last,playStart+(now-playClock)*last*speed/4000);
 let i=0;while(i+1<motionFrames.length&&motionFrames[i+1].time_s<=goal)i++;
 if(Number($('frame').value)!==i){$('frame').value=String(i);selectFrame()}
 if(goal>=last){$('frame').value=String(motionFrames.length-1);selectFrame();stopMotionPlayback();return}
 rafRequest=requestAnimationFrame(motionTick);
}
function startMotionPlayback(){
 if(!motion||motionPlaying)return;
 if(Number($('frame').value)===motionFrames.length-1){$('frame').value='0';selectFrame()}
 motionPlaying=true;playClock=null;playStart=motionFrames[Number($('frame').value)].time_s;
 $('motion-play').textContent='Pause';$('motion-play').setAttribute('aria-pressed','true');
 rafRequest=requestAnimationFrame(motionTick);
}
$('motion-play').addEventListener('click',()=>motionPlaying?stopMotionPlayback():startMotionPlayback());
$('motion-reset').addEventListener('click',()=>{stopMotionPlayback();$('frame').value='0';selectFrame()});
$('motion-speed').addEventListener('change',()=>{if(motionPlaying){stopMotionPlayback();startMotionPlayback()}});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopMotionPlayback()});
$('frame').addEventListener('input',()=>{stopMotionPlayback();selectFrame()});$('density').addEventListener('change',drawProfile);$('line-density').addEventListener('input',drawScene);$('force-arrow').addEventListener('change',drawScene);$('velocity-arrow').addEventListener('change',drawScene);$('trajectory').addEventListener('change',drawScene);for(const id of ['heat','contours','lines'])$(id).addEventListener('change',drawScene);
canvas.addEventListener('mousemove',e=>{if(prescribed)return;const rect=canvas.getBoundingClientRect(),px=(e.clientX-rect.left)*canvas.width/rect.width,py=(e.clientY-rect.top)*canvas.height/rect.height;const p=frame.plane,g=frame.grid;const x=p.x_range_m[0]+(px-map.ox)/map.scale,y=p.y_range_m[0]+(canvas.height-py-map.oy)/map.scale;const i=Math.round((x-g.x_m[0])/(g.x_m[1]-g.x_m[0])),j=Math.round((y-g.y_m[0])/(g.y_m[1]-g.y_m[0]));if(!frame||px<map.ox||px>canvas.width-map.ox||py<map.oy||py>canvas.height-map.oy||j<0||i<0||j>=g.y_m.length||i>=g.x_m.length){resetProbe();return;}const v=g.potential_v[j][i],f=g.electric_field_v_per_m[j][i];$('probe').textContent='u='+fmt(g.x_m[i])+' m   v='+fmt(g.y_m[j])+' m   '+g.region[j][i]+'\nV='+ (v===null?'masked':fmt(v)+' V')+'   |E|='+(f===null?'unavailable':fmt(Math.hypot(...f))+' V/m')});
canvas.addEventListener('mouseleave',resetProbe);
selectFrame();window.conductorViewer={frameCount:data.frames.length,schema:data.schema,mode:prescribed?'elapsed-time-prescribed':heldMotion?'elapsed-time-held-sources':motionIsVector?'elapsed-time-2d':motion?'elapsed-time':sweep?'position-sweep':'static',get playing(){return motionPlaying},get motionSampleCount(){return motion?motion.samples.length:0},get heatmapBuilds(){return heatmapBuilds}};
</script></body></html>'''
