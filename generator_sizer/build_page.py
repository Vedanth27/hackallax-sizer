"""Rebuild overview.html from figs/ and results.json.  Run after make_figures.py."""
import json, os, re
import model as M
H = M.HERE
R = json.load(open(os.path.join(H, "results.json")))
b, en = R["base"], R["base"]["energies_J"]
T, TC = R["torque"], R["torque"]["cases"]
A, S, H38 = R["air"], R["short"], R["hose38"]
N1, N2 = R["nozzle"]['1/4" ID hose (assumed)'], R["nozzle"]['3/8" ID hose']
r10 = lambda x: f"{round(x, -1):,.0f}"
schem = open(os.path.join(H, 'figs', '01_schematic.svg')).read().replace('<svg ', '<svg style="width:100%;min-width:680px;height:auto;display:block" ', 1)

def svg(name):
    s = open(os.path.join(H, "figs", name + ".svg")).read()
    s = re.sub(r"<\?xml.*?\?>|<!DOCTYPE.*?>", "", s, flags=re.S)
    s = re.sub(r'<svg([^>]*?) width="[^"]*" height="[^"]*"', r'<svg\1', s, count=1)
    return s.replace("<svg", '<svg preserveAspectRatio="xMidYMid meet" style="width:100%;height:auto;display:block"', 1)

def fig(name, cap):
    return f'<figure class="sheet">{svg(name)}<figcaption>{cap}</figcaption></figure>'

src = "measured curve" if os.path.exists(M.TURBINE_CSV) else f"assumed {M.ETA_TURB*100:.0f}% of ideal air power at best speed"
s = {x["eta"]: x for x in R["sensitivity"]}
evr = dict(zip(R["energy_vs_R"]["R"], R["energy_vs_R"]["kJ"]))
best = max(evr.values())
pct = lambda r: (evr[r] / best - 1) * 100
spread = max(abs(pct(r)) for r in (8, 10, 12, 14, 16))
sens_rows = "".join(
    f'<tr><td>{x["eta"]*100:.0f}%{" (base)" if x["eta"]==0.25 else ""}</td><td>{x["kJ"]:.1f} kJ</td><td>{x["peak"]:,.0f} W</td>'
    f'<td>{x["rpm0"]:,.0f}</td><td>{x["Vmax"]:.0f} V</td><td>{x["Imax"]:.1f} A</td><td>{x["Tmax"]:.1f} N·m</td><td>{x["Tstall"]:.0f} N·m</td></tr>' for x in R["sensitivity"])

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Electrical design brief</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700&display=swap" rel="stylesheet">
<style>
/* VOICE: an engineer's design review, clinical and exact.
   IDEA: a drawing sheet: every value has a reason printed beside it.
   PICTURE: the wiring schematic, then the plots that set each value.
   COLOUR and TYPE: white sheet, near-black ink, copper for the power path, blue for signals. IBM Plex Sans.
   LAYOUT: finding + key figures, schematic, then one section per decision. */
:root{{color-scheme:light dark;--bg:light-dark(#f4f5f7,#121418);--card:light-dark(#ffffff,#1b1e24);--ink:light-dark(#14181f,#e9eaec);--ink2:light-dark(#5a6270,#a2a8b3);--line:light-dark(#dfe2e7,#2c3038);--cu:#c2571a;--sig:#257de0}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 "IBM Plex Sans",system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(24px,4vw,56px) max(5vw,16px);max-width:1240px;margin:0 auto}}
header.band{{padding-bottom:12px}}
h1{{font-size:clamp(30px,4.4vw,46px);line-height:1.08;margin:0 0 14px;text-wrap:balance;font-weight:700}}
h2{{font-size:24px;line-height:1.2;margin:0 0 10px;text-wrap:balance}}
p{{max-width:70ch;margin:0 0 12px}}
.lede{{font-size:18px;color:var(--ink2);max-width:66ch}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:22px 0 6px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.kpi b{{display:block;font-size:clamp(24px,3vw,32px);line-height:1.1;white-space:nowrap}}
.kpi span{{color:var(--ink2);font-size:14px}}
.flag{{display:inline-block;margin-top:10px;padding:6px 12px;border-radius:8px;background:light-dark(#fff4e5,#3a2a14);color:light-dark(#7a4300,#ffcf8a);font-size:14px}}
.sheet{{margin:16px 0 8px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:clamp(8px,1.6vw,18px);color:#191919}}
.sheet figcaption{{font-size:14px;color:#5a6270;padding:8px 4px 0}}
.why{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:clamp(16px,3vw,40px);align-items:start;border-top:1px solid var(--line)}}
.why .sheet{{margin-top:0}}
@media(max-width:860px){{.why{{grid-template-columns:minmax(0,1fr)}}}}
table{{border-collapse:collapse;width:100%;background:var(--card);border-radius:10px;overflow:hidden;font-size:15px}}
th,td{{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-weight:600;color:var(--ink2);font-size:13.5px}}
td.n{{text-align:right;white-space:nowrap}}
.scroll{{overflow-x:auto}}
nav.scroll{{display:flex;gap:18px;white-space:nowrap;padding:10px max(5vw,16px);border-bottom:1px solid var(--line);background:var(--bg);font-size:15px}}
nav a{{color:var(--ink);text-decoration:none;border-bottom:2px solid transparent;padding:6px 0;flex:none}}nav a:hover{{border-color:var(--cu)}}
@media(min-width:900px){{nav.scroll{{position:sticky;top:0;z-index:2}}}}
.cu{{color:var(--cu);font-weight:600}}
ul{{padding-left:20px;max-width:70ch}}li{{margin:4px 0}}
code{{font-size:14px;background:var(--card);border:1px solid var(--line);padding:1px 5px;border-radius:5px;overflow-wrap:anywhere}}
small{{color:var(--ink2)}}
html{{scroll-padding-top:72px}}
@media(max-width:600px){{table{{font-size:13px}}.stack thead{{display:none}}.stack tr{{display:grid;padding-block:10px}}.stack td{{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}}.stack td::before{{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal;color:var(--ink2)}}.stack td:empty{{display:none}}}}
</style><script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script></head><body>
<header class="band">
<h1>One hard-wired 12 Ω resistor, a 2 hp generator near {r10(b['rpm0'])} rpm, and nothing that can fail open</h1>
<p class="lede">The electrical side turns turbine shaft power into scored energy in the load. Every value below was chosen to maximise 30 s energy from a {A['p0']:.0f} psig tank through a {A['hose_ft']:.0f} ft hose, while keeping the circuit as simple and robust as it can be.</p>
<div class="kpis">
<div class="kpi"><b>{b['energy_kJ']:.1f} kJ</b><span>predicted 30 s energy</span></div>
<div class="kpi"><b>{b['peak_1s_W']:,.0f} W</b><span>best 1 s power</span></div>
<div class="kpi"><b>{b['V0']:.0f} V · {b['I0']:.1f} A</b><span>at run start, {r10(b['rpm0'])} rpm</span></div>
<div class="kpi"><b>{R['chain']['gen_eff']*100:.0f}%</b><span>of generator shaft energy reaches the load</span></div>
<div class="kpi"><b>{T['op_max']:.1f} N·m</b><span>max running torque at the generator (limit 12)</span></div>
</div>
<span class="flag">Not measured yet: turbine performance ({src}) and the hose (assumed {A['hose_in']:.2g} in ID, {A['hose_ft']:.0f} ft, one 1/4 in industrial QD). The 12 Ω choice holds across all the cases below; the kJ numbers will move.</span>
</header>
<nav class="scroll"><a href="#circuit">Circuit</a><a href="#generator">Generator</a><a href="#load">Load 12 Ω</a><a href="#speed">Speed and gear</a><a href="#torque">12 N·m limit</a><a href="#simple">No switching</a><a href="#air">Air supply</a><a href="#run">The run</a><a href="#losses">Energy flow</a><a href="#sensitivity">Sensitivity</a><a href="#measure">Measurement</a><a href="#regen">Regenerate</a></nav>

<section class="band" id="circuit"><h2>The circuit</h2>
<p>Three parts carry power: the generator, a 10 A fuse and the resistor bank. The judges' logger connects across the load and does the scoring.</p>
<figure class="sheet"><div class="scroll">{schem}</div><figcaption>Copper lines carry power. Dashed blue: the judges' measurement, not part of our build.</figcaption></figure>
<div class="scroll"><table class="stack"><thead><tr><th>Part</th><th>Value</th><th>Why this value</th></tr></thead><tbody>
<tr><td>Generator</td><td>Baldor CDP3590, 2 hp, 180 V</td><td>Ties the 1 hp on energy and stays inside its ratings whatever the air supply turns out to be. See below.</td></tr>
<tr><td>Load</td><td>12 Ω = 4×10 Ω (2s2p) + 2×1 Ω</td><td>On the flat top of the energy curve (8 to 16 Ω all within {spread:.1f}%). Built exactly from the bank; each 10 Ω takes about 21% of the power, far under its 1 kW rating.</td></tr>
<tr><td>Fuse F1</td><td>10 A fast-acting, at the generator terminal</td><td>Peak current is {b['I0']:.1f} A ({max(x['Imax'] for x in R['sensitivity']):.1f} A with a 35% turbine) and there is no inrush, so 10 A only blows on a fault. A short at run-start speed would pull about {S['I']:.0f} A and {S['T']:.0f} N·m, far over the 12 N·m shaft limit, so the fuse must be fast and sit at the generator. A fuse, not a switch: the load must never open (the turbine would overspeed).</td></tr>
<tr><td>Wire</td><td>14 AWG, insulated lugs</td><td>Plenty for 5 A; 2 m of it loses under 1 W. Up to about 70 V DC: still no exposed terminals.</td></tr>
<tr><td>Logger terminals</td><td>two labelled, insulated studs across the 12 Ω</td><td>The judges' logger measures V there. Nothing of ours sits between the load and their probe.</td></tr>
<tr><td>Diode</td><td>none</td><td>P = V²/R does not care about polarity. A diode would waste about 1 V × 5 A.</td></tr>
</tbody></table></div></section>

<section class="band why" id="generator"><div><h2>Why the 2 hp Baldor</h2>
<p>The generator has two losses that pull in opposite directions: copper loss (I²R) falls as it spins faster, and no-load drag rises. With the hose limiting power to a few hundred watts, both Baldors deliver about the same energy.</p>
<ul><li><b>Baldor 2 hp</b>: about {r10(b['rpm0'])} rpm and {b['V0']:.0f} V at start, {b['V0']/180*100:.0f}% of its voltage rating.</li>
<li><b>Baldor 1 hp</b>: within 1% on energy at about 1,600 rpm and 48 V. But if the air supply turns out stronger (a 3/8 in hose, or the earlier 200 psig rules), it needs 100 V+, past its 90 V rating. The 2 hp covers every case.</li>
<li><b>Pittman 12/24 V</b>: rated about 46 W against a 280 W peak. They would overheat.</li></ul></div>
{fig('03_torque_speed','Each coloured line is the turbine at one moment of the run; the black line is what the generator plus 12 Ω asks for. Where they cross is where it runs. The whole map sits under the 12 N·m limit.')}</section>

<section class="band why" id="load"><div><h2>Why 12 Ω</h2>
<p>For each load value we re-optimised the gear ratio and simulated the whole 30 s blowdown. The curve is flat on top: 8 Ω gives {pct(8):+.1f}%, 10 Ω {pct(10):+.1f}%, 16 Ω {pct(16):+.1f}%, 33 Ω {pct(33):+.1f}%.</p>
<p>So the exact value matters far less than getting the gear ratio right for it. 12 Ω was chosen under the old 200 psig rules and is still within {abs(pct(12)):.1f}% of the best value under the new ones, so we keep it: it is built exactly from the bank and does not need to change when the air data does.</p></div>
{fig('04_energy_vs_load','30 s energy for each load, gear ratio re-optimised each time.')}</section>

<section class="band why" id="speed"><div><h2>Generator speed, and how to pick the gear ratio</h2>
<p>At the start-of-run power, total generator loss is lowest near {r10(R['loss_opt_rpm'])} rpm. Slower, copper loss climbs; faster, drag rises. Our run starts at {r10(b['rpm0'])} rpm, just above that minimum, and slows as the tank empties.</p>
<p>The gear ratio decides where on the turbine's curve we sit. The best ratio puts the turbine's free (no-load) speed at <span class="cu">{R['gear']['best_wf0']:,} rpm on the generator shaft</span>. So: <b>gear ratio = turbine free rpm at full pressure ÷ {R['gear']['best_wf0']:,}</b>. Measure the turbine's no-load speed on the real hose, divide, round to the nearest gear you can make.</p></div>
<div>{fig('05b_loss_vs_rpm','Generator losses at fixed output power.')}
{fig('05_gear_ratio','30 s energy with the 12 Ω load as the gear ratio changes.')}</div></section>

<section class="band why" id="torque"><div><h2>Staying under the 12 N·m shaft limit</h2>
<p><b>Running: safe.</b> The most the generator asks for is {T['op_max']:.1f} N·m, at the start of the run ({max(x['Tmax'] for x in R['sensitivity']):.1f} N·m with a 35% turbine).</p>
<p><b>Start-up: safe in the base case.</b> When full air hits a stopped rotor, the most the coupling can see is the turbine's stall torque: {TC['0.25']['stall']:.1f} N·m in the base case, under the limit even with a weightless turbine. With a 35% turbine it is {TC['0.35']['stall']:.1f} N·m; any turbine side heavier than {TC['0.35']['j_needed']*1e3:.1f} g·m² (seen at the generator shaft, J_turbine × ratio²) absorbs enough of that to stay under 12. The generator rotor is {T['J_gen']*1e3:.1f} g·m².</p>
<p><b>Faults are the real risk.</b> A short circuit would pull about {S['T']:.0f} N·m, hence the fast fuse at the generator. A seized turbine or gearbox is a mechanical question for the coupling design.</p></div>
<div>{fig('07_startup_torque','Peak coupling torque at start-up versus turbine-side inertia, for three turbine efficiencies.')}</div></section>

<section class="band" id="simple"><h2>Why no switched load or converter</h2>
<p>A perfectly tracking electronic load (MPPT) would gain only {R['mppt_gain']*100:.1f}% over the fixed 12 Ω with this air supply. It would add a converter that must work first time, and a way for the load to open, which lets the turbine overspeed. For a 30 s run judged partly on robustness and simplicity, one fixed resistor is the better trade.</p></section>

<section class="band why" id="air"><div><h2>The air supply now sets the ceiling</h2>
<p>Under the new rules the tank starts at {A['p0']:.0f} psig and feeds a {A['hose_ft']:.0f} ft flex hose. With an assumed {A['hose_in']:.2g} in ID hose, the turbine inlet sees about {A['p_in0']:.0f} psig and {A['mdot0']*1e3:.0f} g/s at the start: about {A['P_isen0']:,.0f} W of ideal air power.</p>
<p>The turbine nozzle area is now the biggest lever, and it is a mechanical choice: too small chokes the flow, too big lets the hose eat the pressure. For a 1/4 in hose the best total throat is about {N1['best_mm2']:.0f} mm²; for a 3/8 in hose about {N2['best_mm2']:.0f} mm², with {(N2['kJ']/N1['kJ']-1)*100:.0f}% more air energy. The electrical design does not change either way (a 3/8 in hose gives {H38['kJ']:.1f} kJ at {r10(H38['rpm0'])} rpm with the same 12 Ω).</p></div>
{fig('08_nozzle_air','Ideal air energy over 30 s reaching the turbine, versus nozzle throat area. Hose friction factor and fittings assumed.')}</section>

<section class="band" id="run"><h2>What the run should look like</h2>
<p>Voltage, current and power fall smoothly as the tank drops from {A['p0']:.0f} to about {b['p_end']:.0f} psig. Current and voltage stay far under the generator's 10 A and 180 V ratings. The shaded area is the scored energy.</p>
{fig('06_blowdown_VIP','Predicted traces over the 30 s blowdown. If the judges share their V(t), we overlay it on this.')}</section>

<section class="band" id="losses"><h2>Where the energy goes</h2>
<p>Most loss is upstream of the shaft, in the hose and turbine. The electrical side keeps {R['chain']['gen_eff']*100:.0f}% of what the generator receives and {R['chain']['shaft_to_load']*100:.0f}% of turbine shaft energy including the gearbox. At these low powers the generator's no-load drag is its largest loss.</p>
{fig('02_energy_flow','Energy over 30 s, from air through the hose to heat in the 12 Ω load.')}</section>

<section class="band" id="sensitivity"><h2>If the turbine is better or worse than assumed</h2>
<p>Same circuit and gear rule, three turbine efficiencies, all with the assumed 1/4 in hose. Every case stays inside the generator's ratings and the 12 N·m limit while running.</p>
<div class="scroll"><table><thead><tr><th>Turbine efficiency</th><th>30 s energy</th><th>Best 1 s</th><th>Start rpm</th><th>Max V</th><th>Max I</th><th>Running torque</th><th>Stall torque*</th></tr></thead><tbody>{sens_rows}</tbody></table></div><p><small>* Turbine stall torque at the generator shaft at full pressure: the most the coupling could see at start-up with a very light turbine.</small></p></section>

<section class="band" id="measure"><h2>The generator is also our dynamometer</h2>
<p>Because the generator constants are known, a voltage trace across the load gives the turbine's speed and torque directly: current I = V/RL, speed = (V + I·Rw + 2 V)/Ke, torque = Kt·I + 0.48 N·m. A bench test with a multimeter or scope on the load, or the judges' trace if they share it, maps the turbine's torque-speed curve with no extra sensors. That data replaces the assumed turbine curve above.</p></section>

<section class="band" id="regen"><h2>Regenerating these figures</h2>
<p>All numbers and plots come from <code>air.py</code> (tank, hose, QD, nozzle) and <code>model.py</code> (turbine, gearbox, generator, load). When the organisers' hose data arrives, edit <code>HOSE_ID</code>, <code>HOSE_LEN</code>, <code>QD_AREA</code> and <code>P0_TANK_PSIG</code> in <code>air.py</code>. For a measured turbine, save <code>turbine_curve.csv</code> (columns inlet_psig, turbine_rpm, torque_Nm; see the template) and set <code>GEAR_RATIO</code>. Then run <code>python make_figures.py</code> and <code>python build_page.py</code>.</p>
<p><small>Model: isothermal blowdown of a 15 gal tank from {A['p0']:.0f} psig; isothermal pipe flow in a {A['hose_ft']:.0f} ft × {A['hose_in']:.2g} in hose (friction factor 0.02, fittings K 1.5); 12 mm² QD; {A['nozzle']:.0f} mm² choked nozzle; linear turbine torque-speed line; 92% gearbox; 2 V brush drop; steady state each 0.1 s.</small></p></section>
</body></html>"""
open(os.path.join(H, "overview.html"), "w").write(html)
print("ok", len(html))
