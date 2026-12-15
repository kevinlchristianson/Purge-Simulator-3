# Purge Simulator: Using the App Well

A practical guide to the standalone app (`python app.py`): how to set up and run a job
with as few mistakes as possible, how to get good answers out of the assistant without
burning API credit, and what to check before a number goes to a client.

Everything here is based on how the app actually works today (main branch, October 2026).
Where a rule comes from a specific behavior in the code, the guide says so.
This guide is also the **Guide** tab in the app, so it's always one click away.

---

## 1. The one idea that saves the most money

**Only the assistant panel costs API credit. Everything else in the app is free.**

Importing files, the Job setup form, the Pre-run check, editing inputs, Run, the charts, the
Pipeline profile slider and every report export all run on your own computer. They never
call the Claude API. The USGS elevation lookup goes out to the internet, but it is a free
government service, not the Claude API.

So the cheapest, most reliable way to use the app is:

- **Do the routine work yourself with buttons**: import, answer the setup questions, run,
  look at the charts, export.
- **Use the assistant for judgment and for batches of work**: setting up a job from a
  description, explaining why a run behaves the way it does, comparing several options in
  one go, spotting problems you might miss.

---

## 2. Starting and stopping

1. Open PowerShell and go to the app folder:
   `cd C:\Users\kevin\Purge-Simulator-App`
2. Get the latest version: `git pull`
3. Start it: `python app.py`
   The app opens in your browser. The PowerShell window has to stay open while you work.
4. When you're done, click **Quit** in the app (or press Ctrl+C in PowerShell).

Things to know:

- **Quitting erases the assistant conversation.** The chat lives only in memory while the
  app runs. Anything worth keeping should go into the scenario's notes and be saved (see
  section 7). Refreshing the browser tab is fine; only Quit or closing PowerShell loses it.
- **Unsaved scenarios are lost on Quit too.** A freshly imported scenario is not saved until
  you click **Save** on the Overview tab (or **Save as…**). The header says "unsaved changes"
  while anything is unsaved.
- If `git pull` complains about local changes, don't force anything. Copy the message and
  ask in the project.

### Running from an external drive (portable mode)

The app can live on an external drive and go with you between computers. Put the app
folder on the drive and start it with **Purge Simulator.bat** (double-click it), or with
`python app.py --portable`. Your saved scenarios, reports and settings (API key, branding)
are then kept in a **PurgeSimData** folder next to the app, on the drive, instead of in
the computer's user folder. Once that folder exists, plain `python app.py` uses it too.

- The drive letter can be different on each computer; the app finds its data relative to
  itself.
- The computer still needs Python, unless you use the PurgeSimulator.exe build
  (`packaging\build_windows.bat`), which runs without Python. Copy the whole
  `dist\PurgeSimulator` folder to the drive; it already has its PurgeSimData folder.
- The API key is stored on the drive, so treat the drive like anything holding a password.
- Quit the app before unplugging the drive.

---

## 3. How the API is actually used (so you can control the cost)

This is what happens in the code (`purge_sim/app/assistant.py`) every time you press Send:

- **Each message starts a loop.** Claude reads your message, then calls the app's tools
  (read the scenario, change inputs, run, sweep, and so on). **Every tool step is another
  API call**, up to 25 per message. A simple question might be 1 or 2 calls; "set up this
  job and run it" is typically 4 to 8.
- **Every call resends the whole conversation so far.** The system instructions, the tool
  list, every earlier message and every earlier tool result go back to Claude each time.
  So a long conversation gets more expensive with every message, even if the new question
  is short.
- **Prompt caching softens this, but only for a few minutes.** The app marks the
  conversation for caching, so a repeated beginning of the conversation is billed at a much
  lower rate. The cache expires after about five minutes of no activity, so a conversation
  you come back to after lunch is billed at full price on the next message.
- **The assistant is set to think hard on every reply** (high effort, extended thinking).
  That is good for engineering judgment and wasteful for "what's the drive cap set to?"
  (which you can read on the Inputs tab for free).
- **Big tool results are big bills.** A run summary is small. A full time series (up to
  600 rows), a full-route pressure profile, or a long elevation sample is large, and it
  stays in the conversation and is resent with every later call.
- **Simulation time is free.** While a run or sweep is going, no tokens are being used;
  the assistant is just waiting on your computer.

### Habits that cut API usage

| Do this | Instead of this | Why |
|---|---|---|
| Click **New chat** when you switch to a different job or a different question | One endless conversation all day | Old messages are resent on every call |
| Put the whole job in one message: size, wall, grade, product, MOP basis, drive cap, launch/stop MP, where the liquid leaves, speeds | Drip-feeding one fact per message | One `set_job_setup` call instead of many rounds |
| Ask for a sweep: "compare drive caps of 450, 500, 550 and 600" | "Try 450." … "Now try 500." … | A sweep (up to 8 values) is one tool call and doesn't disturb your open scenario |
| Read the Charts, Overview and Pipeline profile tabs yourself | "Show me the pressure at every step" | Long tables go into the conversation and are resent |
| Ask focused questions: "Why does the speed drop at MP 18?" | "Tell me everything about this run" | Less reading, shorter answers |
| Use Run, Pre-run check and the form buttons yourself for routine changes | Asking the assistant to change one number and rerun | Buttons are free |
| Keep working in one sitting when you're mid-conversation | Leaving a conversation idle and coming back much later | The cache expires after about five minutes |
| If you hit "Stopped after 25 tool rounds", split the request into two | Repeating the same big request | It hit the per-message limit; repeating it pays again |

### Choosing the model

The model is set in **Settings** (default `claude-opus-5-5`). That default is the right choice
for job setup and for anything you'll rely on in a bid. If you are doing a long session of
routine "run this, compare that" work, you can switch to `claude-sonnet-5-5` in Settings,
which costs less per message, and switch back for setup and review. Don't put any other
model name in there unless you've been told it works; a wrong name shows "Model … wasn't
found".

### Errors you might see

- **"Add your Claude API key in Settings"**: no key yet. Paste it in Settings.
- **"The Claude API key was rejected"**: the key is wrong or was revoked.
- **"Couldn't reach the Claude API"**: internet, or an out-of-date install. Run
  `pip install -r requirements.txt` once in the app folder; that fixes the known cause.
- **"Rate limited"**: wait a minute and send again.

---

## 4. Setting up a new job: the reliable order

Follow these steps in order. Most mistakes come from doing them out of order.

### Step 1: Import the data

Click **Import data…** and leave the data type on **Detect automatically**. The app tells
these apart on its own:

- **Rosen ILI Excel**: elevation, per-joint MOP, pipe geometry, pump stations, check valves
  and BPCV are read from the file.
- **Point-by-point (PxP) pressure sheet** (operator format, e.g. P66 GL-09): same kind of
  data as an ILI.
- **Elevation profile**: KMZ/KML, GPSVisualizer TXT, plain milepost/elevation text, or a
  client Excel profile.

**KMZ / KML files open the Import setup page** before anything is created. It shows on a map
everything in the files: each line in its own color (dashed if it isn't part of the route),
a dot where two lines were joined (red if a gap over 100 ft was bridged), the two route ends,
and every named pin with its milepost. On it you:

- **Pick the pig launch, pig stop and hydraulic endpoint.** Each can be a pin, a route end,
  or a point you click on the line (**Pick on map**). Clicking a pin on the map offers the
  same three choices. Pins named Start / Launch(er) and End / Stop / Receiver are picked for
  you; with only a launch pin, the stop is the far end of the route (or the pin there).
- **Check the direction.** The box at the top says which way the purge runs (for example
  "Launcher → Reynolds Station, 38.89 mi, northwest to southeast"), and green arrows show it
  on the line. **Reverse purge direction** swaps the launch and stop. Mileposts always start
  at the end of the route behind the launch, whichever way the file draws the line.
- **Pick the lines.** Untick a line to leave it out of the route (a lateral, or a second
  pipeline in the same file). A ticked line that doesn't meet either end of the route is
  marked "not joined".
- **Pick the pins** that go on the scenario's map, and set the scenario's name, client and
  pipeline, and whether to look up (or check) elevations in USGS 3DEP.

**Create scenario** builds it exactly as shown and opens Job setup. A hydraulic endpoint
picked here shows up there as the Hydraulic Endpoint answer. Other files (ILI, PxP, TXT,
Excel) import directly, as before.

Alternatively, attach the file in the assistant panel with the 📎 button and describe the
job in the same message (see section 5). The import itself is still free; only the message
costs.

**Check right after importing** (open the Notes on the Overview tab):

- **Which format it detected.** If an ILI was read as a profile or vice versa, re-import with
  the data type picked by hand.
- **Where the elevation came from.** A KMZ with no elevations is looked up in USGS 3DEP at
  250 ft spacing (US only, needs internet). Look at the elevation line on the Overview tab
  for the number of points, how many were interpolated, and any warning flags (for example
  dead-flat stretches that may be a river or HDD crossing).
- **KMZs with several lines.** A pipeline KMZ is often drawn as several lines (one per
  section, meeting at stations). The import joins every line whose ends meet (within a mile)
  into one route, starting from the longest line in the direction it is drawn. The import
  notes list the lines joined, any gaps bridged, and any line left out (a lateral off the
  middle, or a separate pipeline). This lets you model the whole hydraulic system: for
  example, purge Belle Creek to Elk Creek with the Hydraulic Endpoint at Reno. Named pins in
  the KMZ (stations, valves) come in as **Map pins** at their mileposts, on the Map tab and
  as optional Purge Report rows. They are map-only; enter any that are pump stations, check
  valves, the launch or the pig stop in Job setup. **Add route from KMZ** on the Map tab
  uses the single line that fits the scenario's length when that fits better than the
  joined route.
- **Route direction.** KMZ routes are often drawn backwards. If MP 0 is at the wrong end, fix
  it with the first Job setup question, **Reverse Direction**, not by editing mileposts.
- **For a PxP sheet:** mileposts are the sheet's distance from the line's origin, so the
  purge may start well past MP 0. MOP is the sheet's MOP column, which can be lower than its
  MOP Limit column. The product is not set from the sheet's specific gravity; you still pick
  it.

### Step 2: Answer the Job setup questions

Open the **Job setup** tab. Answer everything you know, then click **Apply**.

- **Required:** pipe size, product, MOP. The app will not guess these.
- **Blank questions use a default.** Defaults marked **assumed** are typical values (for
  example standard wall thickness, the product library's SG and viscosity, 50 psig at
  tankage, a 3 mph target speed), not facts about this job. Every assumption is listed after Apply and written into the scenario notes.
  **Read that list and either confirm or answer each one.** An unconfirmed assumption is the
  most common source of a wrong result.
- **Hydraulic Endpoint (where the liquid really leaves the line).** If the pig stops at a
  block valve but the product keeps going to a tank farm or pump further on, give that
  milepost as the Hydraulic Endpoint, or tick **Profile endpoint** when it's the last milepost
  of the imported profile. The app then holds the right back pressure at the pig stop. Leaving
  it blank when the liquid does go further makes the purge look easier than it is (on Laurel
  the difference is about 400 psig vs 50 psig at the pig stop).
- **What receives the liquid** can be tankage, a pressurized receipt or a **Downstream Pump
  Station**. **Behavior** is **Modulating** (the default) or **Fixed Pressure**. Modulating
  means the endpoint holds the pressure you give and the client's SCADA raises it (a pump
  station slowing, a tank inlet valve pinching) whenever the pig would run over the maximum
  pig speed, by just enough to hold it there. **Maximum endpoint pressure** is the most it
  can hold; blank means the MOP at the pig stop. When even that isn't enough, the pig runs
  over max speed and every such step is flagged in the results ("over max speed"), along with
  how much the endpoint had to add. Fixed holds the pressure no matter what, so the pig
  overspeeds on steep descents and the run says so. This applies to whatever is nearest
  downstream of the pig: a running pump station's suction, the BPCV, or the tank inlet.
- **Fluid.** When you pick a product, the grey defaults in Specific gravity and Viscosity
  change to that product's library values (and SG follows an API gravity you type for a
  crude). Type a value only if the client gave you one.
- **Pig speed.** Blank speeds on a new job default to 3 mph target, 5 mph maximum and
  1.5 mph minimum (the maximum never drops below the target, the minimum never rises above it).
- **Volatile products** (butane, NGL): the delivery pressure must stay above vapor pressure +
  100 psi. The Pre-run check flags it if it doesn't.

### Step 3: Run the Pre-run check

Click **Pre-run check** (free, under a second). It tells you, before any simulation:

- the job type: speed-capped, drive-capped, friction-dominated, laminar, transitional,
  gravity-assisted, or pump/BPCV controlled. "Transitional" means the pig's speed range puts
  the flow between laminar and turbulent (Reynolds number 2,000 to 4,000), where friction is
  least certain: run a viscosity bracket rather than one value;
- the drive pressure needed at launch and at the worst point, compared with your drive cap,
  and what speed the cap allows there;
- the highest pack pressure that keeps every joint under MOP;
- the minimum N2 for pack-and-coast at target speed;
- downhill stretches steep enough to run away from the pig;
- whether the receiving end (pump suction, BPCV or tank inlet) can hold the pig at its maximum
  speed where gravity or a packed N2 column would push it faster: how much pressure it has to
  add, how much it can add, and where the pig will run over max speed if that isn't enough.
  This covers what the terrain and the plan fix in advance; what a lean run's N2 column adds
  on top (it can't shed pressure the moment a descent starts) only the run shows.

If the check says the target speed can't be held under the drive cap, fix that now (lower
the speed, or confirm a higher cap) instead of finding out after a long run.

### Step 4: Things the questions don't cover (Inputs tab)

Use the **Inputs** tab for:

- **Lines that change size.** The Job setup sets one uniform pipe size; then edit the pipe
  segments here.
- **Which detected stations really pump.** An ILI import marks pump stations and gives each
  a 30 psig suction default. Whether each one is a real pump, a BPCV, or nothing during the
  purge is still your call. This is the single biggest judgment the software can't make for
  you.
- **The BPCV and booster stations.**
- **The exit.** *exit behavior* (modulating or fixed), *exit pressure run psig* (the minimum
  the receiving end holds) and *exit max pressure psig* (the most it can rise to when it
  slows the pig; blank = the MOP at the pig stop). A scenario saved before the modulating
  exit may still carry the old taper / step / ramp schedule: the Inputs tab then shows its
  three extra fields with a yellow note, and the engine honors the schedule until you set
  *exit pressure behavior* to constant_run (or apply Job setup).

The **Infrastructure** lists (pump stations, check valves, booster stations, BPCV, pipe
segments) are editable tables. Click a list's name to open it, then:

- Type straight into a cell. A cell outlined in red is missing or not a number.
- **+ Add row** adds a blank row at the bottom; **✕** removes a row; **Sort by MP** puts the
  rows in milepost order.
- **Paste rows…** takes rows copied from Excel (or typed, one per line, values separated by
  tabs or commas) in the table's column order. Tick **Replace all rows** to swap the whole
  list, for example a pipe-size list from a spreadsheet.
- Nothing changes until you click that list's **Save**; **Discard** throws the edits away.
  The list shows "unsaved changes" until then.
- **Pump stations:** *Max suction* is the most a station can raise its suction to (slowing
  down) to hold the pig at max speed while it is the pig's exit; blank means the MOP at the
  station.
- **Booster stations:** a blank discharge, suction or flow uses the Booster spreads settings
  above. "Which boosters run" is either *the optimizer decides* or *only the ticked ones*,
  which adds a **Run** column to tick.
- **BPCV:** untick "This line has a BPCV" and Save to remove it. **Elevation from profile**
  fills in the ground elevation at the BPCV milepost from the scenario's profile.

> **Watch out:** clicking **Apply** on the Job setup tab again rebuilds the inputs from the
> answers. If you have split the pipe into several sizes on the Inputs tab, Apply puts it
> back to one uniform size (it warns you when it does). So finish the Job setup first, then
> make Inputs-tab edits, and re-check the pipe segments if you ever Apply the setup again.

### Step 5: Run

Click **Run**. Long routes can take a few minutes. Then read the **Overview** tab first.

---

### Step 6: Plan a steady injection rate

The engine's own controllers trim the nitrogen pump every few minutes, which is exact in
the model and impossible to run: a pump operator can't follow it and the LN2 supervisor
can't schedule tankers against it. After a run, press **Plan steady injection** on the
Overview tab (or ask the assistant). It takes the run's total N2 and injection time and
tries **one flat rate**; if that breaks a rule (slack line, MOP, venting, a stall, the
speed limits, a pressure cap holding the pump back, or a much slower purge), it tries two
rates, then three, then four, each the closest fit to how the run actually pumped, with a
little more or less N2 as fallbacks. The first schedule that passes every rule is the plan,
written out plainly, for example *5,700 SCFM for 9.2 h, then stop* or *3,300 SCFM for
0.3 h, then 2,100 SCFM for 3.3 h, then stop*. The plan's own run replaces the results so
you can look at it, and **Use this schedule in the scenario** writes it into the inputs
(`injection_schedule`, under N2 & injection), so Run and every report pump exactly that.
Clear the field to go back to the strategy's own pumping. If a scenario with a schedule
ever shows *held back* steps, a pressure limit stopped the pump from holding its rate
there: plan again.

---

## 5. Getting the most out of the assistant

### What it can and can't do

It can: list and open scenarios, read every input and the elevation/MOP data, answer the
Job setup questions, run the Pre-run check, change inputs, run the simulation, sweep one
input across up to 8 values, read results and the pressure profile at any moment, look up
pipe sizes and Barlow pressures, re-fetch elevation from USGS, and save a new scenario.

It can't (by design): overwrite a bundled or existing scenario, type in elevations or MOP
values, set a booster suction floor below 100 psi, or save unless you ask. Every edit it
makes goes through the same checks as the form, and it changes the same scenario you see
on screen.

### Write messages like a job ticket

Good first message for a new job (with the KMZ attached):

> 6 inch diesel line, pig launches at MP 0 and stops at the block valve at MP 22, but the
> diesel goes on to tankage at MP 31. Wall 0.280, X52. MOP 900 at all points. Drive capped
> at 500. Target 3 mph, lean strategy.

The assistant maps that onto the Job setup questions in one step, reports the assumptions
it had to make, runs the Pre-run check and then the simulation. Things it is told never to
do: invent pipe size, product or MOP, or invent elevations. If one is missing, it will ask.

### Good questions to ask

- "What kind of job is this, and what limits it?"
- "Why does the pig slow down between MP 18 and 22?"
- "Compare N2 budgets of 2.0, 2.5 and 3.0 MMSCF with pack-and-coast."
- "Where is the tightest MOP margin and how close does the run get?"
- "Which of the detected stations should really pump? Explain your reasoning."
- "Is there anything in this setup you'd question before I send it?"

### Things to watch for in its answers

- **Every number should come from a run in this conversation.** It is told to say which run
  or scenario a number came from, and to say when it is estimating. If it doesn't, ask.
- **Its classification of stations and job type is a recommendation, not a decision.** You
  make the final call.
- **It changes your open scenario.** Its edits show up on screen right away, unsaved. The
  sweep tool is the exception: sweeps leave the open scenario alone.
- **A new chat starts with no memory of earlier chats.** If a decision matters, it must be
  in the scenario notes (which the assistant reads) and saved.

---

## 6. Reading results: what must be zero

Open the **Overview** tab after every run. A clean run shows a green line: *No venting, no
slack-line risk, no MOP violations, pig never over max speed.* Anything else is listed in
red. The engineering rules behind these:

1. **N2 vented must be 0.** Venting is a last-resort safety net in the engine, never a plan.
   Any vented SCF means the drive or booster settings need fixing.
2. **Slack-line risk steps should be 0.** If not, the drive can't keep the liquid above its
   minimum pressure at those steps. Accepting slack line is a deliberate engineering decision
   (lowering the minimum liquid pressure with sign-off), never something to ignore.
3. **MOP violation steps must be 0.** Check the worst MOP margin and where it is.
4. **The run must complete.** "Did not complete" with a reason means the result is not a
   valid plan.
5. **Over max speed steps should be 0.** The receiving end (a running pump station's
   suction, the BPCV or the tank inlet) raises its pressure above its minimum to hold the
   pig at max speed; *Max exit pressure* shows how high it had to go. Steps over max speed
   mean it ran out of room (its maximum, by default the MOP there) or the exit is fixed. The
   flag says which and where. Either raise the maximum the endpoint can hold, lower the
   drive or pack pressure, or accept the overspeed knowingly.

Also check:

- **"Inputs changed since this run"** (yellow): the results on screen are from before your
  last edit. Run again before reading them.
- **Pig speed:** average and minimum against your target and minimum speed. On the Charts
  tab the speed chart draws the max speed line and a red dot on every step over it; the
  pressure chart adds a dotted *Exit minimum* line wherever the exit rose above it.
- **Booster plan:** which sites were used and why.
- **Charts tab, elevation:** tick *Show elevation profile on each chart* to add the ground
  elevation (ft) on a right-hand axis of every chart. On the milepost charts it is the profile
  along the route; on the time charts it is the ground under the pig at that moment. Each axis
  fits its own data, and the right-hand axes share the left axis's gridlines. The box stays
  ticked between runs. Dashed minor gridlines sit halfway between the major ones; time charts
  have a vertical gridline at every hour. On the profile charts the feet (head) axis is tied
  to the psig axis, so its labels sit on the psig gridlines.
- **Charts, second axis row:** under the mileposts, every milepost chart shows in brackets
  the elapsed time (hours) when the pig reached that milepost; under the hours, the time
  charts show the pig's milepost at that hour. Same on the client HTML page. The speed chart
  draws the max speed line only when the pig runs near it; otherwise the legend says it is
  above the chart, so slow jobs aren't squashed to the bottom.
- **Charts tab, Hydraulic grade line:** the whole route at one moment of the run, all in feet:
  ground elevation, the liquid hydraulic grade line ahead of the pig, the N2 pressure behind
  the pig shown as equivalent liquid head, and the MOP grade line (elevation + MOP as head).
  Drag the slider to move through the run. Where the HGL comes close to the ground the liquid
  pressure is low (slack-line risk); where it reaches the MOP line the pipe is at MOP. The
  head uses the run's fluid SG.
- **Pipeline profile tab:** scrub through the run and watch the N2 pressure, liquid pressure
  and MOP lines, especially over peaks and near pump stations. The right-hand axis carries
  the ground elevation and the hydraulic grade line ahead of the pig (dashed, in feet), so
  you can see where the HGL comes close to the ground.
- **Whole hydraulic system chart:** when the purge stops before the Hydraulic Endpoint (Job
  setup), the Pipeline profile, Map and Charts tabs, the client web page and the GIF show each
  moment twice: the purged segment, then the whole line from the launch out to the endpoint.
  The second chart marks the pig stop, draws the slack floor (dotted red) and names the lowest
  liquid pressure past the pig stop, so you can see whether a downstream high point slacks.
- **Map tab:** the route on a basemap with the pig's progress. A scenario needs route
  coordinates for this; the bundled client jobs don't have them yet, so add the job's KMZ
  once from the Map tab and save.

---

## 7. Saving, variants and reports

**The library** on the left is filed as **Client › Pipeline › Scenario**. Click a client to
open its pipelines, and a pipeline to see its scenarios; the app remembers which ones you
left open. Typing in **Filter** opens every group with a match. Scenarios you saved yourself
carry a small *mine* tag. Anything without a client or pipeline sits under **Unfiled**
(older saved files keep loading as they are; give them a client and pipeline and save to
file them).

**Deleting a scenario:** hover it in the library and click **✕ Delete**; the app asks
first. One of your own scenarios is moved to a `.deleted` folder inside your scenarios
folder (the library doesn't show it; move the file back out to restore it). A built-in
client-job scenario is never removed from disk, only hidden: *show again* at the bottom of
the library brings back every hidden one. If the scenario you delete is open, it stays open
as an unsaved scenario until you open another one.

**Name, client, pipeline, details and notes are edited at the top of the Overview tab.**
*Details* is the one line shown under the name in the library (for example
`500 psig cap, 3 mph`). Edits stay in the form until you click **Save** (or press
**Ctrl+S** anywhere in the app); **Revert** throws them away. What Save does is written next
to the button:

- **One of your own scenarios** is saved over its own file, even if you renamed it or moved
  it to another client or pipeline.
- **A built-in client-job scenario is never changed.** Save makes your own copy, filed under
  the client and pipeline in the form. If you already have a copy with that name there, the
  app asks before replacing it.
- **A freshly imported scenario** is saved as a new file the same way.

Use **Save as…** in the header to keep the current version and start a variant under a new
name.

- **Name variants by what changed**, e.g. `GL09 12in diesel 500psi cap 3mph`, and put the
  short version in Details.
- **Write the "why" into the notes** when you save: why that drive pressure, why that MOP
  basis, who confirmed the assumptions. The Job setup block in the notes is kept up to date
  automatically; your own reasoning is not.
- Saved scenarios go to `PurgeSimScenarios` in your home folder (shared with the older
  desktop app), or to `PurgeSimData\Scenarios` next to the app in portable mode, in a `Client\Pipeline` subfolder. Reports go to a new dated folder under
  `PurgeSimOutputs` every time, so earlier variants are never overwritten.
- **Reports tab, Download all reports (zip):** one click writes every deliverable for the
  run and downloads them as one zip: the client web page, both xlsx reports, the run log,
  the profile animation GIF and the scenario file that produced the run. Untick *Include
  the profile animation* when you want it fast (the GIF is the slowest part).
- **Client web page (html):** a single file the client opens in any browser, with no
  internet and nothing to install. It shows the headline results and any flags, a pipeline
  profile they can scrub or play through the run (N2 and liquid pressure, MOP, elevation,
  hydraulic grade line, pump station status), the four charts with hover readouts, the job
  basis, stations and valves (pump stations, check valves, block valves, the BPCV and the
  boosters that ran), and the Purge Report table, shown whole (no scroll box; its header row
  stays at the top as you scroll down). Two checkboxes above the charts add the elevation
  profile (right axis, ft; on the time charts it is the ground under the pig) and a vertical
  line at every station and valve (on the time charts, at the moment the pig passed it;
  hover a line for its name). It prints cleanly (Ctrl+P, or save as PDF), with the charts as
  they were last set.
  When the scenario has route coordinates (a KMZ import, or a route added on the Map tab),
  the page also has a **Map** section, like the app's Map tab: the route on a USGS topo or
  imagery basemap, purged in blue and liquid in green, with the launch, pig stop, hydraulic
  endpoint, stations, valves and map pins. Its slider and Play button move the same moment
  as the pipeline profile, the line can be colored by ground elevation or pressure as a
  percent of MOP, and hovering (or tapping) the line reads out the milepost, ground
  elevation and pressure there. The map itself is built into the file; only the basemap
  needs the internet (pick *None* offline). A phone mail preview that runs no scripts shows
  a still drawing of the route at the opening moment instead.
  Your scenario notes are **left off** unless you tick *Put the scenario notes on the client
  web page*, because notes often carry internal tender reasoning.
- **Purge Report:** the table in the client xlsx and on the client web page has one row
  for every quarter mile the pig travels. *Miles* counts from 0 at the launch, not the
  milepost in the PxP or tally. Tick *Add a row at each valve, AGM, aerial marker, crossing
  and station* on the Reports tab to slot those in at their own positions, named in a
  *Feature* column (they come from the ILI or PxP import). On the client web page the
  client can also show or hide those rows with a checkbox above the table. When the
  receiving end had to hold pressure during the run (or the pig ran over max speed), the
  table gains an *Endpoint Pressure (psi)* column, the pressure it holds at each row, and
  the speed cell is shaded orange on the rows where the pig ran over its maximum. The full
  technical report always carries *Exit Pressure*, *Endpoint Added* and *Over Max Speed*.
- **One at a time:** *Client web page*, *Client report* (Purge Report table + charts, xlsx)
  for the client, *Full technical report* (7 sheets) for your own record, *Run log*, and the
  *Profile animation* GIF.
- Exports describe the latest run, using the inputs it was run with, even if you edited
  the scenario since. Check the yellow "Inputs changed" warning is gone before exporting
  if you want your edits in the reports.
- **Branding:** *Settings > Branding* picks the company shown in the app header, on the
  client web page and in the xlsx title and header colors: EnerMech (the default), Plain
  (no logo or company name), or Custom (your company name, three colors and a PNG, JPG or
  SVG logo). It is saved on this computer and applies to every export from then on; reports
  already written keep the branding they were made with.

---

## 8. Before a number goes to a client

- [ ] Pipe size, wall, grade, product and MOP basis are confirmed, not assumed.
- [ ] Every item in the Job setup assumptions list was confirmed or answered.
- [ ] Route direction is right (MP 0 is the launch end).
- [ ] The Hydraulic Endpoint is right: pig stop vs where the product actually leaves.
- [ ] Elevation source checked; interpolated gaps and flat stretches looked at.
- [ ] Station roles (pump / BPCV / nothing) are your decision, not the import default.
- [ ] Pre-run check job type makes sense for the line.
- [ ] Run completed with 0 vented, 0 slack-line steps, 0 MOP violations.
- [ ] Results are from the current inputs (no "Inputs changed" warning).
- [ ] Scenario saved under a new name with the reasoning in its notes.
- [ ] Reports exported from that saved run.

---

## 9. Known limitations to keep in mind

- **Bundled scenarios may not reproduce earlier deliverables exactly.** Several of the
  regression baselines don't match what the current code produces, most likely because
  earlier runs used engine changes that were never committed. Don't assume rerunning a
  bundled job gives the numbers you sent before; compare against the delivered report.
- **Drive vs. pump-held pressure in the profile chart.** The pig solver uses simpler exit
  hydraulics than the displayed station pressures, so the N2/liquid interface can sit below
  the pump-held line on the chart. This is a known open engine item.
- **The Laurel and GL-08 scenarios** carry a liquid exit past the pig stop that the engine
  doesn't read yet. If you reuse them, set the Hydraulic Endpoint through Job setup.
- **Elevation lookup is US only.**
- **Station classification and the final strategy** (lean vs pack-and-coast, booster
  plan) are still engineering judgment. The app and assistant help you make the call; they
  don't make it.
