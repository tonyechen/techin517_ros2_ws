const { useState, useEffect, useCallback } = React;

/* ------------------------------------------------------------------ *
 *  DATA  — pulled straight from the robot control screen + the menu
 * ------------------------------------------------------------------ */

const SPIRITS = [
  { key: "whiskey", label: "Whiskey" },
  { key: "vodka", label: "Vodka" },
  { key: "gin", label: "Gin" },
  { key: "tequila", label: "Tequila" },
];

const MIXERS = [
  { key: "coke", label: "Coke" },
  { key: "ginger_beer", label: "Ginger Beer" },
  { key: "orange_juice", label: "Orange Juice" },
  { key: "tonic_water", label: "Tonic Water" },
];

// readable ingredient names
const ING = {
  whiskey: "whiskey",
  vodka: "vodka",
  gin: "gin",
  tequila: "tequila",
  coke: "coke",
  ginger_beer: "ginger beer",
  orange_juice: "orange juice",
  tonic_water: "tonic water",
};

const SECTIONS = [
  {
    spirit: "WHISKEY",
    drinks: [
      {
        id: "whiskey_coke", no: "01", name: "Whiskey & Coke",
        recipe: ["whiskey", "coke"],
        desc: "Some things don\u2019t need explaining. Like old friends, it just works.",
      },
      {
        id: "whiskey_ginger", no: "02", name: "Whiskey Ginger",
        recipe: ["whiskey", "ginger_beer"],
        desc: "A slow burn. The ginger bites first, the whiskey lingers after.",
      },
    ],
  },
  {
    spirit: "VODKA",
    drinks: [
      {
        id: "moscow_mule", no: "03", name: "Moscow Mule",
        recipe: ["vodka", "ginger_beer"],
        desc: "Cold copper, sharp ginger, clean spirit. Best served before midnight.",
      },
      {
        id: "screwdriver", no: "04", name: "Screwdriver",
        recipe: ["vodka", "orange_juice"],
        desc: "Deceptively innocent. Tastes like morning, hits like night.",
      },
    ],
  },
  {
    spirit: "GIN",
    drinks: [
      {
        id: "gin_tonic", no: "05", name: "Gin & Tonic",
        recipe: ["gin", "tonic_water"],
        desc: "Bitter, botanical, precise. The drink of people who have opinions.",
      },
      {
        id: "gin_buck", no: "06", name: "Gin Buck",
        recipe: ["gin", "ginger_beer"],
        desc: "The underdog. Spice and citrus sparring quietly in the same glass.",
      },
    ],
  },
  {
    spirit: "TEQUILA",
    drinks: [
      {
        id: "tequila_tonic", no: "07", name: "Tequila & Tonic",
        recipe: ["tequila", "tonic_water"],
        desc: "Crisp and a little wild. Nobody expects it, everyone finishes it.",
      },
      {
        id: "tequila_sunrise", no: "08", name: "Tequila Sunrise",
        recipe: ["tequila", "orange_juice"],
        desc: "All the colors of a sky you stayed up to see. Gentle enough to fool you.",
      },
    ],
  },
];

const BIX = {
  id: "bix_cup", no: "??", name: "The Bix Cup",
  recipe: ["whiskey", "gin", "tequila", "vodka"],
  desc: "Not on the menu. Never was. Some say it tastes like a dare, others like a mistake. Order only if you\u2019re sure, or if you\u2019ve stopped being sure about things.",
};

const CAMERAS_INIT = [
  { key: "right", label: "Right wrist", state: "online" },
  { key: "left", label: "Left wrist", state: "online" },
  { key: "overhead", label: "Middle (overhead)", state: "offline" },
];

/* ==================================================================== *
 *  ROBOT HANDOFF  — everything the robot integration needs
 * --------------------------------------------------------------------
 *  1) INCOMING ORDER  (UI -> robot)
 *     When a user taps a drink or a single pour, the UI emits the order.
 *     Listen for it from your robot code, either way:
 *
 *       window.addEventListener("gle:order", (e) => handle(e.detail));
 *       // or:
 *       window.GLEonOrder = (order) => handle(order);
 *
 *     order = {
 *       type:   "cocktail" | "single" | "secret",
 *       id:     "whiskey_coke",          // stable id
 *       name:   "Whiskey & Coke",        // display name
 *       recipe: ["whiskey", "coke"],     // liquid tokens, in pour order
 *     }
 *
 *  2) PHASE STATUS  (robot -> UI)
 *     The loading overlay walks four phases, matched 1:1 to robot status.
 *     DEMO mode auto-advances on a timer. For the real robot, set
 *     ROBOT_DRIVE="live" below and drive it:
 *
 *       window.GLERobot.setPhase("grabbing")  // seeing|grabbing|pouring|tossing
 *       window.GLERobot.finish()              // dismiss overlay when served
 *
 *  3) CAMERA STATUS  (robot -> UI)   [see GLECameras, defined in App]
 *       window.GLECameras.setStatus("overhead", "online")  // online|offline|checking
 *       window.GLECameras.setAll({ right:"online", left:"online", overhead:"online" })
 * ==================================================================== */
const ROBOT_PHASES = [
  { key: "seeing", label: "Seeing" },
  { key: "grabbing", label: "Grabbing" },
  { key: "pouring", label: "Pouring" },
  { key: "tossing", label: "Tossing" },
];
const ROBOT_DRIVE = "live";        // "demo" | "live"
const PHASE_INTERVAL = 1150;       // ms per phase in demo mode

// Emit an order to the robot (custom event + optional callback).
function emitOrder(order) {
  try { window.dispatchEvent(new CustomEvent("gle:order", { detail: order })); } catch (e) {}
  if (typeof window.GLEonOrder === "function") {
    try { window.GLEonOrder(order); } catch (e) {}
  }
}

/* ------------------------------------------------------------------ *
 *  Illustration — loads illustrations/<id>.png, falls back to a
 *  striped placeholder so you can drop real assets in later.
 * ------------------------------------------------------------------ */
// As you upload art to /illustrations, add its id here and it appears.
// (Until listed, a tasteful placeholder shows — keeps the console clean.)
const READY_ILLOS = new Set([
  "whiskey_coke", "whiskey_ginger", "moscow_mule", "screwdriver",
  "gin_tonic", "gin_buck", "tequila_tonic", "tequila_sunrise", "bix_cup",
]);

function Illustration({ id, size = 54 }) {
  const [err, setErr] = useState(false);
  if (err || !READY_ILLOS.has(id)) {
    return (
      <div className="illo-ph" style={{ width: size, height: size }}>
        <span>{id.split("_")[0]}</span>
      </div>
    );
  }
  return (
    <img
      className="illo"
      src={`illustrations/${id}.png`}
      alt=""
      style={{ width: size, height: size }}
      onError={() => setErr(true)}
    />
  );
}

/* ------------------------------------------------------------------ *
 *  Cocktail card
 * ------------------------------------------------------------------ */
function DrinkCard({ drink, onMake, disabled, secret }) {
  return (
    <button
      className={`card ${secret ? "card-secret" : ""}`}
      disabled={disabled}
      onClick={() => onMake(drink)}
    >
      <div className="card-head">
        <span className="card-no">{drink.no}</span>
        <span className="card-name">{drink.name}</span>
        <span className="card-illo"><Illustration id={drink.id} size={drink.id === "gin_tonic" ? 68 : 58} /></span>
      </div>
      <p className="card-desc">{drink.desc}</p>
      {!secret && (
        <div className="card-recipe">
          {drink.recipe.map((r, i) => (
            <React.Fragment key={r}>
              {i > 0 && <span className="plus">+</span>}
              <span className="chip">{ING[r]}</span>
            </React.Fragment>
          ))}
        </div>
      )}
    </button>
  );
}

/* ------------------------------------------------------------------ *
 *  Camera row
 * ------------------------------------------------------------------ */
function CameraRow({ cam, onRefresh }) {
  const dotClass =
    cam.state === "online" ? "dot dot-on" :
    cam.state === "checking" ? "dot dot-check" : "dot dot-off";
  return (
    <div className="cam-row">
      <span className={dotClass} />
      <span className="cam-label">{cam.label}</span>
      <button className="cam-refresh" onClick={() => onRefresh(cam.key)}>
        {cam.state === "checking" ? "\u2026" : "Refresh"}
      </button>
    </div>
  );
}

/* ------------------------------------------------------------------ *
 *  Pour-single button
 * ------------------------------------------------------------------ */
function LiquidBtn({ liquid, kind, onPour, disabled }) {
  return (
    <button
      className={`liquid liquid-${kind}`}
      disabled={disabled}
      onClick={() => onPour(liquid)}
    >
      {liquid.label}
    </button>
  );
}

/* ------------------------------------------------------------------ *
 *  Mixing overlay (loading animation)
 * ------------------------------------------------------------------ */
function MixingOverlay({ job, onDone, bix }) {
  const [phase, setPhase] = useState(0);
  const [done, setDone] = useState(false);

  useEffect(() => {
    setPhase(0);
    setDone(false);

    // --- handoff API: let the real robot drive the phases ---
    window.GLERobot = {
      setPhase(p) {
        const i = typeof p === "number"
          ? p
          : ROBOT_PHASES.findIndex((x) => x.key === String(p).toLowerCase());
        if (i >= 0) { setPhase(i); setDone(false); }
      },
      finish() { setDone(true); setTimeout(onDone, 800); },
    };

    // --- demo driver: auto-walk the phases on a timer ---
    let id;
    if (ROBOT_DRIVE === "demo") {
      let i = 0;
      id = setInterval(() => {
        i += 1;
        if (i >= ROBOT_PHASES.length) {
          clearInterval(id);
          setDone(true);
          setTimeout(onDone, 850);
        } else {
          setPhase(i);
        }
      }, PHASE_INTERVAL);
    }

    return () => {
      if (id) clearInterval(id);
      if (window.GLERobot) delete window.GLERobot;
    };
  }, [job]);

  const pct = done ? 100 : (phase / ROBOT_PHASES.length) * 100;

  return (
    <div className={`overlay ${bix ? "overlay-bix" : ""}`}>
      <div className="overlay-card">
        {!job.single && (
          <div className="overlay-illo">
            <Illustration id={job.id} size={120} />
          </div>
        )}
        {!job.single && <div className="overlay-kicker">{bix ? "??" : job.no}</div>}
        <h2 className="overlay-title">{job.name}</h2>
        <div className="overlay-status">
          {done ? "Served. Enjoy." : `${ROBOT_PHASES[phase].label}\u2026`}
        </div>
        <div className="bar"><div className="bar-fill" style={{ width: `${pct}%` }} /></div>
        <div className="phases">
          {ROBOT_PHASES.map((p, i) => {
            const state = done || i < phase ? "phase-done"
              : i === phase ? "phase-active" : "";
            return (
              <div className={`phase ${state}`} key={p.key}>
                <span className="phase-dot" />
                <span className="phase-name">{p.label}</span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ *
 *  App
 * ------------------------------------------------------------------ */
function App() {
  const [cams, setCams] = useState(CAMERAS_INIT);
  const [job, setJob] = useState(null);     // active mixing job
  const [status, setStatus] = useState("Ready");
  const busy = !!job;

  const make = useCallback((drink, opts = {}) => {
    if (busy) return;
    const bix = !!opts.bix;
    emitOrder({
      type: bix ? "secret" : "cocktail",
      id: drink.id, name: drink.name, recipe: drink.recipe,
    });
    setStatus(`Making \u2014 ${drink.name}`);
    setJob({ ...drink, bix });
  }, [busy]);

  const pourSingle = useCallback((liquid) => {
    if (busy) return;
    const drink = {
      id: liquid.key, no: "\u00b7", name: liquid.label, recipe: [liquid.key],
    };
    emitOrder({ type: "single", id: liquid.key, name: liquid.label, recipe: [liquid.key] });
    setStatus(`Pouring \u2014 ${liquid.label}`);
    setJob({ ...drink, bix: false, single: true });
  }, [busy]);

  const finishJob = () => {
    setJob(null);
    setStatus("Ready");
  };

  const refreshCam = (key) => {
    setCams((cs) => cs.map((c) => c.key === key ? { ...c, state: "checking" } : c));
    setTimeout(() => {
      setCams((cs) => cs.map((c) => c.key === key ? { ...c, state: "online" } : c));
    }, 1300);
  };

  /* ---- handoff: real-time camera sync from the robot ----------------
   * The camera dots reflect these states: "online" (green), "offline"
   * (red), "checking" (amber pulse). To push live status from the robot:
   *
   *     window.GLECameras.setStatus("overhead", "online")
   *     window.GLECameras.setAll({ right:"online", left:"offline", overhead:"online" })
   *
   * (keys: right | left | overhead)
   * ------------------------------------------------------------------- */
  useEffect(() => {
    window.GLECameras = {
      setStatus(key, state) {
        setCams((cs) => cs.map((c) => c.key === key ? { ...c, state } : c));
      },
      setAll(map) {
        setCams((cs) => cs.map((c) => map[c.key] ? { ...c, state: map[c.key] } : c));
      },
    };
    return () => { delete window.GLECameras; };
  }, []);

  return (
    <div className="frame">
      <div className="frame-inner">
        <div className="sheet">

          {/* ---------------- Header ---------------- */}
          <header className="masthead">
            <h1 className="title">Global Liquor Exchange</h1>
          </header>

          {/* ---------------- Body: two columns ---------------- */}
          <div className="grid">

            {/* LEFT: cocktails */}
            <main className="menu-col">
              {SECTIONS.map((sec) => (
                <section className="spirit-group" key={sec.spirit}>
                  <div className="spirit-label">
                    <span className="sline" />
                    <h3>{sec.spirit}</h3>
                    <span className="sline" />
                  </div>
                  <div className="drink-row">
                    {sec.drinks.map((d) => (
                      <DrinkCard key={d.id} drink={d} onMake={make} disabled={busy} />
                    ))}
                  </div>
                </section>
              ))}

              {/* Off-menu: The Bix Cup */}
              <section className="spirit-group" key="offmenu">
                <div className="spirit-label spirit-label-secret">
                  <span className="sline" />
                  <h3>OFF&nbsp;MENU</h3>
                  <span className="sline" />
                </div>
                <div className="drink-row drink-row-single">
                  <DrinkCard
                    drink={BIX}
                    onMake={(d) => make(d, { bix: true })}
                    disabled={busy}
                    secret
                  />
                </div>
              </section>
            </main>

            {/* RIGHT: sidebar */}
            <aside className="side-col">

              <div className="panel-block">
                <div className="panel-label"><span className="sline" /><h3>CAMERAS</h3><span className="sline" /></div>
                <div className="panel">
                  <div className="cam-list">
                    {cams.map((c) => (
                      <CameraRow key={c.key} cam={c} onRefresh={refreshCam} />
                    ))}
                  </div>
                </div>
              </div>

              <div className="panel-block">
                <div className="panel-label"><span className="sline" /><h3>POUR SINGLE</h3><span className="sline" /></div>
                <div className="panel">
                  <div className="liquid-sub">Spirits</div>
                  <div className="liquid-grid">
                    {SPIRITS.map((l) => (
                      <LiquidBtn key={l.key} liquid={l} kind="spirit" onPour={pourSingle} disabled={busy} />
                    ))}
                  </div>
                  <div className="liquid-sub">Mixers</div>
                  <div className="liquid-grid">
                    {MIXERS.map((l) => (
                      <LiquidBtn key={l.key} liquid={l} kind="mixer" onPour={pourSingle} disabled={busy} />
                    ))}
                  </div>
                </div>
              </div>

              <div className={`statusbar ${busy ? "statusbar-busy" : ""}`}>
                <span className="status-dot" />
                <span className="status-text">{status}</span>
              </div>

            </aside>
          </div>

        </div>
      </div>

      {job && <MixingOverlay job={job} onDone={finishJob} bix={job.bix} />}
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
