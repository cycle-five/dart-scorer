"""Controls for the darts of a round, shared by the History page and the live page.

``ROUND_JS`` holds the decisions, with no DOM, so node can test it. ``FORMS_JS`` builds the
controls for one dart and the "add a missed dart" form; it needs ``ROUND_JS`` in front of it.
``FORMS_CSS`` is what those need of their own (with the page's ``--dim`` colour).
"""

ROUND_JS = r"""
// Which darts want the owner's eye: flagged ones, and ones clicked outside their recorded segment.
function toReview(d) { return Boolean(d.needs_review || d.click); }
function reviewCount(rounds) {
  return rounds.reduce((n, r) => n + r.darts.filter(toReview).length, 0);
}

// The add form's decisions, from what the page knows.
// f: picture (the round has one), last (the chosen place), live (darts in the round), shown (the
// stamp of the picture on screen or null), failed (it cannot be loaded), tick, sending.
function addPlan(f) {
  const loading = f.picture && f.last && !f.shown && !f.failed;
  let status = null, hint = null;
  if (f.picture) {
    if (loading) status = "loading the picture\u2026";
    else if (f.last && !f.shown) status = "the picture could not be loaded: the dart is added without it";
    if (!f.last) hint = "it will be labelled on the picture of the dart after it";
    else if (f.live >= 1) hint = "thrown before a dart that was scored? choose its place instead";
  }
  return {
    send: f.picture && f.last && f.tick ? f.shown : null,    // the stamp to save with the dart
    // not twice, and not while loading: the picture would be saved unseen or silently left out
    allowed: !f.sending && !(loading && f.tick),
    status, hint,
  };
}

// A segment in few letters, the rule of live.short_label: S20 "20", S_BULL "25", D_BULL "BULL".
function shortSegment(segment) {
  if (segment === "D_BULL") return "BULL";
  if (segment === "S_BULL") return "25";
  if (segment === "MISS") return "MISS";
  return segment.charAt(0) === "S" ? segment.slice(1) : segment;
}
"""

FORMS_JS = r"""
// host: el(tag, cls, text); post(key, path, body, done), a promise of whether it worked (done runs
// on success; the host shows the error under key, "d<dart>" or "r<round>"); render(); refresh(),
// a promise; renderSoon() (a picture has arrived); closeFix(dart); closeAdd(round);
// focus(key), the data-fk to focus after the next render (null: none).
// A form object holds what the owner has typed and chosen, so that a redraw loses nothing. The
// only state here is the rounds' pictures and what is being sent: any number of forms can be open.
function RoundForms(host) {
  const el = host.el;
  const sending = new Set();      // "d<dart>" / "r<round>": a second press does nothing
  const pictures = new Map();     // round id -> {stamp, shown: {stamp, img} or null, failed}

  function send(key, run) {
    if (sending.has(key)) return Promise.resolve(false);
    sending.add(key);
    let sent;
    try { sent = run(); } catch (e) { sending.delete(key); throw e; }
    return sent.finally(() => sending.delete(key));
  }
  function dartAction(dart, action, body, done) {
    const key = "d" + dart.id;
    return send(key, () => host.post(key, "/api/darts/" + dart.id + "/" + action, body, done));
  }
  const closing = dart => () => host.closeFix(dart);
  const right = dart => dartAction(dart, "confirm", {}, closing(dart));
  const notADart = dart => dartAction(dart, "delete", {}, closing(dart));
  const undelete = dart => dartAction(dart, "restore", {});
  const correct = (dart, text) => dartAction(dart, "correct", { segment: text }, closing(dart));

  function addDart(round, text, pos, picture) {
    const key = "r" + round.id;
    const body = { segment: text };
    if (pos !== "last") body.position = parseInt(pos, 10);
    if (picture) body.picture = picture;    // the stamp of the picture on screen
    return send(key, () =>
      host.post(key, "/api/rounds/" + round.id + "/darts", body, () => host.closeAdd(round))
        // refused: the picture may have moved on, and only a refresh shows the new one
        .then(ok => { if (!ok && picture) return host.refresh(); }));
  }

  function button(text, press) {
    const b = el("button", null, text);
    b.addEventListener("click", press);
    return b;
  }
  // A segment field: Enter submits what is in it, Escape closes the form.
  function field(form, key, submit, close) {
    const input = el("input");
    input.type = "text"; input.placeholder = "t20 d16 s5 sb db m";
    input.value = form.text; input.dataset.fk = key;
    input.autocomplete = "off"; input.spellcheck = false;
    input.addEventListener("input", () => { form.text = input.value; });
    input.addEventListener("keydown", ev => {
      if (ev.key === "Enter") { ev.preventDefault(); submit(); }
      else if (ev.key === "Escape") {
        ev.preventDefault(); close(); host.focus(null);
        host.render(); if (document.activeElement) document.activeElement.blur();
      }
    });
    return input;
  }

  const fixKey = dart => "edit-" + dart.id;
  const addKey = round => "add-" + round.id;

  // The controls for one dart; form is {text}. {use: false} leaves out "use <segment>", for a page
  // that offers the clicked segment elsewhere.
  function fix(dart, form, options) {
    const box = el("div", "rf-fix");
    const submit = () => { const t = input.value.trim(); if (t) correct(dart, t); };
    const input = field(form, fixKey(dart), submit, () => host.closeFix(dart));
    box.append(input, button("correct", submit), button("right", () => right(dart)),
               button("not a dart", () => notADart(dart)));
    if (dart.click && !(options && options.use === false)) {
      box.appendChild(button("use " + shortSegment(dart.click.segment),
                             () => correct(dart, dart.click.segment)));
    }
    return box;
  }

  // For a button inside a row that is clicked to open the dart.
  function restore(dart) {
    return button("restore", ev => { ev.stopPropagation(); undelete(dart); });
  }

  // The round's picture for its add form. The image on screen stays until the next one has
  // loaded, so a redraw neither flashes it nor fetches it again.
  function ensurePicture(round) {
    let p = pictures.get(round.id);
    if (!p) pictures.set(round.id, p = { stamp: null, shown: null, failed: false });
    const stamp = round.picture;
    if (p.stamp !== stamp) {
      p.stamp = stamp;
      p.failed = false;
      const img = new Image();
      img.alt = "the round's picture";
      img.onload = () => {
        if (p.stamp !== stamp) return;
        p.shown = { stamp, img };
        host.renderSoon();
      };
      img.onerror = () => {
        if (p.stamp !== stamp) return;
        p.shown = null; p.failed = true;
        host.renderSoon();
      };
      img.src = "/api/rounds/" + round.id + "/picture?v=" + stamp;
    }
    return p.shown;
  }

  // A new form object for add(), for when the owner opens the form.
  function openAdd(round) {
    const p = pictures.get(round.id);
    if (p && p.failed) p.stamp = null;     // try it again
    return { text: "", pos: "last", tick: true };
  }

  // The add form: form is {text, pos, tick}. The page decides whether the round has room.
  function add(round, form) {
    const live = round.darts.filter(d => d.status !== "deleted").length;
    const box = el("div", "rf-addform");
    const row = el("span", "rf-add");
    const input = field(form, addKey(round), () => submit(), () => host.closeAdd(round));
    const pos = el("select");
    pos.dataset.fk = "addpos-" + round.id;
    const opts = ["last"];
    for (let i = 1; i <= live + 1; i++) opts.push(String(i));
    for (const v of opts) {
      const o = el("option", null, v); o.value = v;
      if (v === form.pos) o.selected = true;
      pos.appendChild(o);
    }
    // off the selector (it holds back the redraws that bring a new picture) and back to the
    // segment, or the next keys would reach the page's own: s opens Stats, x deletes a dart
    pos.addEventListener("change", () => {
      form.pos = pos.value; pos.blur(); host.focus(addKey(round)); host.render();
    });
    const last = pos.value === "last" || parseInt(pos.value, 10) === live + 1;
    const shown = round.picture && last ? ensurePicture(round) : null;
    // what this form shows is fixed as it is built; the tick and a send in flight are read late
    const facts = { picture: !!round.picture, last, live, shown: shown ? shown.stamp : null,
                    failed: !!(pictures.get(round.id) || {}).failed };
    const plan = () => addPlan({ ...facts, tick: !!form.tick, sending: sending.has("r" + round.id) });
    let pic = null;
    if (round.picture) {
      const { status, hint } = plan();
      pic = el("div", "addpic");
      if (shown) {
        const tick = el("input");
        tick.type = "checkbox"; tick.checked = form.tick; tick.dataset.fk = "addtick-" + round.id;
        tick.addEventListener("change", () => { form.tick = tick.checked; });
        const label = el("label");
        label.append(tick, " this picture shows the dart");
        pic.append(shown.img, label);
      }
      for (const line of [status, hint]) if (line) pic.appendChild(el("div", null, line));
    }
    function submit() {
      const t = input.value.trim(), now = plan();
      if (t && now.allowed) addDart(round, t, pos.value, now.send);
    }
    const cancel = button("cancel", () => { host.closeAdd(round); host.render(); });
    row.append(input, pos, button("add", submit), cancel);
    box.appendChild(row);
    if (pic) box.appendChild(pic);
    return box;
  }

  return { fix, add, openAdd, restore, right, notADart, correct, undelete, fixKey, addKey };
}
"""

FORMS_CSS = r"""
.rf-fix, .rf-add { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: center; }
.rf-fix input, .rf-add input { width: 14ch; }
.addpic { max-width: 30rem; margin-top: 0.5rem; color: var(--dim); }
.addpic img { display: block; width: 100%; height: auto; border-radius: 3px; }
.addpic label { display: inline-block; padding-top: 0.3rem; color: var(--fg); cursor: pointer; }
"""
