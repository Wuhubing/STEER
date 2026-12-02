"""Render gate (G3 + G6 interaction): load site/dist/index.html offline from file:// in headless Chromium.

    python tools/render_check.py                      # 5 viewports, full interaction path, screenshots
    python tools/render_check.py --viewports 390x844  # subset
    python tools/render_check.py --no-shots           # skip screenshots

Needs Playwright for Python (`pip install playwright && playwright install chromium`); it is a maintainer tool and
not part of the CPU test suite. Every request that is not file:// is aborted and counted.

Per viewport it checks:
    * body[data-ready=1]; 0 console errors; 0 uncaught page errors; 0 blocked external requests;
    * no page-level horizontal overflow (documentElement.scrollWidth <= innerWidth) — scroll containers such as the
      Slot Market canvas wrapper may scroll internally;
    * no clipped text (labels, buttons, headings, table cells, readouts whose text is cut by overflow:hidden, and
      no visible element sticking out past the viewport unless it sits in a horizontal scroll container);
    * the interaction path: hero play/pause; Two Views B=192 / B=256, Selected-only lens, Qwen3-8B (lazy data/8b.js);
      Slot Market 0.6B (28 layers) / 8B (36 layers), play, every β, conservation bar and live pool-z label;
      Budget Sweep slider; "When does it pay?" s slider to an unmeasured value (greyed 'not measured') and the
      8B KV-slot bytes panel;
    * G1b wording scan (tools/check_claims.lint_text) of the rendered innerText after the interactions.
Screenshots go to site/build_screenshots/ (gitignored).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import check_claims  # noqa: E402

PAGE = ROOT / "site" / "dist" / "index.html"
SHOTS = ROOT / "site" / "build_screenshots"
VIEWPORTS = [(1280, 800), (1440, 900), (1920, 1080), (2560, 1440), (390, 844)]

# text-bearing elements whose content must not be cut off
CLIP_JS = r"""
() => {
  const sel = 'button, label, h1, h2, h3, th, td, .lbl, .label-strip, .k, .v, .counter span, .status, .readout,' +
              ' .na, .note, .honest, .authors, .legend, .mono, figcaption, .conserve span, p';
  const out = [];
  const vw = window.innerWidth;
  const inScroller = (el) => {
    for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
      const ox = getComputedStyle(a).overflowX;
      if ((ox === 'auto' || ox === 'scroll') && a.scrollWidth > a.clientWidth) return true;
    }
    return false;
  };
  const visible = (el) => {
    if (el.closest('[hidden]')) return false;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return false;
    const cs = getComputedStyle(el);
    return cs.visibility !== 'hidden' && cs.display !== 'none';
  };
  for (const el of document.querySelectorAll(sel)) {
    if (!visible(el) || !el.textContent.trim()) continue;
    const cs = getComputedStyle(el);
    const desc = (el.id ? '#' + el.id : el.tagName.toLowerCase() + (el.className ? '.' + String(el.className).split(' ')[0] : ''))
                 + ' "' + el.textContent.trim().slice(0, 50) + '"';
    if ((cs.overflowX === 'hidden' || cs.overflowX === 'clip' || cs.textOverflow === 'ellipsis')
        && el.scrollWidth > el.clientWidth + 1) out.push('clipped-x ' + desc);
    if ((cs.overflowY === 'hidden' || cs.overflowY === 'clip') && el.scrollHeight > el.clientHeight + 1
        && cs.whiteSpace !== 'nowrap') out.push('clipped-y ' + desc);
    const r = el.getBoundingClientRect();
    if ((r.right > vw + 1 || r.left < -1) && !inScroller(el)) out.push(`off-viewport(${Math.round(r.left)}..${Math.round(r.right)} of ${vw}) ` + desc);
  }
  // SVG chart text must stay inside its own viewBox (otherwise the svg clips it)
  for (const svg of document.querySelectorAll('svg.chart, svg[viewBox]')) {
    if (!visible(svg) || !svg.viewBox || !svg.viewBox.baseVal) continue;
    const vb = svg.viewBox.baseVal;
    if (!vb.width) continue;
    for (const t of svg.querySelectorAll('text')) {
      if (!t.textContent.trim()) continue;
      let b; try { b = t.getBBox(); } catch (e) { continue; }
      if (b.width === 0) continue;
      if (b.x < vb.x - 1 || b.x + b.width > vb.x + vb.width + 1 || b.y < vb.y - 1 || b.y + b.height > vb.y + vb.height + 1)
        out.push(`svg-text-clipped #${svg.id} "${t.textContent.trim().slice(0, 30)}" (${Math.round(b.x)}..${Math.round(b.x + b.width)} of ${vb.width})`);
    }
  }
  return [...new Set(out)];
}
"""


class Fail(Exception):
    pass


def run_viewport(browser, w, h, shots):
    errs, page_errs, blocked, local = [], [], [], []
    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1 if w > 2000 else 2,
                              is_mobile=w < 600, has_touch=w < 600)

    def route(r):
        if r.request.url.startswith("file://"):
            local.append(r.request.url.rsplit("/", 2)[-2:])
            return r.continue_()
        blocked.append(r.request.url)
        return r.abort()

    ctx.route("**/*", route)
    page = ctx.new_page()
    page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: page_errs.append(str(e)))
    tag = f"{w}x{h}"
    problems, notes = [], []

    def check(cond, msg):
        if not cond:
            problems.append(msg)

    def layout(stage):
        sw = page.evaluate("() => [document.documentElement.scrollWidth, window.innerWidth]")
        check(sw[0] <= sw[1], f"[{stage}] page horizontal overflow: scrollWidth {sw[0]} > innerWidth {sw[1]}")
        for c in page.evaluate(CLIP_JS):
            problems.append(f"[{stage}] {c}")

    def shot(name, locator=None):
        if not shots:
            return
        SHOTS.mkdir(parents=True, exist_ok=True)
        p = SHOTS / f"{tag}_{name}.png"
        if locator is None:
            page.screenshot(path=str(p), full_page=True)
        else:  # hide the sticky top bar so it does not cover the top of element shots
            page.evaluate("() => document.querySelectorAll('.topbar').forEach(e => e.style.visibility = 'hidden')")
            locator.scroll_into_view_if_needed()
            locator.screenshot(path=str(p))
            page.evaluate("() => document.querySelectorAll('.topbar').forEach(e => e.style.visibility = '')")

    def click(sel):
        loc = page.locator(sel).first
        loc.scroll_into_view_if_needed()
        loc.click()

    def set_range(sel, v):
        page.eval_on_selector(sel, "(el, v) => { el.value = String(v); el.dispatchEvent(new Event('input', {bubbles: true}));"
                                   " el.dispatchEvent(new Event('change', {bubbles: true})); }", v)

    def text(sel):
        return page.locator(sel).first.inner_text()

    t0 = time.time()
    page.goto(PAGE.as_uri())
    page.wait_for_selector('body[data-ready="1"]', timeout=60000)
    notes.append(f"ready in {time.time() - t0:.1f}s")
    page.wait_for_timeout(400)
    layout("load")
    shot("full_load")

    # ---- hero play / pause
    lab0 = page.get_attribute("#hero-play", "aria-label")
    click("#hero-play")
    lab1 = page.get_attribute("#hero-play", "aria-label")
    click("#hero-play")
    lab2 = page.get_attribute("#hero-play", "aria-label")
    check(lab0 != lab1 and lab2 == lab0, f"hero play/pause does not toggle ({lab0} -> {lab1} -> {lab2})")
    check("Loading" not in text("#hero-cap"), "hero caption still loading")
    shot("hero", page.locator(".hero, figure").first)

    # ---- Two Views
    click("#tab-views")
    for b in ("192", "256"):
        click(f'#tv-budget button[data-v="{b}"]')
        page.wait_for_timeout(250)
        check(page.get_attribute(f'#tv-budget button[data-v="{b}"]', "aria-checked") == "true", f"B={b} not selected")
    layout("views B=256")
    click("#tv-sel")
    page.wait_for_timeout(200)
    check(page.locator("#sel-note").is_visible(), "Selected-only note not shown")
    check("Selected" in text("#right-title") or "selected" in text("#right-title").lower(),
          f"right view title not switched to the Selected-only lens: {text('#right-title')!r}")
    click("#tv-play")
    page.wait_for_timeout(700)
    click("#tv-play")
    layout("views selected-only")
    # Follow-a-page "picked" ticks (8-unit rects) must survive the Selected-only lens (regression: O3, tl.sel overwrite)
    n_pick = page.evaluate("() => [...document.querySelectorAll('#tv-follow rect')].filter(r => r.getAttribute('height') === '8').length")
    check(n_pick > 0, "Selected-only lens: Follow-a-page shows 0 picked ticks")
    has_sel_line = page.evaluate("() => [...document.querySelectorAll('#tv-follow path')].some(p => p.getAttribute('stroke-dasharray') === '2 2')")
    check(has_sel_line, "Selected-only lens: Follow-a-page lacks the Selected-only EMA line")
    notes.append(f"Selected-only follow picked ticks: {n_pick}")
    click('#tv-budget button[data-v="72"]')      # largest totals -> longest end labels
    page.wait_for_timeout(250)
    layout("views selected-only B=72")
    shot("views_06b_B72_selonly", page.locator("#panel-views"))
    click('#tv-budget button[data-v="256"]')
    page.wait_for_timeout(250)
    shot("views_06b_B256_selonly", page.locator("#panel-views"))
    click("#tv-sel")
    click('.model-switch button[data-model="8b"]')
    page.wait_for_function("() => window.__STEER_8B__ && !document.querySelector('#model-status').textContent", timeout=60000)
    page.wait_for_timeout(300)
    check(any(p[-1] == "8b.js" for p in local), "data/8b.js was not requested")
    check(page.get_attribute('.model-switch button[data-model="8b"]', "aria-checked") == "true", "8B not selected")
    for b in ("192", "256"):
        if page.locator(f'#tv-budget button[data-v="{b}"]').count():
            click(f'#tv-budget button[data-v="{b}"]')
            page.wait_for_timeout(250)
    layout("views 8B")
    shot("views_8b", page.locator("#panel-views"))

    # ---- Slot Market (8B first, then 0.6B)
    click("#tab-market")
    page.wait_for_timeout(500)
    sum8 = text("#sm-sum")
    check("36" in sum8, f"8B conservation label does not show 36 layers: {sum8!r}")
    check(page.locator(".label-strip").first.is_visible(), "live pool-z label not visible")
    check("live pool-z (dev z-signal; frozen preregistered P4 uses allrank)" in text(".label-strip"), "pool-z label text")
    click("#sm-play")
    page.wait_for_timeout(1200)
    click("#sm-play")
    for i in range(page.locator("#sm-beta button").count()):
        page.locator("#sm-beta button").nth(i).click()
        page.wait_for_timeout(250)
    layout("market 8B")
    shot("market_8b", page.locator("#panel-market"))
    click('.model-switch button[data-model="06b"]')
    page.wait_for_function("() => !document.querySelector('#model-status').textContent", timeout=30000)
    page.wait_for_timeout(500)
    sum06 = text("#sm-sum")
    check("28" in sum06, f"0.6B conservation label does not show 28 layers: {sum06!r}")
    click("#sm-play")
    page.wait_for_timeout(1200)
    click("#sm-play")
    check(text("#st-window").strip() not in ("", "—"), "settlement window readout empty")
    layout("market 0.6B")
    shot("market_06b", page.locator("#panel-market"))
    notes.append(f"Σ 0.6B: {sum06.strip()} | Σ 8B: {sum8.strip()}")

    # ---- Budget Sweep
    click("#tab-sweep")
    page.wait_for_timeout(400)
    for v in (0, 10, 4):
        set_range("#bs-b", v)
        page.wait_for_timeout(150)
    check(page.locator("#bs-table table, #bs-table").first.inner_text().strip() != "", "budget sweep table empty")
    layout("sweep")
    shot("sweep", page.locator("#panel-sweep"))

    # ---- When does it pay?
    set_range("#pay-s", 80)
    page.wait_for_timeout(200)
    check("not measured" in text("#pay-read"), f"s=80% readout lacks 'not measured': {text('#pay-read')!r}")
    shot("pay_unmeasured", page.locator("#pay"))
    set_range("#pay-s", 11)
    page.wait_for_timeout(200)
    check("not measured" not in text("#pay-read"), "s=11% readout says not measured")
    click('#kv-model button[data-v="8b"]')
    set_range("#kv-batch", 32)
    page.wait_for_timeout(200)
    check(page.locator("#kv-table").is_visible(), "8B KV-slot bytes table hidden")
    click('#kv-model button[data-v="06b"]')
    page.wait_for_timeout(150)
    check(page.locator("#kv-na").is_visible(), "0.6B KV 'not computed' note hidden")
    click('#kv-model button[data-v="8b"]')
    layout("pay")
    shot("pay_kv8b", page.locator("#pay"))

    # ---- dynamic wording scan (all tabs' text, after interactions)
    page.evaluate("() => document.querySelectorAll('[role=tabpanel]').forEach(p => p.hidden = false)")
    body = page.evaluate("() => document.body.innerText")
    page.evaluate("() => document.querySelectorAll('[role=tabpanel]').forEach(p => p.hidden = p.id !== 'panel-sweep')")
    for h in check_claims.lint_text(body, f"rendered@{tag}"):
        if h[0] == "FAIL":
            problems.append(f"G1b in rendered text: {h}")
    shot("full_after")

    check(not errs, f"console errors: {errs[:5]}")
    check(not page_errs, f"page errors: {page_errs[:5]}")
    check(not blocked, f"blocked external requests: {blocked[:5]}")
    ctx.close()
    return problems, notes, len(errs), len(page_errs), len(blocked)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewports", nargs="*", help="e.g. 1280x800 390x844")
    ap.add_argument("--no-shots", action="store_true")
    a = ap.parse_args(argv)
    if not PAGE.exists():
        sys.exit("site/dist/index.html missing: run python site/build.py first")
    vps = [tuple(map(int, v.split("x"))) for v in a.viewports] if a.viewports else VIEWPORTS
    from playwright.sync_api import sync_playwright
    bad = 0
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for w, h in vps:
            try:
                problems, notes, ne, npe, nb = run_viewport(browser, w, h, not a.no_shots)
            except Exception as e:  # a step that cannot run is a failure, not a crash of the whole gate
                problems, notes, ne, npe, nb = [f"step failed: {type(e).__name__}: {e}"], [], -1, -1, -1
            status = "PASS" if not problems else "FAIL"
            bad += bool(problems)
            print(f"{status} {w}x{h}: console errors {ne}, page errors {npe}, blocked requests {nb}; " + "; ".join(notes))
            for pr in problems:
                print("   -", pr)
        browser.close()
    print(f"== {'PASS' if not bad else 'FAIL'}: {len(vps) - bad}/{len(vps)} viewports clean"
          + ("" if a.no_shots else f"; screenshots in {SHOTS.relative_to(ROOT)}/"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
