"""The client web page reads with scripts off (phone mail previews): text, tables and still
charts are written into the html, not built by the page script."""

import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from purge_sim.app.client_report import build_data, render_html   # noqa: E402
from purge_sim.app.workspace import Workspace                     # noqa: E402

SHORT = "bundled:CHS_TipvilleSantaRita_East10/tipville_east10_3mph.json"


def test_page_content_is_in_the_html_without_the_script():
    ws = Workspace()
    ws.load(SHORT)
    res = ws.run()
    data = build_data(res, "Job <A> & B", inputs=ws.scenario.inputs, notes="tender <note>")
    html = render_html(data)
    body = html.split('<script type="application/json"')[0]      # what a no-script preview shows
    assert not re.search(r"__REPORT_[A-Z0-9_]+__", body)
    assert "Job &lt;A&gt; &amp; B" in body and "tender &lt;note&gt;" in body
    assert "Total N2 (SCF)" in body and f'{data["summary"]["n2_total_fresh_scf"]:,.0f}' in body
    assert body.count("<tr") >= len(data["purge"]["rows"]) + len(data["basis"])
    assert body.count('<svg class="still"') == 5                 # profile + the four charts
    assert "still copy of this report" in body and 'classList.add("js")' in html


ROUTED = "bundled:Bridger_TimberCreek/timber_creek_packcoast_80cst.json"   # carries route_latlon


def test_map_section_live_and_still():
    ws = Workspace()
    ws.load(ROUTED)
    data = build_data(ws.run(), "Routed", inputs=ws.scenario.inputs)
    m = data["map"]
    assert m and len(m["lat"]) == len(m["lon"]) == len(m["mp"]) >= 2
    assert {f["kind"] for f in m["features"]} >= {"purge_start", "purge_end"}
    html = render_html(data)
    body = html.split('<script type="application/json"')[0]
    assert '<section id="map"' in body and 'id="map" hidden' not in body
    assert body.count('class="still mapstill"') == 1               # the map with no script
    assert "Leaflet 1.9.4" in html and "sourceMappingURL" not in html   # the live map, no CDN
    assert "</script" not in html.split("<script>", 1)[1].split("</script>", 1)[0]


def test_no_route_no_map():
    ws = Workspace()
    ws.load(SHORT)
    data = build_data(ws.run(), "Unrouted", inputs=ws.scenario.inputs)
    assert data["map"] is None
    html = render_html(data)
    assert 'id="map" hidden' in html and "Leaflet 1.9.4" not in html and "mapstill" not in html
