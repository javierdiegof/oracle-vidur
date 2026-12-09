#!/usr/bin/env python3
"""Build self-contained poster/poster.html from paper.tex narrative + template geometry."""

import base64
import os
import re

OUT_HTML = "poster/poster.html"


def img_data_uri(path):
    raw = open(path, "rb").read()
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    return f"data:image/{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def strip_svg_xml_decl(path):
    txt = open(path, encoding="utf-8").read()
    txt = re.sub(r"<\?xml[^>]*\?>", "", txt)
    txt = re.sub(r"<!DOCTYPE[^>]*>", "", txt)
    # Remove fixed width/height pt attributes so CSS width:100%; height:auto scales cleanly
    txt = re.sub(r'(<svg\b[^>]*?)\swidth="[^"]*"', r"\1", txt, count=1)
    txt = re.sub(r'(<svg\b[^>]*?)\sheight="[^"]*"', r"\1", txt, count=1)
    return txt.strip()


# Pure vector UIUC Block I (matches template #FF5F05 + crisp white outline)
UIUC_I_SVG = """
<svg viewBox="0 0 110 156" xmlns="http://www.w3.org/2000/svg" aria-label="Illinois Block I">
  <path d="M8,8 H102 V40 H76 V116 H102 V148 H8 V116 H34 V40 H8 Z"
        fill="#FF5F05" stroke="#FFFFFF" stroke-width="6" stroke-linejoin="round"/>
</svg>
""".strip()

# Custom Section 3 Vector System Architecture Diagram (clean, high-signal, large legible type)
ARCH_SVG = """
<svg viewBox="0 0 1060 420" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica Neue, Helvetica, sans-serif">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1e293b"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0f766e"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#dc2626"/>
    </marker>
    <filter id="card-shadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.08"/>
    </filter>
  </defs>

  <rect x="2" y="2" width="1056" height="416" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5"/>

  <!-- ================= LEFT COLUMN: WORKLOAD & QUEUE ================= -->
  <g filter="url(#card-shadow)">
    <rect x="28" y="22" width="222" height="68" rx="8" fill="#f1f5f9" stroke="#64748b" stroke-width="2"/>
    <text x="139" y="51" text-anchor="middle" font-size="18.5" font-weight="bold" fill="#0f172a">New Conversations</text>
    <text x="139" y="75" text-anchor="middle" font-size="15" fill="#475569">Poisson arrivals</text>
  </g>

  <g filter="url(#card-shadow)">
    <rect x="28" y="150" width="222" height="106" rx="8" fill="#fff7ed" stroke="#FF5F05" stroke-width="2.6"/>
    <rect x="42" y="137" width="194" height="24" rx="12" fill="#FF5F05"/>
    <text x="139" y="154" text-anchor="middle" font-size="13" font-weight="bold" fill="#ffffff">PRIMARY BOTTLENECK</text>
    <text x="139" y="191" text-anchor="middle" font-size="19" font-weight="bold" fill="#9a3412">Admission Queue</text>
    <text x="139" y="216" text-anchor="middle" font-size="16" font-family="monospace" font-weight="bold" fill="#c2410c">WAITING</text>
    <text x="139" y="241" text-anchor="middle" font-size="14" font-weight="bold" fill="#7c2d12">FIFO · Small+Age · SRT</text>
  </g>

  <g filter="url(#card-shadow)">
    <rect x="28" y="320" width="222" height="76" rx="8" fill="#ecfdf5" stroke="#0d9488" stroke-width="2"/>
    <text x="139" y="352" text-anchor="middle" font-size="18.5" font-weight="bold" fill="#115e59">External Tools</text>
    <text x="139" y="378" text-anchor="middle" font-size="15.5" font-family="monospace" font-weight="bold" fill="#0f766e">TOOL (off-GPU)</text>
  </g>

  <!-- ================= CENTER COLUMN: H100 GPU ================= -->
  <rect x="352" y="34" width="322" height="364" rx="12" fill="#eff6ff" stroke="#13294B" stroke-width="2.5" filter="url(#card-shadow)"/>
  <rect x="385" y="16" width="256" height="32" rx="16" fill="#13294B"/>
  <text x="513" y="38" text-anchor="middle" font-size="16.5" font-weight="bold" fill="#ffffff">NVIDIA H100 GPU (Vidur)</text>

  <g filter="url(#card-shadow)">
    <rect x="371" y="72" width="284" height="102" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="2.2"/>
    <text x="513" y="107" text-anchor="middle" font-size="19" font-weight="bold" fill="#1e3a8a">Continuous Batching</text>
    <text x="513" y="135" text-anchor="middle" font-size="16" font-family="monospace" font-weight="bold" fill="#1d4ed8">PREFILL / DECODE</text>
    <text x="513" y="159" text-anchor="middle" font-size="14" fill="#475569">Active KV blocks pinned</text>
  </g>

  <g filter="url(#card-shadow)">
    <rect x="371" y="236" width="284" height="142" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="2.2"/>
    <text x="513" y="271" text-anchor="middle" font-size="19" font-weight="bold" fill="#1e3a8a">Paged HBM KV Cache</text>
    <text x="513" y="298" text-anchor="middle" font-size="16" font-weight="bold" fill="#13294B">48 GiB HBM Pool</text>
    <rect x="394" y="318" width="15" height="15" rx="3" fill="#2563eb"/>
    <text x="415" y="331" font-size="13.5" font-weight="bold" fill="#1e293b">Active</text>
    <rect x="478" y="318" width="15" height="15" rx="3" fill="#fb923c"/>
    <text x="499" y="331" font-size="13.5" font-weight="bold" fill="#1e293b">Idle*</text>
    <rect x="556" y="318" width="15" height="15" rx="3" fill="#e2e8f0" stroke="#94a3b8"/>
    <text x="577" y="331" font-size="13.5" font-weight="bold" fill="#1e293b">Free</text>
    <text x="513" y="362" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#0f766e">9 KV Offload Configs</text>
  </g>

  <!-- ================= RIGHT COLUMN: CPU DRAM & RECOMPUTE ================= -->
  <g filter="url(#card-shadow)">
    <rect x="814" y="114" width="222" height="118" rx="8" fill="#fefce8" stroke="#ca8a04" stroke-width="2.2"/>
    <text x="925" y="148" text-anchor="middle" font-size="19" font-weight="bold" fill="#854d0e">Host CPU DRAM</text>
    <text x="925" y="175" text-anchor="middle" font-size="15.5" font-weight="bold" fill="#a16207">KV Offload Tier</text>
    <rect x="832" y="190" width="186" height="26" rx="6" fill="#dcfce7" stroke="#16a34a" stroke-width="1.2"/>
    <text x="925" y="208" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#166534">Reload Stall &lt; 0.4% E2E</text>
  </g>

  <g filter="url(#card-shadow)">
    <rect x="814" y="294" width="222" height="102" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="2.2"/>
    <text x="925" y="328" text-anchor="middle" font-size="18.5" font-weight="bold" fill="#991b1b">No-CPU Baseline</text>
    <text x="925" y="355" text-anchor="middle" font-size="15.5" font-family="monospace" font-weight="bold" fill="#b91c1c">Drop &amp; Recompute</text>
    <text x="925" y="381" text-anchor="middle" font-size="14" font-weight="bold" fill="#dc2626">44× worse p99 TTFT</text>
  </g>

  <!-- ================= ARROWS & STEP NUMBERS ================= -->
  <line x1="139" y1="90" x2="139" y2="134" stroke="#1e293b" stroke-width="2.4" marker-end="url(#arr-dark)"/>
  <circle cx="163" cy="112" r="12" fill="#13294B"/>
  <text x="163" y="117" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#ffffff">1</text>
  <text x="181" y="117" font-size="15" font-weight="bold" fill="#1e293b">Arrival</text>

  <path d="M 250 164 L 368 104" fill="none" stroke="#1e293b" stroke-width="2.4" marker-end="url(#arr-dark)"/>
  <circle cx="282" cy="110" r="12" fill="#FF5F05"/>
  <text x="282" y="115" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#ffffff">2</text>
  <text x="299" y="115" font-size="15" font-weight="bold" fill="#9a3412">Admit</text>

  <path d="M 371 154 L 300 154 L 300 358 L 253 358" fill="none" stroke="#1e293b" stroke-width="2.4" marker-end="url(#arr-dark)"/>
  <circle cx="300" cy="256" r="12" fill="#13294B"/>
  <text x="300" y="261" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#ffffff">3</text>
  <text x="300" y="287" text-anchor="middle" font-size="15" font-weight="bold" fill="#1e293b" paint-order="stroke" stroke="#f8fafc" stroke-width="7" stroke-linejoin="round">Tool call</text>

  <line x1="139" y1="320" x2="139" y2="259" stroke="#1e293b" stroke-width="2.4" marker-end="url(#arr-dark)"/>
  <circle cx="163" cy="290" r="12" fill="#13294B"/>
  <text x="163" y="295" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#ffffff">4</text>
  <text x="181" y="295" font-size="15" font-weight="bold" fill="#1e293b">Resume</text>

  <line x1="513" y1="177" x2="513" y2="233" stroke="#2563eb" stroke-width="2.4" marker-start="url(#arr-dark)" marker-end="url(#arr-dark)"/>
  <text x="524" y="210" font-size="15" font-weight="bold" fill="#1e3a8a">KV access</text>

  <path d="M 655 256 C 708 242, 738 144, 811 144" fill="none" stroke="#0f766e" stroke-width="2.6" marker-end="url(#arr-teal)"/>
  <text x="742" y="132" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#0f766e">Evict / Offload</text>

  <path d="M 814 202 C 768 214, 738 296, 658 296" fill="none" stroke="#0f766e" stroke-width="2.6" marker-end="url(#arr-teal)"/>
  <text x="742" y="305" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#0f766e">Reload</text>

  <rect x="676" y="206" width="132" height="40" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.6"/>
  <text x="742" y="223" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f766e">46 GiB/s PCIe Gen5</text>
  <text x="742" y="240" text-anchor="middle" font-size="12.5" fill="#134e4a">(&lt;8% link util.)</text>

  <line x1="655" y1="348" x2="811" y2="348" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,4" marker-end="url(#arr-red)"/>
  <text x="740" y="338" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#dc2626">Discard KV</text>
</svg>
""".strip()

open("poster/assets/arch_poster.svg", "w", encoding="utf-8").write(ARCH_SVG)
open("poster/assets/uiuc_i.svg", "w", encoding="utf-8").write(UIUC_I_SVG)

FIG1_SVG = strip_svg_xml_decl("poster/assets/fig1_poster.svg")
FIG2_SVG = strip_svg_xml_decl("poster/assets/fig2_poster.svg")
FIG3_SVG = strip_svg_xml_decl("poster/assets/fig3_poster.svg")
FIG4_SVG = strip_svg_xml_decl("poster/assets/fig4_poster.svg")
QR_SVG = strip_svg_xml_decl("poster/assets/qr_repo.svg")

TEAM_MEMBERS = [
    ("Hieu Nguyen", "poster/assets/member_1_hieu.jpg"),
    ("Nikunj Mall", "poster/assets/member_2_nikunj.jpg"),
    ("Konstantinos Kafousis", "poster/assets/member_3_kostas.jpg"),
    ("Javier Diego", "poster/assets/member_4_javier.jpg"),
]

TEAM_HTML = "\n".join(
    f"""        <div class="member-card">
          <div class="member-avatar"><img src="{img_data_uri(p)}" alt="{name}"/></div>
          <div class="member-name">{name.replace(" ", "<br/>")}</div>
        </div>"""
    for name, p in TEAM_MEMBERS
)

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Characterizing KV-Cache Management and Scheduling in Agentic LLM Serving</title>
<style>
  @page {{
    size: 30in 40in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 30in;
    height: 40in;
    background: #F4F6F9;
    font-family: Arial, "Helvetica Neue", Helvetica, sans-serif;
    color: #252525;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  .poster {{
    width: 30in;
    height: 40in;
    display: flex;
    flex-direction: column;
    background: #F4F6F9;
    overflow: hidden;
  }}

  /* ================= HEADER BANNER (5.01in total) ================= */
  .banner {{
    background: linear-gradient(135deg, #13294B 0%, #0F213E 100%);
    height: 4.85in;
    padding: 0.36in 0.72in 0.32in 0.72in;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.48in;
  }}
  .banner-orange-bar {{
    height: 0.16in;
    background: #FF5F05;
    width: 100%;
  }}
  .banner-left {{
    flex: 1 1 auto;
    min-width: 0;
  }}
  .course-eyebrow {{
    font-size: 19pt;
    font-weight: 700;
    letter-spacing: 1.3px;
    color: #FF5F05;
    margin-bottom: 0.12in;
  }}
  .poster-title {{
    font-size: 47.5pt;
    font-weight: 800;
    line-height: 1.07;
    color: #FFFFFF;
    margin-bottom: 0.14in;
  }}
  .poster-subtitle {{
    font-size: 20pt;
    font-weight: 400;
    line-height: 1.24;
    color: #DCE5F2;
    margin-bottom: 0.18in;
  }}
  .authors-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.20in;
    font-size: 18pt;
    color: #FFFFFF;
  }}
  .authors-names {{
    font-weight: 700;
  }}
  .authors-affil {{
    color: #B8C7DC;
    font-size: 16.5pt;
  }}

  .banner-right {{
    flex: 0 0 11.4in;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.36in;
  }}
  .team-photos {{
    display: flex;
    align-items: flex-start;
    justify-content: flex-end;
    gap: 0.18in;
  }}
  .member-card {{
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 2.02in;
  }}
  .member-avatar {{
    width: 1.96in;
    height: 1.96in;
    border-radius: 50%;
    border: 4pt solid #E4E9F0;
    overflow: hidden;
    background: #E4E9F0;
  }}
  .member-avatar img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center center;
    display: block;
  }}
  .member-name {{
    margin-top: 0.10in;
    font-size: 14.5pt;
    font-weight: 700;
    line-height: 1.18;
    color: #FFFFFF;
    text-align: center;
  }}

  .uiuc-brand {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: 2.08in;
  }}
  .uiuc-brand svg {{
    width: 1.92in;
    height: auto;
  }}

  /* ================= MAIN BODY CONTAINER ================= */
  .main {{
    flex: 1 1 auto;
    padding: 0.36in 0.72in 0.18in 0.72in;
    display: flex;
    flex-direction: column;
    gap: 0.34in;
  }}

  /* Card Base */
  .card {{
    background: #FFFFFF;
    border: 1.5pt solid #CBD5E1;
    border-radius: 0.14in;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    box-shadow: 0 4pt 14pt rgba(15, 23, 42, 0.05);
  }}
  .card-hdr {{
    background: #13294B;
    height: 0.74in;
    padding: 0 0.32in;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .card-hdr-title {{
    font-size: 26pt;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: 0.3px;
  }}
  .card-hdr-title .sec-num {{
    color: #FF5F05;
    margin-right: 0.12in;
  }}
  .card-hdr-tag {{
    font-size: 14.5pt;
    font-weight: 600;
    color: #CBD5E1;
    letter-spacing: 0.4px;
  }}
  .card-body {{
    padding: 0.24in 0.32in;
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
  }}

  /* ================= ROW 1: BOXES 1 & 2 ================= */
  .row1 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.38in;
    height: 5.50in;
  }}
  .bullet-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.16in;
    flex: 1 1 auto;
  }}
  .bullet-list li {{
    position: relative;
    padding-left: 0.28in;
    font-size: 18.5pt;
    line-height: 1.32;
    color: #1E293B;
  }}
  .bullet-list li::before {{
    content: "▸";
    position: absolute;
    left: 0;
    top: 0;
    color: #FF5F05;
    font-weight: 800;
    font-size: 20pt;
  }}
  .bullet-list li b {{
    color: #13294B;
  }}

  .callout-bar {{
    margin-top: 0.16in;
    padding: 0.14in 0.20in;
    border-radius: 0.08in;
    font-size: 17.5pt;
    line-height: 1.28;
  }}
  .callout-orange {{
    background: #FFF7ED;
    border-left: 6pt solid #FF5F05;
    color: #7C2D12;
  }}
  .callout-orange b {{ color: #C2410C; }}
  .callout-navy {{
    background: #EEF3FA;
    border-left: 6pt solid #13294B;
    color: #13294B;
  }}

  /* Box 2 split */
  .sota-grid {{
    display: grid;
    grid-template-columns: 1fr 2pt 1fr;
    gap: 0.22in;
    flex: 1 1 auto;
  }}
  .sota-divider {{
    background: #CBD5E1;
    width: 2pt;
    height: 100%;
  }}
  .subhead {{
    font-size: 20.5pt;
    font-weight: 800;
    margin-bottom: 0.12in;
  }}
  .subhead.navy {{ color: #13294B; }}
  .subhead.orange {{ color: #FF5F05; }}
  .sota-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.13in;
  }}
  .sota-list li {{
    position: relative;
    padding-left: 0.24in;
    font-size: 16.8pt;
    line-height: 1.30;
    color: #1E293B;
  }}
  .sota-list li::before {{
    content: "•";
    position: absolute;
    left: 0;
    top: -1pt;
    font-weight: 800;
    font-size: 20pt;
    color: #13294B;
  }}
  .sota-list.delta li::before {{
    color: #FF5F05;
  }}

  /* ================= ROW 2: BOX 3 (KEY INSIGHT + APPROACH) ================= */
  .row2 {{
    height: 11.45in;
  }}
  .insight-banner {{
    background: #EEF3FA;
    border-left: 7pt solid #13294B;
    border-radius: 0.08in;
    padding: 0.14in 0.22in;
    font-size: 19pt;
    line-height: 1.28;
    color: #13294B;
    margin-bottom: 0.22in;
  }}
  .insight-banner b {{ color: #FF5F05; }}
  .sec3-grid {{
    display: grid;
    grid-template-columns: 18.2in 1fr;
    gap: 0.36in;
    flex: 1 1 auto;
    align-items: stretch;
  }}
  .arch-box {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .arch-frame {{
    background: #FFFFFF;
    border-radius: 0.08in;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 1 1 auto;
  }}
  .arch-frame svg {{
    width: 100%;
    height: auto;
    max-height: 7.9in;
  }}
  .fig-caption {{
    margin-top: 0.12in;
    font-size: 15.8pt;
    line-height: 1.28;
    color: #475569;
  }}
  .fig-caption b {{ color: #13294B; }}

  .approach-col {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .steps-list {{
    display: flex;
    flex-direction: column;
    gap: 0.18in;
  }}
  .step-item {{
    display: flex;
    align-items: flex-start;
    gap: 0.16in;
  }}
  .step-badge {{
    flex: 0 0 0.48in;
    height: 0.48in;
    border-radius: 50%;
    background: #FF5F05;
    color: #FFFFFF;
    font-size: 19pt;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 0.02in;
  }}
  .step-text {{
    font-size: 17pt;
    line-height: 1.29;
    color: #1E293B;
  }}
  .step-text b {{ color: #13294B; }}

  .design-box {{
    margin-top: 0.16in;
    background: #FFF7ED;
    border: 1.5pt solid #FDBA74;
    border-left: 7pt solid #FF5F05;
    border-radius: 0.08in;
    padding: 0.15in 0.20in;
    font-size: 16.8pt;
    line-height: 1.28;
    color: #13294B;
  }}
  .design-box strong {{ color: #C2410C; }}

  /* ================= ROW 3: BOX 4 (KEY RESULTS + METHODOLOGY) ================= */
  .row3 {{
    height: 15.80in;
  }}
  .spec-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.12in;
    margin: 0.12in 0;
  }}
  .spec-cell {{
    background: #EEF3FA;
    border-radius: 0.07in;
    padding: 0.09in 0.12in;
    border-left: 4pt solid #13294B;
  }}
  .spec-cell .sk {{
    font-size: 12.2pt;
    font-weight: 700;
    color: #475569;
    text-transform: uppercase;
  }}
  .spec-cell .sv {{
    font-size: 16.2pt;
    font-weight: 800;
    color: #13294B;
    margin-top: 0.02in;
  }}
  .sec4-grid {{
    display: grid;
    grid-template-columns: 8.20in 1fr;
    gap: 0.34in;
    flex: 1 1 auto;
  }}
  .meth-col {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border-right: 1.5pt solid #E2E8F0;
    padding-right: 0.28in;
  }}
  .meth-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.16in;
  }}
  .meth-list li {{
    position: relative;
    padding-left: 0.24in;
    font-size: 17.5pt;
    line-height: 1.32;
    color: #1E293B;
  }}
  .meth-list li::before {{
    content: "▸";
    position: absolute;
    left: 0;
    color: #13294B;
    font-weight: 800;
  }}
  .meth-list li b {{ color: #13294B; }}

  .policy-mini-box {{
    background: #F8FAFC;
    border: 1.2pt solid #CBD5E1;
    border-radius: 0.08in;
    padding: 0.14in 0.17in;
    margin: 0.14in 0;
  }}
  .policy-mini-hdr {{
    font-size: 16.2pt;
    font-weight: 800;
    color: #13294B;
    margin-bottom: 0.07in;
  }}
  .policy-mini-txt {{
    font-size: 15pt;
    line-height: 1.33;
    color: #334155;
  }}

  .limit-box {{
    background: #FEF2F2;
    border-left: 5pt solid #DC2626;
    border-radius: 0.08in;
    padding: 0.14in 0.18in;
  }}
  .limit-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.09in;
  }}
  .limit-list li {{
    position: relative;
    padding-left: 0.20in;
    font-size: 15.8pt;
    line-height: 1.30;
    color: #334155;
  }}
  .limit-list li::before {{
    content: "•";
    position: absolute;
    left: 0;
    color: #DC2626;
    font-weight: 800;
  }}

  /* Right Results 2x2 Grid */
  .results-col {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .charts-2x2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.16in 0.24in;
    flex: 1 1 auto;
  }}
  .chart-card {{
    background: #F8FAFC;
    border: 1.2pt solid #CBD5E1;
    border-radius: 0.10in;
    padding: 0.14in 0.18in 0.12in 0.18in;
    display: flex;
    flex-direction: column;
  }}
  .chart-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.06in;
  }}
  .chart-title {{
    font-size: 17pt;
    font-weight: 800;
    color: #13294B;
  }}
  .chart-badge {{
    font-size: 12.5pt;
    font-weight: 700;
    padding: 0.035in 0.10in;
    border-radius: 9pt;
    color: #FFFFFF;
    background: #13294B;
  }}
  .chart-badge.orange {{ background: #FF5F05; }}
  .chart-badge.teal {{ background: #0D9488; }}
  .chart-svg-wrap {{
    flex: 1 1 auto;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .chart-svg-wrap svg {{
    width: 100%;
    height: auto;
  }}

  /* Mini Table 3 inside Finding 3 card */
  .fair-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 0.08in;
    font-size: 12.8pt;
  }}
  .fair-table th {{
    background: #13294B;
    color: #FFFFFF;
    text-align: left;
    padding: 0.045in 0.08in;
    font-weight: 700;
  }}
  .fair-table td {{
    padding: 0.04in 0.08in;
    border-bottom: 0.8pt solid #CBD5E1;
    color: #1E293B;
  }}
  .fair-table tr:nth-child(even) td {{ background: #FFFFFF; }}
  .fair-table tr.best-row td {{ background: #EEF3FA; font-weight: 700; color: #13294B; }}
  .fair-table tr.starve-row td {{ background: #FFF7ED; }}

  .final-takeaway {{
    margin-top: 0.12in;
    background: #EEF3FA;
    border: 1.5pt solid #93C5FD;
    border-left: 7pt solid #13294B;
    border-radius: 0.08in;
    padding: 0.13in 0.20in;
    font-size: 17.5pt;
    line-height: 1.28;
    color: #13294B;
  }}
  .final-takeaway .ft-tag {{
    color: #FF5F05;
    font-weight: 800;
    margin-right: 0.08in;
  }}

  /* ================= FOOTER ================= */
  .footer-rule {{
    height: 0.05in;
    background: #FF5F05;
    margin: 0 0.72in;
  }}
  .footer {{
    height: 0.97in;
    padding: 0.06in 0.72in 0.10in 0.72in;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .footer-left {{
    font-size: 17pt;
    font-weight: 700;
    color: #13294B;
  }}
  .footer-right {{
    display: flex;
    align-items: center;
    gap: 0.16in;
  }}
  .qr-txt {{
    text-align: right;
    font-size: 14pt;
    line-height: 1.28;
    color: #13294B;
  }}
  .qr-txt span {{
    display: block;
    font-size: 12.2pt;
    color: #64748B;
  }}
  .qr-frame {{
    width: 0.84in;
    height: 0.84in;
    padding: 0.035in;
    background: #FFFFFF;
    border: 1.4pt solid #13294B;
    border-radius: 0.07in;
  }}
  .qr-frame svg {{
    width: 100%;
    height: 100%;
    display: block;
  }}
</style>
</head>
<body>
<div class="poster">

  <!-- ==================== BANNER ==================== -->
  <header class="banner">
    <div class="banner-left">
      <div class="course-eyebrow">CS 598 HSA &nbsp;|&nbsp; HARDWARE AND SOFTWARE FOR AI &nbsp;|&nbsp; FALL 2026</div>
      <h1 class="poster-title">Characterizing KV-Cache Management and Scheduling in Agentic LLM Serving</h1>
      <div class="poster-subtitle">Disentangling recomputation vs. CPU offloading, nine eviction policies, and admission scheduling for multi-turn LLM agents</div>
      <div class="authors-row">
        <span class="authors-names">Hieu Nguyen &bull; Nikunj Mall &bull; Konstantinos Kafousis &bull; Javier Diego</span>
        <span class="authors-affil">University of Illinois Urbana-Champaign &nbsp;(&#123;hieunn2, nikunjm2, kk103, javierd3&#125;@illinois.edu)</span>
      </div>
    </div>

    <div class="banner-right">
      <div class="team-photos">
{TEAM_HTML}
      </div>
      <div class="uiuc-brand">
        {UIUC_I_SVG}
      </div>
    </div>
  </header>
  <div class="banner-orange-bar"></div>

  <!-- ==================== MAIN BODY ==================== -->
  <main class="main">

    <!-- ROW 1: PROBLEM STATEMENT + STATE OF THE ART -->
    <div class="row1">
      <section class="card">
        <div class="card-hdr">
          <div class="card-hdr-title"><span class="sec-num">1</span>PROBLEM STATEMENT</div>
          <div class="card-hdr-tag">WHY AGENTIC KV CACHES STRESS GPUs</div>
        </div>
        <div class="card-body">
          <ul class="bullet-list">
            <li><b>Long idle KV footprints:</b> Multi-turn agents execute long contexts (34K median tokens, 43.6 turns) while waiting ~322 s/conv on off-GPU tools, leaving GBs of idle KV in HBM.</li>
            <li><b>Memory vs. compute dilemma:</b> Pinning idle KV restricts active batch concurrency; evicting it incurs either expensive GPU re-prefill (<i>vLLM</i> default) or CPU DRAM transfers (<i>LMCache</i>, <i>SGLang</i>).</li>
            <li><b>Research question:</b> Prior agent systems co-design eviction and scheduling together—leaving open which lever (<i>offloading tier</i>, <i>victim selection</i>, or <i>admission order</i>) governs latency and fairness.</li>
          </ul>
          <div class="callout-bar callout-orange">
            <b>Problem takeaway:</b> With minutes of off-GPU tool waits per session, mismanaging idle KV or admission order can either bottleneck active HBM concurrency or severely amplify tail latency and unfairness.
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card-hdr">
          <div class="card-hdr-title"><span class="sec-num">2</span>STATE OF THE ART + WHAT'S DIFFERENT</div>
          <div class="card-hdr-tag">ISOLATING INDIVIDUAL LEVERS</div>
        </div>
        <div class="card-body">
          <div class="sota-grid">
            <div>
              <div class="subhead navy">Closest prior work</div>
              <ul class="sota-list">
                <li><b>vLLM / PagedAttention</b> <i>(SOSP '23)</i>: Paged HBM KV blocks; evicts idle prefixes by LRU and <b>recomputes</b> on reuse.</li>
                <li><b>InferCept</b> <i>(ICML '24)</i> &amp; <b>Continuum</b> <i>('25)</i>: Tool-time heuristics and TTL pinning for idle agent KV.</li>
                <li><b>LAMPS</b> <i>('24)</i> &amp; <b>TokenCake</b> <i>('25)</i>: Jointly optimize KV retention and agent scheduling together.</li>
              </ul>
            </div>
            <div class="sota-divider"></div>
            <div>
              <div class="subhead orange">Our delta</div>
              <ul class="sota-list delta">
                <li><b>Decoupled isolation:</b> Fix FIFO admission to isolate 10 KV configs, then fix LRU eviction to isolate admission schedulers.</li>
                <li><b>Oracle bounds:</b> Compare 8 practical eviction policies against <b>Belady</b> &amp; <b>Free Transfers</b>, and 5 schedulers against oracle <b>SRT</b>.</li>
                <li><b>Combined trade-off lens:</b> Show <b>SRT (oracle)</b> gives the best overall p50/E2E/p99 balance, while <b>30 s aging</b> cures size-based starvation.</li>
              </ul>
            </div>
          </div>
          <div class="callout-bar callout-navy">
            <b>Novelty claim:</b> Controlled causal isolation showing KV eviction latency converges (&lt;0.6 s stall delta) despite a 2&times; PCIe traffic gap—making completion-aware admission scheduling (best under <b>SRT oracle</b>) the primary lever.
          </div>
        </div>
      </section>
    </div>

    <!-- ROW 2: KEY INSIGHT + APPROACH -->
    <section class="card row2">
      <div class="card-hdr">
        <div class="card-hdr-title"><span class="sec-num">3</span>KEY INSIGHT + APPROACH</div>
        <div class="card-hdr-tag">MULTI-TURN AGENT LIFECYCLE &amp; CALIBRATED H100 VIDUR SIMULATOR</div>
      </div>
      <div class="card-body">
        <div class="insight-banner">
          <b>Key insight:</b> Eviction policies alter steady-state PCIe offload volume by up to <b>2&times; (2.5 vs. 5.0 TB)</b>, yet on an uncontended 46 GiB/s PCIe Gen5 link traffic stays <b>&lt;8% utilized</b> (<b>&lt;0.4% E2E stall</b>)—making <b>admission order</b> the decisive lever.
        </div>

        <div class="sec3-grid">
          <div class="arch-box">
            <div class="arch-frame">
              {ARCH_SVG}
            </div>
            <div class="fig-caption">
              <b>Fig. 1 &mdash; Modeled agentic serving loop:</b> Sessions move between <b>WAITING</b> (1), GPU <b>PREFILL/DECODE</b> (2), off-GPU <b>TOOL</b> waits (3), and rejoin <b>WAITING</b> (4). Both <i>TOOL</i> and <i>WAITING*</i> KV blocks are evictable to avoid HBM deadlocks when tool calls finish concurrently.
            </div>
          </div>

          <div class="approach-col">
            <div>
              <div class="subhead orange" style="margin-bottom:0.16in;">Approach</div>
              <div class="steps-list">
                <div class="step-item">
                  <div class="step-badge">1</div>
                  <div class="step-text"><b>Extend Vidur H100 simulator</b> with multi-turn agent states (<i>WAITING</i>, <i>DECODE</i>, <i>TOOL</i>, <i>STALL</i>), 50 ms epochs, 16-tok blocks, and 46 GiB/s PCIe Gen5.</div>
                </div>
                <div class="step-item">
                  <div class="step-badge">2</div>
                  <div class="step-text"><b>Sweep 10 KV-cache policies</b> (Drop &amp; Recompute, 6 block-level, 2 full-conv, Free Transfers) across steady (&lambda;=0.008–0.015) and overloaded (0.018–0.030) rates.</div>
                </div>
                <div class="step-item">
                  <div class="step-badge">3</div>
                  <div class="step-text"><b>Decompose runtime &amp; PCIe load</b> to explain why Belady (50% fewer offloaded TB) still matches Anti-oracle and Free Transfers in latency.</div>
                </div>
                <div class="step-item">
                  <div class="step-badge">4</div>
                  <div class="step-text"><b>Evaluate 5 admission schedulers</b> under LRU offloading (Index, FIFO, Smallest, Small+Age 30s, oracle SRT) across p50, p99, and E2E.</div>
                </div>
              </div>
            </div>

            <div class="design-box">
              <strong>Design principle:</strong> Use ample PCIe Gen5 headroom (&gt;92% idle) for CPU DRAM KV offloading, and target scheduler intelligence at the <b>WAITING &rarr; DECODE</b> gate—prioritizing remaining work (idealized by <b>SRT oracle</b>) with bounded aging.
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ROW 3: KEY RESULTS + METHODOLOGY -->
    <section class="card row3">
      <div class="card-hdr">
        <div class="card-hdr-title"><span class="sec-num">4</span>KEY RESULTS + METHODOLOGY</div>
        <div class="card-hdr-tag">CONTINUAL STREAM EVALUATION (N = 200 SWE-BENCH CONVERSATIONS)</div>
      </div>
      <div class="card-body">
        <div class="sec4-grid">

          <!-- Left Column: Methodology + Policy List + Limitations -->
          <div class="meth-col">
            <div>
              <div class="subhead navy" style="margin-bottom:0.10in;">Methodology</div>
              <ul class="meth-list">
                <li><b>Hardware &amp; KV Model:</b> H100 Vidur step times (50 ms epoch); 32-layer LLaMA KV (128 KiB/tok, 2 MiB/blk); <b>48 GiB HBM</b>; <b>46 GiB/s PCIe Gen5</b>; ample DRAM.</li>
                <li><b>Agent Traces:</b> <i>SWE-bench</i>, <i>N</i>=200 continual Poisson streams (&lambda;=0.008–0.020/s steady sweep; 0.030/s adm.); median 34K ctx, 43.6 turns, 322 s tool wait.</li>
                <li><b>Metrics:</b> Inter-turn TTFT (<b>p50</b>, tail <b>p99</b>), <b>mean E2E</b>, and PCIe volume (TB). Confirmed at <b>64 GiB HBM</b> (&plusmn;5% p99 TOST).</li>
              </ul>

              <div class="spec-grid">
                <div class="spec-cell"><div class="sk">GPU KV Pool</div><div class="sv">48 GiB (24,576 blks)</div></div>
                <div class="spec-cell"><div class="sk">PCIe Gen5 Link</div><div class="sv">46 GiB/s Bidir.</div></div>
                <div class="spec-cell"><div class="sk">Stream Size</div><div class="sv">N = 200 Convs</div></div>
                <div class="spec-cell"><div class="sk">Arrival Sweep</div><div class="sv">0.008–0.020 (0.030)</div></div>
              </div>

              <div class="policy-mini-box">
                <div class="policy-mini-hdr">10 Evaluated KV Configurations (Findings 1–2)</div>
                <div class="policy-mini-txt">
                  <b>No-CPU:</b> Drop &amp; Recompute &nbsp;|&nbsp; <b>Ideal:</b> Free Transfers (10<sup>4</sup>&times; PCIe)<br/>
                  <b>Block (6):</b> Anti-oracle, LRU, Belady JIT, Smallest, Largest, Random<br/>
                  <b>Conv (2):</b> Full-conv LRU, Full-conv Largest (uncapped FIFO)
                </div>
              </div>

              <div class="policy-mini-box" style="margin-top:0;">
                <div class="policy-mini-hdr">5 Admission Schedulers Under LRU (Finding 3)</div>
                <div class="policy-mini-txt">
                  <b>Index:</b> Conv ID &nbsp;|&nbsp; <b>FIFO:</b> Arrival &nbsp;|&nbsp; <b>SRT:</b> Min rem. turns (oracle)<br/>
                  <b>Smallest:</b> Min &Delta; blocks &nbsp;|&nbsp; <b>Small+Age 30s:</b> Min &Delta;, urgent &gt;30 s
                </div>
              </div>
            </div>

            <div class="limit-box">
              <div class="subhead orange" style="font-size:17.5pt; margin-bottom:0.06in; color:#B91C1C;">Limitations &amp; Scope</div>
              <ul class="limit-list">
                <li>Single H100 with uncontended PCIe Gen5 and ample DRAM; since eviction policy can double PCIe traffic, tighter DRAM, slower links, or shared multi-GPU PCIe could restore its impact.</li>
                <li><b>SRT (oracle)</b> requires remaining turn count; practical schedulers must estimate remaining work or bound starvation with aging.</li>
              </ul>
            </div>
          </div>

          <!-- Right Column: 2x2 Results Grid + Final Takeaway -->
          <div class="results-col">
            <div class="charts-2x2">
              <!-- Panel A: Fig 1 -->
              <div class="chart-card">
                <div class="chart-hdr">
                  <div class="chart-title">Finding 1: CPU Offloading vs. Recomputation</div>
                  <div class="chart-badge orange">44&times; p99 Gain</div>
                </div>
                <div class="chart-svg-wrap">{FIG1_SVG}</div>
              </div>

              <!-- Panel B: Fig 2 -->
              <div class="chart-card">
                <div class="chart-hdr">
                  <div class="chart-title">Finding 2a: Steady-State Latency Invariance</div>
                  <div class="chart-badge">5.4–6.2 s Across All 9</div>
                </div>
                <div class="chart-svg-wrap">{FIG2_SVG}</div>
              </div>

              <!-- Panel C: Fig 3 -->
              <div class="chart-card">
                <div class="chart-hdr">
                  <div class="chart-title">Finding 2b: Why Eviction Barely Affects Latency</div>
                  <div class="chart-badge teal">STALL &le; 0.32% E2E</div>
                </div>
                <div class="chart-svg-wrap">{FIG3_SVG}</div>
              </div>

              <!-- Panel D: Fig 4 + Table 3 -->
              <div class="chart-card">
                <div class="chart-hdr">
                  <div class="chart-title">Finding 3: Admission Controls Tail Latency &amp; Fairness</div>
                  <div class="chart-badge orange">&lambda; = 0.030/s (LRU)</div>
                </div>
                <div class="chart-svg-wrap">{FIG4_SVG}</div>
                <table class="fair-table">
                  <thead>
                    <tr>
                      <th>Policy</th>
                      <th>Prioritizes</th>
                      <th>Penalizes</th>
                      <th>Key Gain / Trade-off</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr><td>Index order</td><td>Earliest conv ID</td><td>Late arrivals</td><td>Low p50 (3.0 s); unfair to late sessions</td></tr>
                    <tr><td>FIFO + LRU</td><td>Arrival order</td><td>Short turns</td><td>No starvation (156.2 s p99); high p50 (81.4 s)</td></tr>
                    <tr class="best-row"><td>SRT (oracle)</td><td>Fewest rem. turns</td><td>Long sessions</td><td><b>&minus;38% E2E (2,331 s), 2.7 s p50, bounded p99 (192.0 s)</b></td></tr>
                    <tr><td>Small + Age 30s</td><td>Small &Delta;; wait &gt;30 s</td><td>Unaged large</td><td><b>Lowest p99 (117.7 s)</b>; 48.6 s p50; non-oracle</td></tr>
                    <tr class="starve-row"><td>Smallest + LRU</td><td>Smallest &Delta; HBM</td><td>Large contexts</td><td>Low p50 (3.1 s); <b>severe p99 starvation (1,237 s)</b></td></tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div class="final-takeaway">
              <span class="ft-tag">FINAL TAKEAWAY:</span> Designers should prioritize <b>CPU DRAM KV offloading</b> (44&times; p99 gain; 0.30–0.42 s at 0.008–0.012/s) and <b>completion-aware admission scheduling</b>—with <b>SRT (oracle)</b> cutting E2E <b>&minus;38%</b> (<b>2.7 s p50</b>, 192.0 s p99) and <b>Small + 30 s Aging</b> achieving lowest tail latency (<b>117.7 s p99</b>)—rather than complex KV eviction (&lt;0.4% E2E stall on uncontended Gen5).
            </div>
          </div>

        </div>
      </div>
    </section>

  </main>

  <!-- ==================== FOOTER ==================== -->
  <div class="footer-rule"></div>
  <footer class="footer">
    <div class="footer-left">CS 598 HSA &nbsp;|&nbsp; Hardware and Software for AI &nbsp;|&nbsp; Final Project Showcase</div>
    <div class="footer-right">
      <div class="qr-txt">
        <b>Simulator, Scripts &amp; Paper</b>
        <span>github.com/javierdiegof/oracle-vidur</span>
      </div>
      <div class="qr-frame">{QR_SVG}</div>
    </div>
  </footer>

</div>
</body>
</html>
"""

open(OUT_HTML, "w", encoding="utf-8").write(HTML)
print(f"Wrote {OUT_HTML} ({len(HTML):,} bytes)")
