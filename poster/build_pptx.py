#!/usr/bin/env python3
"""Convert extracted HTML DOM geometry (/tmp/poster_dom.json) + vector assets into an editable 30x40 .pptx."""

import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
import zipfile
from PIL import Image, ImageDraw

TEMPLATE_PPTX = "poster/CS598_HSA_Final_Project_Poster_Template_36x48.pptx"
OUT_PPTX = "poster/CS598_HSA_Poster_30x40.pptx"
SLIDE_W_IN = 30
SLIDE_H_IN = 40
HTML_PATH = "poster/poster.html"
DOM_JSON = "/tmp/poster_dom.json"

SWIFT_DOM_DUMPER = r'''
import AppKit
import WebKit
import Foundation

let js = #"""
(() => {
  const toHex = (c) => {
    if (!c || c === 'transparent' || c === 'rgba(0, 0, 0, 0)') return null;
    const m = c.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
    if (!m) return null;
    if (m[4] !== undefined && parseFloat(m[4]) === 0) return null;
    return [1,2,3].map(i => parseInt(m[i]).toString(16).padStart(2,'0').toUpperCase()).join('');
  };
  const rectOf = (el) => {
    const r = el.getBoundingClientRect();
    return {x: r.left, y: r.top, w: r.width, h: r.height};
  };
  const padOf = (el) => {
    const st = getComputedStyle(el);
    return {
      l: parseFloat(st.paddingLeft) || 0,
      t: parseFloat(st.paddingTop) || 0,
      r: parseFloat(st.paddingRight) || 0,
      b: parseFloat(st.paddingBottom) || 0,
      bg: toHex(st.backgroundColor)
    };
  };
  const extractRuns = (node, inherited, upper) => {
    let runs = [];
    for (const ch of node.childNodes) {
      if (ch.nodeType === 3) {
        let t = ch.textContent.replace(/\s+/g, ' ');
        if (upper) t = t.toUpperCase();
        if (t) runs.push({t, ...inherited});
      } else if (ch.nodeType === 1) {
        const tag = ch.tagName.toUpperCase();
        if (tag === 'BR') { runs.push({t: '\n', ...inherited}); continue; }
        const st = getComputedStyle(ch);
        const nxt = {
          bold: parseInt(st.fontWeight) >= 600 || tag === 'B' || tag === 'STRONG',
          italic: st.fontStyle === 'italic' || tag === 'I' || tag === 'EM',
          sup: tag === 'SUP',
          color: toHex(st.color) || inherited.color,
          sz: parseFloat(st.fontSize) * 0.75
        };
        runs.push(...extractRuns(ch, nxt, upper || st.textTransform === 'uppercase'));
      }
    }
    return runs;
  };
  const baseRuns = (el) => {
    const st = getComputedStyle(el);
    const inh = {
      bold: parseInt(st.fontWeight) >= 600,
      italic: st.fontStyle === 'italic',
      sup: false,
      color: toHex(st.color) || '1E293B',
      sz: parseFloat(st.fontSize) * 0.75
    };
    let runs = extractRuns(el, inh, st.textTransform === 'uppercase');
    if (runs.length) {
      runs[0].t = runs[0].t.replace(/^\s+/, '');
      runs[runs.length-1].t = runs[runs.length-1].t.replace(/\s+$/, '');
    }
    return {
      rect: rectOf(el),
      align: st.textAlign === 'center' ? 'ctr' : (st.textAlign === 'right' ? 'r' : 'l'),
      runs: runs.filter(r => r.t.length > 0)
    };
  };

  const boxes = [];
  const boxSels = [
    '.banner', '.banner-orange-bar', '.card', '.card-hdr',
    '.stat-chip', '.callout-bar', '.sota-divider', '.insight-banner',
    '.step-badge', '.design-box', '.meth-col', '.spec-cell',
    '.policy-mini-box', '.limit-box', '.chart-card', '.chart-badge',
    '.final-takeaway', '.footer-rule', '.qr-frame'
  ];
  for (const sel of boxSels) {
    for (const el of document.querySelectorAll(sel)) {
      const st = getComputedStyle(el);
      const bg = toHex(st.backgroundColor);
      const r = rectOf(el);
      const br = parseFloat(st.borderTopLeftRadius) || 0;
      const bw = parseFloat(st.borderTopWidth) || 0;
      const bc = toHex(st.borderTopColor);
      const blw = parseFloat(st.borderLeftWidth) || 0;
      const blc = toHex(st.borderLeftColor);
      const brw = parseFloat(st.borderRightWidth) || 0;
      const brc = toHex(st.borderRightColor);
      let solidBg = bg;
      if (!solidBg && sel === '.banner') solidBg = '13294B';
      boxes.push({
        cls: sel, rect: r, bg: solidBg, radius: br,
        bw, bc, blw, blc, brw, brc,
        isCircle: sel === '.step-badge'
      });
    }
  }

  const textBoxes = [];
  const textSels = [
    '.course-eyebrow', '.poster-title', '.poster-subtitle',
    '.authors-row', '.member-name',
    '.card-hdr-title', '.card-hdr-tag',
    '.stat-chip .val', '.stat-chip .lbl', '.callout-bar',
    '.subhead', '.insight-banner', '.fig-caption',
    '.step-badge', '.step-text', '.design-box',
    '.spec-cell .sk', '.spec-cell .sv',
    '.policy-mini-hdr', '.policy-mini-txt',
    '.chart-title', '.chart-badge', '.chart-note',
    '.final-takeaway', '.footer-left', '.footer-sub', '.qr-txt'
  ];
  for (const sel of textSels) {
    for (const el of document.querySelectorAll(sel)) {
      const info = baseRuns(el);
      const p = padOf(el);
      textBoxes.push({cls: sel, rect: info.rect, pad: p, bg: p.bg, align: info.align, paras: [{runs: info.runs, bullet: null}]});
    }
  }
  const listSels = ['.bullet-list', '.sota-list', '.meth-list', '.limit-list'];
  for (const sel of listSels) {
    for (const ul of document.querySelectorAll(sel)) {
      const items = [...ul.querySelectorAll('li')];
      const paras = items.map(li => {
        const info = baseRuns(li);
        const isDot = sel === '.sota-list' || sel === '.limit-list';
        const bCol = (sel === '.sota-list' && !ul.classList.contains('delta')) ? '13294B' : (sel === '.limit-list' ? 'DC2626' : (sel === '.meth-list' ? '13294B' : 'FF5F05'));
        return {
          runs: info.runs,
          bulletChar: isDot ? '• ' : '▸ ',
          bulletColor: bCol,
          sz: info.runs[0]?.sz || 18
        };
      });
      textBoxes.push({cls: sel, rect: rectOf(ul), align: 'l', paras});
    }
  }

  const tblEl = document.querySelector('.fair-table');
  const table = tblEl ? {
    rect: rectOf(tblEl),
    colWidths: [...tblEl.querySelectorAll('thead th')].map(th => rectOf(th).w),
    rows: [...tblEl.querySelectorAll('tr')].map(tr => {
      const isHdr = !!tr.closest('thead');
      let bg = isHdr ? '13294B' : (tr.classList.contains('best-row') ? 'EEF3FA' : (tr.classList.contains('starve-row') ? 'FFF7ED' : null));
      return {
        h: rectOf(tr).h,
        cells: [...tr.children].map(td => {
          const tdBg = bg || toHex(getComputedStyle(td).backgroundColor) || 'F8FAFC';
          return {bg: tdBg, info: baseRuns(td)};
        })
      };
    })
  } : null;

  const pics = [];
  for (const el of document.querySelectorAll('.member-avatar')) {
    const img = el.querySelector('img');
    pics.push({kind: 'avatar', rect: rectOf(el), alt: img.alt});
  }
  const svgEls = [
    ['uiuc_i', document.querySelector('.uiuc-brand svg')],
    ['arch_poster', document.querySelector('.arch-frame svg')],
    ['qr_repo', document.querySelector('.qr-frame svg')],
  ];
  document.querySelectorAll('.chart-svg-wrap svg').forEach((s, idx) => svgEls.push([`fig${idx+1}_poster`, s]));
  for (const [name, s] of svgEls) {
    if (s) pics.push({kind: 'svg', name, rect: rectOf(s)});
  }

  return JSON.stringify({boxes, textBoxes, table, pics});
})()
"""#

class Dumper: NSObject, WKNavigationDelegate {
    var done = false
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        webView.evaluateJavaScript(js) { res, err in
            if let s = res as? String {
                try! s.write(toFile: "/tmp/poster_dom.json", atomically: true, encoding: .utf8)
            }
            self.done = true
        }
    }
}
let app = NSApplication.shared
let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 2880, height: 3840))
let d = Dumper()
wv.navigationDelegate = d
wv.loadFileURL(URL(fileURLWithPath: FileManager.default.currentDirectoryPath + "/poster/poster.html"), allowingReadAccessTo: URL(fileURLWithPath: FileManager.default.currentDirectoryPath + "/poster"))
let start = Date()
while !d.done && Date().timeIntervalSince(start) < 8.0 {
    RunLoop.main.run(mode: .default, before: Date(timeIntervalSinceNow: 0.05))
}
'''


def extract_dom():
    subprocess.run(["swift", "-"], input=SWIFT_DOM_DUMPER, text=True, check=True)
    return json.load(open(DOM_JSON, encoding="utf-8"))

EMU_PER_PX = 9525  # 914400 EMU/in / 96 px/in


def emu(px):
    return int(round(px * EMU_PER_PX))


def prepare_media():
    os.makedirs("/tmp/pptx_media", exist_ok=True)
    # 1. Pre-trimmed 1:1 square portraits get 1:1 exact framing; non-square inputs center top-weighted
    members = [
        ("Hieu Nguyen", "poster/assets/member_1_hieu.jpg", "member_1.jpg"),
        ("Nikunj Mall", "poster/assets/member_2_nikunj.jpg", "member_2.jpg"),
        ("Konstantinos Kafousis", "poster/assets/member_3_kostas.jpg", "member_3.jpg"),
        ("Javier Diego", "poster/assets/member_4_javier.jpg", "member_4.jpg"),
    ]
    avatar_map = {}
    for alt, src, dst in members:
        im = Image.open(src).convert("RGB")
        W, H = im.size
        if W == H:
            crop = im.resize((800, 800), Image.Resampling.LANCZOS).convert("RGBA")
        else:
            side = min(W, H)
            x0 = max(0, (W - side) // 2)
            y0 = max(0, min(H - side, int((H - side) * 0.25)))
            crop = im.crop((x0, y0, x0 + side, y0 + side)).resize((800, 800), Image.Resampling.LANCZOS).convert("RGBA")
        # Bake crisp circular alpha mask + #E4E9F0 ring so QuickLook, Keynote, Slides, and PowerPoint all show circles
        mask = Image.new("L", (800, 800), 0)
        ImageDraw.Draw(mask).ellipse((6, 6, 793, 793), fill=255)
        ring = Image.new("RGBA", (800, 800), (0, 0, 0, 0))
        ImageDraw.Draw(ring).ellipse((6, 6, 793, 793), fill=(228, 233, 240, 255))
        ring.paste(crop, (0, 0), mask)
        # Overlay crisp #E4E9F0 circular ring stroke on top
        ImageDraw.Draw(ring).ellipse((8, 8, 791, 791), outline=(228, 233, 240, 255), width=22)
        out_p = os.path.join("/tmp/pptx_media", dst.replace(".jpg", ".png"))
        ring.save(out_p, format="PNG")
        avatar_map[alt] = out_p

    # 2. Render crisp 300+ DPI PNGs from our SVGs
    svg_targets = {
        "uiuc_i": ("poster/assets/uiuc_i.svg", 900),
        "arch_poster": ("poster/assets/arch_poster.svg", 6400),
        "fig1_poster": ("poster/assets/fig1_poster.svg", 3400),
        "fig2_poster": ("poster/assets/fig2_poster.svg", 3400),
        "fig3_poster": ("poster/assets/fig3_poster.svg", 3400),
        "fig4_poster": ("poster/assets/fig4_poster.svg", 3400),
        "qr_repo": ("poster/assets/qr_repo.svg", 600),
    }
    svg_map = {}
    for name, (src, width_px) in svg_targets.items():
        out_p = os.path.join("/tmp/pptx_media", f"{name}.png")
        subprocess.run(["rsvg-convert", "-w", str(width_px), src, "-o", out_p], check=True)
        svg_map[name] = out_p
    return avatar_map, svg_map


def runs_to_paras_xml(runs, align="l", bullet_char=None, bullet_color=None, bullet_sz=18.0, hanging=False, spc_aft=0):
    # Split runs on explicit '\n' into separate paragraphs
    para_groups = [[]]
    for r in runs:
        parts = r["t"].split("\n")
        for idx, ptxt in enumerate(parts):
            if idx > 0:
                para_groups.append([])
            if ptxt:
                para_groups[-1].append({**r, "t": ptxt})

    xml_paras = []
    for p_idx, pruns in enumerate(para_groups):
        pPr_attrs = [f'algn="{align}"']
        if hanging and p_idx == 0:
            pPr_attrs.append('marL="240000" indent="-240000"')
        pPr_inner = []
        if spc_aft > 0 and p_idx == len(para_groups) - 1:
            pPr_inner.append(f'<a:spcAft><a:spcPts val="{int(round(spc_aft * 100))}"/></a:spcAft>')
        pPr_xml = f'<a:pPr {" ".join(pPr_attrs)}>{"".join(pPr_inner)}<a:buNone/></a:pPr>'

        r_xmls = []
        if bullet_char and p_idx == 0:
            bsz = int(round(bullet_sz * 100))
            r_xmls.append(
                f'<a:r><a:rPr lang="en-US" sz="{bsz}" b="1">'
                f'<a:solidFill><a:srgbClr val="{bullet_color}"/></a:solidFill>'
                f'<a:latin typeface="Arial"/></a:rPr><a:t xml:space="preserve">{escape(bullet_char)}</a:t></a:r>'
            )
        for r in pruns:
            sz = int(round(r["sz"] * 100))
            attrs = [f'lang="en-US"', f'sz="{sz}"']
            if r.get("bold"):
                attrs.append('b="1"')
            if r.get("italic"):
                attrs.append('i="1"')
            if r.get("sup"):
                attrs.append('baseline="30000"')
            col = r.get("color") or "1E293B"
            r_xmls.append(
                f'<a:r><a:rPr {" ".join(attrs)}>'
                f'<a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
                f'<a:latin typeface="Arial"/></a:rPr><a:t xml:space="preserve">{escape(r["t"])}</a:t></a:r>'
            )
        if not r_xmls:
            r_xmls.append('<a:endParaRPr lang="en-US" sz="1200"/>')
        xml_paras.append(f"<a:p>{pPr_xml}{''.join(r_xmls)}</a:p>")
    return "".join(xml_paras)


def make_shape(sid, name, x, y, w, h, fill=None, ln_col=None, ln_w_px=0, geom="rect", adj=None, anchor="t", paras_xml='<a:p><a:endParaRPr lang="en-US"/></a:p>', tx_box=False, pad_lr=0, pad_tb=0):
    x_e, y_e, w_e, h_e = emu(x), emu(y), max(1, emu(w)), max(1, emu(h))
    av_xml = f'<a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst>' if adj is not None else "<a:avLst/>"
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
    if ln_col and ln_w_px > 0:
        ln_xml = f'<a:ln w="{emu(ln_w_px)}"><a:solidFill><a:srgbClr val="{ln_col}"/></a:solidFill></a:ln>'
    else:
        ln_xml = "<a:ln><a:noFill/></a:ln>"
    c_nv_sp = '<p:cNvSpPr txBox="1"/>' if tx_box else "<p:cNvSpPr/>"
    wrap = 'wrap="square"' if tx_box else 'wrap="none"'
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/>{c_nv_sp}<p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x_e}" y="{y_e}"/><a:ext cx="{w_e}" cy="{h_e}"/></a:xfrm>'
        f'<a:prstGeom prst="{geom}">{av_xml}</a:prstGeom>{fill_xml}{ln_xml}</p:spPr>'
        f'<p:txBody><a:bodyPr {wrap} lIns="{emu(pad_lr)}" tIns="{emu(pad_tb)}" rIns="{emu(pad_lr)}" bIns="{emu(pad_tb)}" anchor="{anchor}"/><a:lstStyle/>{paras_xml}</p:txBody></p:sp>'
    )


def make_pic(sid, name, rid, x, y, w, h, ellipse=False, border_col=None, border_w_px=0):
    x_e, y_e, w_e, h_e = emu(x), emu(y), max(1, emu(w)), max(1, emu(h))
    geom = "ellipse" if ellipse else "rect"
    ln_xml = (
        f'<a:ln w="{emu(border_w_px)}"><a:solidFill><a:srgbClr val="{border_col}"/></a:solidFill></a:ln>'
        if border_col and border_w_px > 0
        else "<a:ln><a:noFill/></a:ln>"
    )
    return (
        f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="{escape(name)}"/>'
        f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{x_e}" y="{y_e}"/><a:ext cx="{w_e}" cy="{h_e}"/></a:xfrm>'
        f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>{ln_xml}</p:spPr></p:pic>'
    )


def make_table(sid, tbl_data):
    r = tbl_data["rect"]
    x_e, y_e, w_e, h_e = emu(r["x"]), emu(r["y"]), emu(r["w"]), emu(r["h"])
    grid_cols = "".join(f'<a:gridCol w="{emu(cw)}"/>' for cw in tbl_data["colWidths"])
    rows_xml = []
    for row in tbl_data["rows"]:
        tcs = []
        for cell in row["cells"]:
            paras = runs_to_paras_xml(cell["info"]["runs"], align="l")
            tcs.append(
                f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{paras}</a:txBody>'
                f'<a:tcPr marL="76200" marR="76200" marT="36000" marB="36000" anchor="ctr">'
                f'<a:lnB w="9525"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnB>'
                f'<a:solidFill><a:srgbClr val="{cell["bg"]}"/></a:solidFill>'
                f'</a:tcPr></a:tc>'
            )
        rows_xml.append(f'<a:tr h="{emu(row["h"])}">{"".join(tcs)}</a:tr>')
    return (
        f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{sid}" name="FairnessTable"/>'
        f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
        f'<p:xfrm><a:off x="{x_e}" y="{y_e}"/><a:ext cx="{w_e}" cy="{h_e}"/></p:xfrm>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
        f'<a:tbl><a:tblPr/><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(rows_xml)}</a:tbl>'
        f'</a:graphicData></a:graphic></p:graphicFrame>'
    )


def main():
    dom = extract_dom()
    avatar_map, svg_map = prepare_media()

    shapes = []
    sid = 2

    def next_id():
        nonlocal sid
        cur = sid
        sid += 1
        return cur

    # 1. Background cards & boxes (preserve paint order)
    for idx, b in enumerate(dom["boxes"]):
        cls = b["cls"]
        r = b["rect"]
        if cls == ".meth-col":
            # Only right vertical divider rule
            shapes.append(
                make_shape(
                    next_id(), "MethDivider",
                    r["x"] + r["w"] - 1.5, r["y"], 1.5, r["h"],
                    fill="E2E8F0",
                )
            )
            continue

        is_circle = b.get("isCircle", False)
        geom = "ellipse" if is_circle else ("roundRect" if b["radius"] > 2 else "rect")
        adj = None
        if geom == "roundRect":
            min_dim = max(1.0, min(r["w"], r["h"]))
            adj = min(50000, int(round((b["radius"] / min_dim) * 100000)))

        # Regular border
        ln_col = b["bc"] if b["bw"] > 0 else None
        ln_w = b["bw"] if b["bw"] > 0 else 0
        # For boxes with thick left accent border, draw card with thin/no border + thick left bar overlay
        has_left_accent = b["blw"] >= 4 and (b["blw"] > b["bw"] or cls in (".callout-bar", ".insight-banner", ".spec-cell", ".limit-box"))
        if has_left_accent:
            ln_col = b["bc"] if b["bw"] > 0 and b["bw"] < 3 else None
            ln_w = b["bw"] if ln_col else 0

        if cls in (".step-badge", ".chart-badge"):
            # Handled below with centered text inside the colored pill/circle
            continue

        shapes.append(
            make_shape(
                next_id(), f"Box_{cls.strip('.')}_{idx}",
                r["x"], r["y"], r["w"], r["h"],
                fill=b["bg"], ln_col=ln_col, ln_w_px=ln_w, geom=geom, adj=adj,
            )
        )
        if has_left_accent and b["blc"]:
            shapes.append(
                make_shape(
                    next_id(), f"Accent_{cls.strip('.')}_{idx}",
                    r["x"], r["y"] + 2, b["blw"], max(4, r["h"] - 4),
                    fill=b["blc"], geom="rect",
                )
            )

    # 2. Pictures (avatars + high-res rendered SVGs)
    media_files = []  # list of (zip_media_name, local_path, rid)
    rid_idx = 2
    for idx, p in enumerate(dom["pics"]):
        r = p["rect"]
        rid = f"rId{rid_idx}"
        rid_idx += 1
        if p["kind"] == "avatar":
            src = avatar_map[p["alt"]]
            mname = f"avatar_{idx+1}.png"
            media_files.append((mname, src, rid))
            shapes.append(
                make_pic(
                    next_id(), f"Photo_{p['alt']}", rid,
                    r["x"], r["y"], r["w"], r["h"],
                    ellipse=False,
                )
            )
        else:
            name = p["name"]
            src = svg_map[name]
            mname = f"{name}.png"
            media_files.append((mname, src, rid))
            shapes.append(
                make_pic(
                    next_id(), f"Fig_{name}", rid,
                    r["x"], r["y"], r["w"], r["h"],
                )
            )

    # 3. Editable TextBoxes (paragraphs & multi-bullet lists)
    for idx, tb in enumerate(dom["textBoxes"]):
        cls = tb["cls"]
        r = tb["rect"]
        paras = tb["paras"]
        pad = tb.get("pad", {})
        pl = pad.get("l", 0)
        pt_pad = pad.get("t", 0)
        pr = pad.get("r", 0)
        pb = pad.get("b", 0)

        is_badge = cls in (".step-badge", ".chart-badge")
        fill = tb.get("bg") if is_badge else None
        geom = "ellipse" if cls == ".step-badge" else ("roundRect" if cls == ".chart-badge" else "rect")
        adj = 50000 if cls == ".chart-badge" else None
        anchor = "ctr" if is_badge or cls in (".card-hdr-title", ".card-hdr-tag", ".stat-chip .val", ".stat-chip .lbl") else "t"

        if cls in (".bullet-list", ".sota-list", ".meth-list", ".limit-list"):
            gap_pt = 10.0 if cls == ".bullet-list" else (8.0 if cls in (".sota-list", ".meth-list") else 5.0)
            pxml = "".join(
                runs_to_paras_xml(
                    p["runs"],
                    align="l",
                    bullet_char=p["bulletChar"],
                    bullet_color=p["bulletColor"],
                    bullet_sz=p["sz"],
                    hanging=True,
                    spc_aft=gap_pt if pi < len(paras) - 1 else 0,
                )
                for pi, p in enumerate(paras)
            )
            shapes.append(
                make_shape(
                    next_id(), f"Text_{cls.strip(' .')}_{idx}",
                    r["x"], r["y"], r["w"] + 12, r["h"] + 18,
                    paras_xml=pxml, tx_box=True, anchor="t",
                )
            )
        else:
            runs = paras[0]["runs"]
            if cls == ".card-hdr-title" and len(runs) >= 2 and runs[0]["t"].strip().isdigit():
                runs[0] = {**runs[0], "t": runs[0]["t"].strip() + "  "}
            pxml = runs_to_paras_xml(runs, align="ctr" if is_badge else tb["align"])
            if is_badge:
                shapes.append(
                    make_shape(
                        next_id(), f"Badge_{cls.strip(' .')}_{idx}",
                        r["x"] - 2, r["y"], r["w"] + 8, r["h"] + 2,
                        fill=fill, geom=geom, adj=adj, paras_xml=pxml, tx_box=(cls == ".chart-badge"), anchor="ctr",
                    )
                )
            else:
                # Apply CSS left/right/top/bottom padding so text stays nicely inside accented boxes
                tx_x = r["x"] + pl
                tx_y = r["y"] + pt_pad
                tx_w = max(20, r["w"] - pl - pr) + 12
                tx_h = max(12, r["h"] - pt_pad - pb) + 10
                shapes.append(
                    make_shape(
                        next_id(), f"Text_{cls.strip(' .')}_{idx}",
                        tx_x, tx_y, tx_w, tx_h,
                        paras_xml=pxml, tx_box=True, anchor=anchor,
                    )
                )

    # 4. Native Editable PowerPoint Table (.fair-table)
    if dom["table"]:
        shapes.append(make_table(next_id(), dom["table"]))

    # Assemble slide1.xml
    slide_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="F4F6F9"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
        '<p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        + "".join(shapes)
        + '</p:spTree></p:cSld></p:sld>'
    )
    # Validate XML well-formedness before writing
    ET.fromstring(slide_xml)

    rels_items = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout7.xml"/>'
    ]
    for mname, _, rid in media_files:
        rels_items.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{mname}"/>'
        )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(rels_items)
        + "</Relationships>"
    )
    ET.fromstring(rels_xml)

    pres_xml = None
    with zipfile.ZipFile(TEMPLATE_PPTX, "r") as zin:
        pres_raw = zin.read("ppt/presentation.xml").decode("utf-8")
        cx_emu = SLIDE_W_IN * 914400
        cy_emu = SLIDE_H_IN * 914400
        pres_xml = re.sub(
            r'(<p:sldSz\b[^>]*?)\bcx="\d+"\s+cy="\d+"',
            rf'\1cx="{cx_emu}" cy="{cy_emu}"',
            pres_raw,
        )
        ET.fromstring(pres_xml)

    with zipfile.ZipFile(TEMPLATE_PPTX, "r") as zin, zipfile.ZipFile(OUT_PPTX, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename in ("ppt/slides/slide1.xml", "ppt/slides/_rels/slide1.xml.rels", "ppt/presentation.xml") or item.filename.startswith("ppt/media/"):
                continue
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("ppt/presentation.xml", pres_xml.encode("utf-8"))
        zout.writestr("ppt/slides/slide1.xml", slide_xml.encode("utf-8"))
        zout.writestr("ppt/slides/_rels/slide1.xml.rels", rels_xml.encode("utf-8"))
        for mname, local_path, _ in media_files:
            zout.write(local_path, f"ppt/media/{mname}")

    print(f"Wrote {OUT_PPTX} ({os.path.getsize(OUT_PPTX):,} bytes, {sid - 2} shapes/pics/table)")


if __name__ == "__main__":
    main()
