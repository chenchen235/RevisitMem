/* Interactive components for the RevisitMem project page */
(function () {
  // 1. Interactive Before / After FFT Geographic Prior Alignment Slider
  const scenes = {
    lasvegas: {
      before: "assets/lv_misaligned_hd.jpg",
      after: "assets/lv_aligned_hd.jpg",
      labelBefore: "Unaligned Prior · 16 m Shift (Red)",
      labelAfter: "FFT Aligned · 0 px Error (Blue)",
      badge: "P@5: 35.1% → <strong>37.6%</strong> · Old-bldg error: 22.2% → <strong>7.5%</strong>",
      caption:
        "In Las Vegas (256 × 256 m PlanetScope crop), a 16 m (4 px) cross-source shift places vector outlines onto dark streets and drops DINOv3 P@5 to 35.1%. Label-free FFT alignment snaps footprints onto rooftops in 0.18 s (0 px error), cutting old-building errors by two-thirds (22.2% → 7.5%) and restoring 37.6% P@5.",
    },
    dhaka: {
      before: "assets/dhaka_osm_raw_hd.jpg",
      after: "assets/dhaka_osm_aligned_hd.jpg",
      labelBefore: "Raw 2017 OSM · 18.0 m Shift (Red)",
      labelAfter: "FFT Aligned · 0 px Recovery (Blue)",
      badge: "Real 2017-01-01 OSM · Exact <strong>0 px recovery</strong> on 8/10 mapped tiles",
      caption:
        "In Dhaka (256 × 256 m PlanetScope crop), real historical 2017-01-01 OpenStreetMap footprints exhibit a genuine 18.0 m cross-source georeferencing offset relative to PlanetScope mosaics. Label-free FFT alignment against t=1 calibrated roof quality snaps footprints cleanly onto building roofs with exact 0 px residual error.",
    },
  };

  const stage = document.getElementById("compare-stage");
  const overlay = document.getElementById("compare-overlay");
  const divider = document.getElementById("compare-divider");
  const imgBefore = document.getElementById("img-before");
  const imgAfter = document.getElementById("img-after");
  const lblBefore = document.getElementById("label-before");
  const lblAfter = document.getElementById("label-after");
  const badge = document.getElementById("scene-badge");
  const caption = document.getElementById("demo-caption");

  let dragging = false;
  function setSplit(pct) {
    const clamped = Math.max(4, Math.min(96, pct));
    overlay.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    divider.style.left = `${clamped}%`;
  }
  function updateFromClientX(clientX) {
    const rect = stage.getBoundingClientRect();
    setSplit(((clientX - rect.left) / rect.width) * 100);
  }
  if (stage) {
    stage.addEventListener("pointerdown", (e) => {
      dragging = true;
      stage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });
    stage.addEventListener("pointermove", (e) => {
      if (dragging) updateFromClientX(e.clientX);
    });
    stage.addEventListener("pointerup", () => {
      dragging = false;
    });
  }

  document.querySelectorAll(".scene-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".scene-tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const sc = scenes[btn.dataset.scene];
      imgBefore.src = sc.before;
      imgAfter.src = sc.after;
      lblBefore.textContent = sc.labelBefore;
      lblAfter.textContent = sc.labelAfter;
      badge.innerHTML = sc.badge;
      caption.textContent = sc.caption;
      setSplit(50);
    });
  });

  // 2. Quantitative Results Tab Switcher
  document.querySelectorAll(".res-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".res-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".res-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      const panel = document.getElementById(tab.dataset.panel);
      if (panel) panel.classList.add("active");
    });
  });

  // 3. Interactive Planetary-Scale Storage Calculator
  const TILE_KM2 = 18.027;
  const CNN_REF_MB = 188.744;
  const tiers = {
    extreme:    { mb: 0.233,   acc: "42.7% P@1 · 31.2% P@5" },
    ultra:      { mb: 0.308,   acc: "42.9% P@1 · 31.5% P@5" },
    compact:    { mb: 1.462,   acc: "40.8% P@1 · 32.7% P@5" },
    lossless:   { mb: 3.638,   acc: "40.8% P@1 · 32.8% P@5" },
    maponly:    { mb: 0.0317,  acc: "42.9% P@1 · 32.9% P@5 (w/ WebP-LL)" },
    dinov3feat: { mb: 100.663, acc: "Backbone-locked 1× full-tile latent cache" },
    weights:    { mb: 106.400, acc: "Per-place model copy" },
    r18feat:    { mb: 188.744, acc: "Backbone-locked latent cache" },
  };

  function fmtBytesMB(mb) {
    if (mb < 1.0) return `${(mb * 1000).toFixed(1)} KB`;
    if (mb < 1000.0) return `${mb.toFixed(mb < 10 ? 2 : 1)} MB`;
    const gb = mb / 1000.0;
    if (gb < 1000.0) return `${gb.toFixed(gb < 100 ? 1 : 0)} GB`;
    return `${(gb / 1000.0).toFixed(1)} TB`;
  }

  const tierSelect = document.getElementById("tier-select");
  const scaleSelect = document.getElementById("scale-select");
  const calcTotal = document.getElementById("calc-total");
  const calcRatio = document.getElementById("calc-ratio");
  const calcAcc = document.getElementById("calc-acc");

  function refreshCalc() {
    const t = tiers[tierSelect.value];
    const areaKm2 = parseFloat(scaleSelect.value);
    const totalMb = (t.mb / TILE_KM2) * areaKm2;
    const ratio = CNN_REF_MB / t.mb;
    calcTotal.textContent = fmtBytesMB(totalMb);
    calcRatio.textContent = ratio >= 1.05 ? `${Math.round(ratio).toLocaleString()}× smaller` : "1× (baseline)";
    calcAcc.textContent = t.acc;
  }
  if (tierSelect && scaleSelect) {
    tierSelect.addEventListener("change", refreshCalc);
    scaleSelect.addEventListener("change", refreshCalc);
    refreshCalc();
  }

  // 4. One-click BibTeX Copy
  const copyBtn = document.getElementById("copy-bib");
  const bibContent = document.getElementById("bib-content");
  if (copyBtn && bibContent) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibContent.innerText.trim());
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy BibTeX"; }, 1800);
      } catch {
        copyBtn.textContent = "Select & Copy";
      }
    });
  }
})();
