import init, * as wasm from "./pkg/leosop_wasm.js?v=0.1.13";

const $ = (id) => document.getElementById(id);
const num = (id) => parseFloat($(id).value);
const css = (name, fallback) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

function fmt(x, d = 2) {
  return Number.isFinite(x) ? x.toFixed(d) : "—";
}

function showError(el, e) {
  el.className = "result error";
  el.textContent = "错误: " + (e && e.message ? e.message : e);
}

function renderTable(el, headers, rows) {
  el.innerHTML =
    `<table><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("") +
    `</tbody></table>`;
}

function parseTle(text) {
  const lines = text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  const out = [];
  let i = 0;
  while (i + 2 < lines.length) {
    if (lines[i + 1].startsWith("1 ") && lines[i + 2].startsWith("2 ")) {
      out.push({ name: lines[i], l1: lines[i + 1], l2: lines[i + 2] });
      i += 3;
    } else {
      i += 1;
    }
  }
  return out;
}

const chartLayout = (title, xt, yt) => ({
  title: { text: title, font: { size: 14 } },
  paper_bgcolor: css("--dark", "#0D1721"),
  plot_bgcolor: css("--dark", "#0D1721"),
  font: { color: css("--navy", "#F1F5F9"), size: 12 },
  xaxis: { title: xt, gridcolor: css("--line", "#3F4851"), zerolinecolor: css("--line", "#3F4851") },
  yaxis: { title: yt, gridcolor: css("--line", "#3F4851"), zerolinecolor: css("--line", "#3F4851") },
  margin: { l: 62, r: 20, t: 42, b: 48 },
  legend: { orientation: "h" },
});

async function boot() {
  $("version").textContent = "v" + wasm.version();

  const tleText = wasm.bundled_tle();
  document.querySelectorAll(".tle-input").forEach((el) => (el.value = tleText));

  const entries = parseTle(tleText);
  $("doppler-select").innerHTML = entries
    .map((e, i) => `<option value="${i}">${e.name}</option>`)
    .join("");
  $("globe-start").value = Math.floor(Date.now() / 1000);

  // Tabs
  document.querySelectorAll("#tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#tabs button").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // ---- TDOA ----
  $("btn-tdoa").addEventListener("click", () => {
    const out = $("tdoa-result");
    try {
      const n = parseInt($("tdoa-n").value, 10);
      const demo = wasm.demo_tdoa_case(n, num("tdoa-noise"), parseInt($("tdoa-seed").value, 10));
      const res = wasm.solve_tdoa(demo.sat_positions, demo.reference, demo.tdoa_ns);
      const truth = wasm.ecef_to_latlon(...demo.true_position);
      out.className = "result";
      out.innerHTML = `
        <div class="kv"><span>解算位置</span><b>${fmt(res.lat_deg, 6)}°, ${fmt(res.lon_deg, 6)}°, ${fmt(res.alt_m, 1)} m</b></div>
        <div class="kv"><span>真值位置</span><b>${fmt(truth[0], 6)}°, ${fmt(truth[1], 6)}°, ${fmt(truth[2], 1)} m</b></div>
        <div class="kv"><span>钟差</span><b>${fmt(res.clock_bias_ns, 2)} ns</b></div>
        <div class="kv"><span>RMS 残差</span><b>${fmt(res.rms_m, 2)} m</b></div>
        <div class="kv"><span>GDOP / PDOP</span><b>${fmt(res.gdop, 2)} / ${fmt(res.pdop, 2)}</b></div>
        <div class="kv"><span>收敛</span><b>${res.converged ? "✓" : "✗"}</b></div>`;
      const rows = [];
      for (let i = 0; i < demo.tdoa_ns.length; i++) {
        const x = demo.sat_positions[3 * i] / 1000;
        const y = demo.sat_positions[3 * i + 1] / 1000;
        const z = demo.sat_positions[3 * i + 2] / 1000;
        rows.push([i, `${x.toFixed(0)}, ${y.toFixed(0)}, ${z.toFixed(0)}`, demo.tdoa_ns[i].toFixed(2)]);
      }
      renderTable($("tdoa-table"), ["#", "ECEF [km]", "TDOA [ns]"], rows);
    } catch (e) {
      showError(out, e);
    }
  });

  // ---- E2E ----
  $("btn-e2e").addEventListener("click", () => {
    const out = $("e2e-result");
    out.className = "result";
    out.textContent = "计算中…";
    setTimeout(() => {
      try {
        const r = wasm.simulate_e2e(
          parseInt($("e2e-n").value, 10),
          num("e2e-snr"),
          parseInt($("e2e-seed").value, 10),
        );
        out.innerHTML = `
          <div class="kv"><span>3D 误差</span><b>${fmt(r.error_3d_m, 2)} m</b></div>
          <div class="kv"><span>E / N / U 误差</span><b>${fmt(r.error_enu_m[0], 2)} / ${fmt(r.error_enu_m[1], 2)} / ${fmt(r.error_enu_m[2], 2)} m</b></div>
          <div class="kv"><span>TDOA RMS</span><b>${fmt(r.tdoa_rms_ns, 2)} ns</b></div>
          <div class="kv"><span>求解残差 RMS</span><b>${fmt(r.solver_rms_m, 2)} m</b></div>
          <div class="kv"><span>GDOP</span><b>${fmt(r.gdop, 2)}</b></div>
          <div class="kv"><span>卫星数 / 收敛</span><b>${r.n_satellites} / ${r.converged ? "✓" : "✗"}</b></div>`;
      } catch (e) {
        showError(out, e);
      }
    }, 20);
  });

  // ---- Monte Carlo ----
  $("btn-mc").addEventListener("click", () => {
    const out = $("mc-summary");
    out.className = "result";
    out.textContent = "计算中…";
    setTimeout(() => {
      try {
        const r = wasm.monte_carlo_snr(
          parseInt($("mc-n").value, 10),
          parseInt($("mc-steps").value, 10),
          parseInt($("mc-trials").value, 10),
          parseInt($("mc-seed").value, 10),
        );
        const best = Math.min(...r.error_3d_mean);
        out.innerHTML = `
          <div class="kv"><span>扫描参数</span><b>${r.parameter_name}</b></div>
          <div class="kv"><span>最佳 3D 误差</span><b>${fmt(best, 2)} m</b></div>
          <div class="kv"><span>最小收敛率</span><b>${fmt(Math.min(...r.convergence_rate) * 100, 1)} %</b></div>`;
        Plotly.newPlot(
          "mc-chart",
          [
            { x: r.parameter_values, y: r.error_3d_mean, type: "scatter", mode: "lines+markers", name: "3D 均值", line: { color: css("--primary", "#007BFF") } },
            { x: r.parameter_values, y: r.error_3d_p95, type: "scatter", mode: "lines+markers", name: "3D P95", line: { color: css("--secondary", "#FF3733"), dash: "dot" } },
            { x: r.parameter_values, y: r.error_h_mean, type: "scatter", mode: "lines", name: "水平", line: { color: css("--success", "#176E55") } },
            { x: r.parameter_values, y: r.error_v_mean, type: "scatter", mode: "lines", name: "垂直", line: { color: css("--accent", "#F4F764") } },
          ],
          chartLayout("位置误差 vs " + r.parameter_name, r.parameter_name, "误差 [m]"),
        );
      } catch (e) {
        showError(out, e);
      }
    }, 20);
  });

  // ---- Doppler ----
  $("btn-doppler").addEventListener("click", () => {
    const out = $("doppler-summary");
    try {
      const list = parseTle($("doppler-tle").value);
      const idx = parseInt($("doppler-select").value || "0", 10);
      const e = list[Math.min(idx, list.length - 1)];
      if (!e) throw new Error("TLE 为空");
      const freq = num("doppler-freq") * 1e9;
      const r = wasm.doppler_from_tle(
        e.l1, e.l2,
        num("doppler-lat"), num("doppler-lon"), num("doppler-alt"),
        Date.now() / 1000, num("doppler-dur"), num("doppler-step"), freq,
      );
      const maxD = Math.max(...r.doppler_hz.map((x) => Math.abs(x)));
      const minR = Math.min(...r.range_m);
      out.className = "result";
      out.innerHTML = `
        <div class="kv"><span>卫星</span><b>${e.name}</b></div>
        <div class="kv"><span>最大多普勒</span><b>${fmt(maxD / 1e3, 2)} kHz</b></div>
        <div class="kv"><span>最小距离</span><b>${fmt(minR / 1e3, 0)} km</b></div>`;
      Plotly.newPlot(
        "doppler-chart",
        [{ x: r.times_s.map((t) => t / 60), y: r.doppler_hz.map((f) => f / 1e3), type: "scatter", mode: "lines", name: "Doppler", line: { color: css("--primary", "#007BFF"), width: 2 } }],
        chartLayout("多普勒曲线", "时间 [min]", "多普勒 [kHz]"),
      );
    } catch (e) {
      showError(out, e);
    }
  });

  // ---- Orbit ----
  const orbitArgs = () => [
    $("orbit-tle").value,
    num("orbit-lat"), num("orbit-lon"), num("orbit-alt"),
    Date.now() / 1000, num("orbit-minel"),
  ];

  $("btn-visible").addEventListener("click", () => {
    const out = $("orbit-summary");
    try {
      const rows = wasm.visible_from_tle(...orbitArgs());
      out.className = "result";
      out.innerHTML = `<div class="kv"><span>可见卫星</span><b>${rows.length}</b></div>`;
      renderTable(
        $("orbit-table"),
        ["NORAD", "名称", "仰角", "方位", "距离 [km]", "多普勒 [kHz]"],
        rows.slice(0, 60).map((s) => [s.norad_id, s.name, fmt(s.elevation_deg, 1) + "°", fmt(s.azimuth_deg, 1) + "°", fmt(s.range_km, 0), fmt(s.doppler_hz / 1e3, 1)]),
      );
    } catch (e) {
      showError(out, e);
    }
  });

  $("btn-passes").addEventListener("click", () => {
    const out = $("orbit-summary");
    try {
      const rows = wasm.passes_from_tle(
        $("orbit-tle").value,
        num("orbit-lat"), num("orbit-lon"), num("orbit-alt"),
        Date.now() / 1000, num("orbit-hours"), num("orbit-minel"), 10,
      );
      out.className = "result";
      out.innerHTML = `<div class="kv"><span>过境数</span><b>${rows.length}</b></div>`;
      const t = (u) => new Date(u * 1000).toLocaleTimeString();
      renderTable(
        $("orbit-table"),
        ["NORAD", "名称", "升起", "峰值", "落下", "峰值仰角", "时长 [s]"],
        rows.slice(0, 60).map((p) => [p.norad_id, p.name, t(p.rise_unix), t(p.peak_unix), t(p.set_unix), fmt(p.peak_elevation_deg, 1) + "°", fmt(p.duration_s, 0)]),
      );
    } catch (e) {
      showError(out, e);
    }
  });

  // ---- Spectrum ----
  function plotPsd(r) {
    const peak = r.power_db.indexOf(Math.max(...r.power_db));
    $("spec-summary").className = "result";
    $("spec-summary").innerHTML = `
      <div class="kv"><span>RBW</span><b>${fmt(r.rbw_hz, 1)} Hz</b></div>
      <div class="kv"><span>峰值频率</span><b>${fmt(r.freqs_hz[peak] / 1e6, 4)} MHz</b></div>
      <div class="kv"><span>峰值功率</span><b>${fmt(r.power_db[peak], 1)} dB</b></div>`;
    Plotly.newPlot(
      "spec-chart",
      [{ x: r.freqs_hz.map((f) => f / 1e6), y: r.power_db, type: "scatter", mode: "lines", name: "PSD", line: { color: css("--primary", "#007BFF"), width: 1 } }],
      chartLayout("Welch PSD", "频率 [MHz]", "功率 [dB]"),
    );
  }

  $("btn-spec-demo").addEventListener("click", () => {
    try {
      const fs = num("spec-rate") * 1e6;
      const nfft = parseInt($("spec-nfft").value, 10);
      const n = Math.max(nfft * 8, 65536);
      const iq = new Float64Array(2 * n);
      for (let i = 0; i < n; i++) {
        const ph = 2 * Math.PI * 0.2e6 * (i / fs);
        const noise = () => (Math.random() - 0.5) * 0.02;
        iq[2 * i] = Math.cos(ph) + noise();
        iq[2 * i + 1] = Math.sin(ph) + noise();
      }
      plotPsd(wasm.iq_psd(iq, fs, nfft));
    } catch (e) {
      showError($("spec-summary"), e);
    }
  });

  $("spec-file").addEventListener("change", async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      const f32 = new Float32Array(buf);
      const nfft = parseInt($("spec-nfft").value, 10);
      const maxFloats = Math.min(f32.length, nfft * 2 * 32);
      const iq = new Float64Array(maxFloats);
      iq.set(f32.subarray(0, maxFloats));
      plotPsd(wasm.iq_psd(iq, num("spec-rate") * 1e6, nfft));
    } catch (e) {
      showError($("spec-summary"), e);
    }
  });

  // ================= A. IQ analysis =================
  let currentIq = null;
  let currentFs = 2.4e6;

  function demoIq(fs, n) {
    const iq = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      const t = i / fs;
      const ph = 2 * Math.PI * (200e3 * t + 25e3 * t * t);
      const noise = () => (Math.random() - 0.5) * 0.03;
      iq[2 * i] = Math.cos(ph) + noise();
      iq[2 * i + 1] = Math.sin(ph) + noise();
    }
    return iq;
  }

  function renderIq(iq, fs, nfft) {
    const summary = $("iq-summary");
    summary.className = "result";
    summary.innerHTML = `<div class="kv"><span>采样率 / FFT</span><b>${fmt(fs / 1e6, 2)} MS/s / ${nfft}</b></div>`;

    const psd = wasm.iq_psd(iq, fs, nfft);
    Plotly.newPlot(
      "iq-psd-chart",
      [{ x: psd.freqs_hz.map((f) => f / 1e6), y: psd.power_db, type: "scatter", mode: "lines", line: { color: css("--primary", "#007BFF"), width: 1 } }],
      chartLayout("Welch PSD", "频率 [MHz]", "功率 [dB]"),
    );

    const q = wasm.iq_quality(iq, fs, nfft);
    $("iq-quality").className = "result";
    $("iq-quality").innerHTML = `
      <div class="kv"><span>样本数</span><b>${q.iq.n_samples}</b></div>
      <div class="kv"><span>平均 / 峰值功率</span><b>${fmt(q.iq.mean_power_dbfs, 1)} / ${fmt(q.iq.peak_power_dbfs, 1)} dBFS</b></div>
      <div class="kv"><span>IQ 不平衡 / 相位误差</span><b>${fmt(q.iq.iq_imbalance, 4)} / ${fmt(q.iq.iq_phase_error_deg, 2)}°</b></div>
      <div class="kv"><span>噪声底 / 峰值 SNR</span><b>${fmt(q.spectral.noise_floor_db, 1)} dB / ${fmt(q.spectral.peak_snr_db, 1)} dB</b></div>
      <div class="kv"><span>OBW(99%) / SFDR</span><b>${fmt(q.spectral.occupied_bandwidth_hz / 1e3, 1)} kHz / ${fmt(q.spectral.spurious_free_dynamic_range_db, 1)} dB</b></div>
      ${q.evm ? `<div class="kv"><span>EVM RMS</span><b>${fmt(q.evm.evm_rms_percent, 2)} % (${fmt(q.evm.evm_db, 1)} dB)</b></div>` : ""}`;

    const peaks = wasm.iq_peaks(iq, fs, nfft, 6);
    renderTable(
      $("iq-peaks-table"),
      ["频率 [MHz]", "功率 [dB]", "SNR [dB]", "带宽 [kHz]"],
      peaks.slice(0, 20).map((p) => [fmt(p.freq_hz / 1e6, 4), fmt(p.power_db, 1), fmt(p.snr_db, 1), fmt(p.bandwidth_hz / 1e3, 1)]),
    );

    const det = wasm.iq_detect(iq, fs, 2048, 6);
    renderTable(
      $("iq-detect-table"),
      ["中心 [MHz]", "漂移 [kHz/s]", "置信度", "LEO"],
      det.signals.slice(0, 20).map((d) => [fmt(d.center_freq_hz / 1e6, 4), fmt(d.doppler_rate_hz_s / 1e3, 1), fmt(d.confidence, 2), d.is_leo_candidate ? "✓" : ""]),
    );

    const ofdm = wasm.iq_ofdm(iq, fs);
    $("iq-ofdm-summary").className = "result";
    $("iq-ofdm-summary").innerHTML = `
      <div class="kv"><span>符号时长 T_sym</span><b>${ofdm.t_symbol_s != null ? fmt(ofdm.t_symbol_s * 1e6, 2) + " µs" : "—"}</b></div>
      <div class="kv"><span>有用符号 T_u</span><b>${ofdm.t_useful_s != null ? fmt(ofdm.t_useful_s * 1e6, 2) + " µs" : "—"}</b></div>
      <div class="kv"><span>CP 长度</span><b>${ofdm.t_cp_s != null ? fmt(ofdm.t_cp_s * 1e6, 2) + " µs" : "—"}</b></div>
      <div class="kv"><span>子载波间隔 (CP)</span><b>${ofdm.subcarrier_spacing_hz != null ? fmt(ofdm.subcarrier_spacing_hz / 1e3, 1) + " kHz" : "—"}</b></div>
      <div class="kv"><span>子载波间隔 (PSD)</span><b>${ofdm.psd_spacing_hz != null ? fmt(ofdm.psd_spacing_hz / 1e3, 1) + " kHz" : "—"}</b></div>`;
    Plotly.newPlot(
      "iq-ofdm-chart",
      [{ x: ofdm.delays_s.map((d) => d * 1e6), y: ofdm.correlation, type: "scatter", mode: "lines", line: { color: css("--primary", "#007BFF"), width: 1 } }],
      chartLayout("CP 自相关", "延迟 [µs]", "归一化相关"),
    );

    const wf = wasm.iq_waterfall(iq, fs, 1024, 300);
    const z = [];
    for (let f = 0; f < wf.n_freq; f++) {
      z.push(Array.from(wf.power_dbfs.slice(f * wf.n_time, (f + 1) * wf.n_time)));
    }
    Plotly.newPlot(
      "iq-wf-chart",
      [{ z, x: wf.times_s.map((t) => t * 1e3), y: wf.freqs_hz.map((f) => f / 1e6), type: "heatmap", colorscale: "Viridis" }],
      chartLayout("瀑布图", "时间 [ms]", "频率 [MHz]"),
    );

    const win = Math.max(64, Math.min(4096, Math.floor(iq.length / 4)));
    const dop = wasm.iq_doppler_extract(iq, fs, win);
    Plotly.newPlot(
      "iq-doppler-chart",
      [{ x: dop.times_s.map((t) => t * 1e3), y: dop.freq_offsets_hz.map((f) => f / 1e3), type: "scatter", mode: "lines", line: { color: css("--secondary", "#FF3733"), width: 1 } }],
      chartLayout("多普勒提取", "时间 [ms]", "频偏 [kHz]"),
    );
  }

  $("btn-iq-demo").addEventListener("click", () => {
    try {
      currentFs = num("iq-rate") * 1e6;
      currentIq = demoIq(currentFs, 131072);
      renderIq(currentIq, currentFs, parseInt($("iq-nfft").value, 10));
    } catch (e) {
      showError($("iq-summary"), e);
    }
  });

  $("btn-iq-analyze").addEventListener("click", () => {
    try {
      if (!currentIq) throw new Error("请先上传文件或点击“示例信号”");
      renderIq(currentIq, currentFs, parseInt($("iq-nfft").value, 10));
    } catch (e) {
      showError($("iq-summary"), e);
    }
  });

  $("iq-file").addEventListener("change", async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const decoded = wasm.decode_iq(bytes, $("iq-format").value, parseInt($("iq-max").value, 10));
      currentIq = Float64Array.from(decoded.samples);
      currentFs = num("iq-rate") * 1e6;
      $("iq-summary").className = "result";
      $("iq-summary").innerHTML = `<div class="kv"><span>已加载</span><b>${decoded.n_samples} 样本 (${decoded.format_name})</b></div>`;
      renderIq(currentIq, currentFs, parseInt($("iq-nfft").value, 10));
    } catch (e) {
      showError($("iq-summary"), e);
    }
  });

  // ================= B. Full EKF =================
  $("btn-fekf").addEventListener("click", () => {
    const out = $("fekf-summary");
    out.className = "result";
    out.textContent = "计算中…";
    setTimeout(() => {
      try {
        const r = wasm.simulate_full_ekf(
          parseInt($("fekf-n").value, 10),
          parseInt($("fekf-epochs").value, 10),
          parseInt($("fekf-seed").value, 10),
        );
        out.innerHTML = `
          <div class="kv"><span>状态维度</span><b>${r.n_states}</b></div>
          <div class="kv"><span>最终位置误差</span><b>${fmt(r.final_position_error_m, 2)} m</b></div>
          <div class="kv"><span>最终 ZWD 误差</span><b>${fmt(r.final_zwd_error_m * 100, 2)} cm</b></div>`;
        const x = r.position_errors.map((_, i) => i);
        Plotly.newPlot(
          "fekf-chart",
          [
            { x, y: r.position_errors, type: "scatter", mode: "lines", name: "位置误差 [m]", line: { color: css("--primary", "#007BFF") } },
            { x, y: r.zwd_errors.map((v) => v * 100), type: "scatter", mode: "lines", name: "ZWD 误差 [cm]", line: { color: css("--accent", "#F4F764") } },
          ],
          { ...chartLayout("全状态 EKF 收敛", "历元", "误差"), yaxis: { type: "log", title: "误差", gridcolor: css("--line", "#3F4851") } },
        );
      } catch (e) {
        showError(out, e);
      }
    }, 20);
  });

  // ================= B. Carrier phase =================
  $("btn-cp").addEventListener("click", () => {
    const out = $("cp-summary");
    try {
      const r = wasm.simulate_ambiguity(
        parseInt($("cp-n").value, 10),
        parseInt($("cp-epochs").value, 10),
        parseInt($("cp-seed").value, 10),
      );
      out.className = "result";
      out.innerHTML = `
        <div class="kv"><span>双差个数</span><b>${r.n_dd}</b></div>
        <div class="kv"><span>波长</span><b>${fmt(r.wavelength_mm, 2)} mm</b></div>
        <div class="kv"><span>单历元 固定/正确</span><b>${r.single_success ? "✓" : "✗"} / ${r.single_correct ? "✓" : "✗"} (ratio ${fmt(r.single_ratio, 1)})</b></div>
        <div class="kv"><span>多历元 固定/正确</span><b>${r.multi_success ? "✓" : "✗"} / ${r.multi_correct ? "✓" : "✗"} (ratio ${fmt(r.multi_ratio, 1)})</b></div>
        <div class="kv"><span>浮点解残差 RMS</span><b>${fmt(r.multi_float_residual_rms, 3)} cycles</b></div>`;
    } catch (e) {
      showError(out, e);
    }
  });

  // ================= C. Atmosphere / tomography =================
  $("btn-tomo").addEventListener("click", () => {
    const out = $("tomo-summary");
    out.className = "result";
    out.textContent = "计算中…";
    setTimeout(() => {
      try {
        const r = wasm.tomography_simulate(
          parseInt($("tomo-stations").value, 10),
          parseInt($("tomo-sats").value, 10),
          parseInt($("tomo-nh").value, 10),
          num("tomo-noise"), num("tomo-extent"), num("tomo-damp"),
          parseInt($("tomo-seed").value, 10),
        );
        out.innerHTML = `
          <div class="kv"><span>观测数</span><b>${r.n_observations}</b></div>
          <div class="kv"><span>体素网格</span><b>${r.n_lat} × ${r.n_lon} × ${r.n_layers}</b></div>
          <div class="kv"><span>RMS 误差</span><b>${fmt(r.rms_error_ppm, 2)} ppm</b></div>
          <div class="kv"><span>相关系数</span><b>${fmt(r.correlation, 3)}</b></div>`;
        const n = r.n_lat * r.n_lon;
        const z = [];
        for (let i = 0; i < r.n_lat; i++) {
          z.push(Array.from(r.solved_field.slice(i * r.n_lon, (i + 1) * r.n_lon)));
        }
        Plotly.newPlot(
          "tomo-chart",
          [{ z, type: "heatmap", colorscale: "Turbo" }],
          chartLayout("层析反演（底层湿折射率，ppm）", "经度格点", "纬度格点"),
        );
        void n;
      } catch (e) {
        showError(out, e);
      }
    }, 20);
  });

  $("btn-tropo").addEventListener("click", () => {
    try {
      const d = wasm.troposphere_delay(
        num("tropo-ztd"), num("tropo-el"), num("tropo-lat"),
        parseInt($("tropo-doy").value, 10), 0.9,
      );
      $("atmo-calc").className = "result";
      $("atmo-calc").textContent = `对流层斜延迟: ${fmt(d, 4)} m`;
    } catch (e) {
      showError($("atmo-calc"), e);
    }
  });

  $("btn-iono").addEventListener("click", () => {
    try {
      const d = wasm.iono_delay(
        num("iono-tec"), num("tropo-el"), num("iono-freq") * 1e9,
      );
      $("atmo-calc").className = "result";
      $("atmo-calc").textContent = `电离层斜延迟: ${fmt(d, 4)} m`;
    } catch (e) {
      showError($("atmo-calc"), e);
    }
  });

  // ================= D. 3D constellation =================
  $("btn-globe").addEventListener("click", () => {
    const out = $("globe-summary");
    out.className = "result";
    out.textContent = "计算中…";
    setTimeout(() => {
      try {
        const r = wasm.constellation_frames(
          $("globe-tle").value,
          num("globe-start"),
          num("globe-step"),
          parseInt($("globe-frames").value, 10),
        );
        const extract = (frame) => ({
          x: frame.filter((_, i) => i % 3 === 0),
          y: frame.filter((_, i) => i % 3 === 1),
          z: frame.filter((_, i) => i % 3 === 2),
        });
        const f0 = extract(r.frames[0]);

        const N = 40;
        const R = 6371;
        const ex = [], ey = [], ez = [];
        for (let i = 0; i < N; i++) {
          const lat = -Math.PI / 2 + (Math.PI * i) / (N - 1);
          const rx = [], ry = [], rz = [];
          for (let j = 0; j < N; j++) {
            const lon = -Math.PI + (2 * Math.PI * j) / (N - 1);
            rx.push(R * Math.cos(lat) * Math.cos(lon));
            ry.push(R * Math.cos(lat) * Math.sin(lon));
            rz.push(R * Math.sin(lat));
          }
          ex.push(rx);
          ey.push(ry);
          ez.push(rz);
        }

        const earth = {
          type: "surface", x: ex, y: ey, z: ez,
          colorscale: [[0, css("--dark", "#0D1721")], [1, css("--panel", "#1B242E")]],
          opacity: 0.55, showscale: false, hoverinfo: "skip",
        };
        const sats = {
          type: "scatter3d", mode: "markers",
          x: f0.x, y: f0.y, z: f0.z,
          text: r.names, hovertemplate: "%{text}<extra></extra>",
          marker: { size: 3, color: css("--accent", "#F4F764") },
        };
        const frames = r.frames.map((fr, idx) => {
          const p = extract(fr);
          return { name: String(idx), data: [{ x: p.x, y: p.y, z: p.z }] };
        });
        const layout = {
          ...chartLayout("3D 星座", "X [km]", "Y [km]"),
          scene: {
            xaxis: { title: "X [km]", gridcolor: css("--line", "#3F4851") },
            yaxis: { title: "Y [km]", gridcolor: css("--line", "#3F4851") },
            zaxis: { title: "Z [km]", gridcolor: css("--line", "#3F4851") },
            aspectmode: "data",
            bgcolor: css("--dark", "#0D1721"),
          },
          updatemenus: [{
            type: "buttons",
            buttons: [{
              label: "播放", method: "animate",
              args: [null, { frame: { duration: 200, redraw: true }, fromcurrent: true, transition: { duration: 0 } }],
            }],
          }],
        };
        Plotly.newPlot("globe-chart", [earth, sats], layout)
          .then(() => Plotly.addFrames("globe-chart", frames));
        out.innerHTML = `<div class="kv"><span>卫星数 / 帧数</span><b>${r.n_sats} / ${r.frames.length}</b></div>`;
      } catch (e) {
        showError(out, e);
      }
    }, 20);
  });
}

init()
  .then(boot)
  .catch((err) => {
    $("version").textContent = "WASM 加载失败: " + err;
    console.error(err);
  });
