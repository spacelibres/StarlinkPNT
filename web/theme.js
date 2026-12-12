(function () {
  "use strict";

  const THEMES = {
  "electric-orbit": {
    "label": "01 电光轨道",
    "hex": "#007BFF",
    "tokens": {
      "--primary": "#007BFF",
      "--secondary": "#FF3733",
      "--accent": "#F4F764",
      "--navy": "#F1F5F9",
      "--blue": "#007BFF",
      "--dark": "#0D1721",
      "--cloud": "#0D1721",
      "--card": "#1F2932",
      "--line": "#3F4851",
      "--muted": "#B1B7BD",
      "--panel": "#1B242E",
      "--success": "#176E55",
      "--warning": "#845A0B",
      "--danger": "#C01C34",
      "--on-primary": "#000000",
      "--theme-primary-rgb": "0,123,255",
      "--theme-deep-rgb": "13,23,33"
    },
    "logo": {
      "ink": "#F1F5F9",
      "primary": "#007BFF"
    }
  },
  "aurora-jump": {
    "label": "02 极光跃迁",
    "hex": "#12D6B0",
    "tokens": {
      "--primary": "#12D6B0",
      "--secondary": "#CE43EF",
      "--accent": "#F7DA64",
      "--navy": "#F1F9F7",
      "--blue": "#12D6B0",
      "--dark": "#0D211D",
      "--cloud": "#0D211D",
      "--card": "#1F322E",
      "--line": "#3F514D",
      "--muted": "#B1BDBA",
      "--panel": "#1B2E2A",
      "--success": "#18724E",
      "--warning": "#7B610A",
      "--danger": "#C01C2E",
      "--on-primary": "#000000",
      "--theme-primary-rgb": "18,214,176",
      "--theme-deep-rgb": "13,33,29"
    },
    "logo": {
      "ink": "#F1F9F7",
      "primary": "#12D6B0"
    }
  },
  "nebula-spectrum": {
    "label": "03 星云光谱",
    "hex": "#A15AFF",
    "tokens": {
      "--primary": "#A15AFF",
      "--secondary": "#FF33FC",
      "--accent": "#647AF7",
      "--navy": "#F4F1F9",
      "--blue": "#A15AFF",
      "--dark": "#160D21",
      "--cloud": "#160D21",
      "--card": "#281F32",
      "--line": "#473F51",
      "--muted": "#B6B1BD",
      "--panel": "#231B2E",
      "--success": "#176E56",
      "--warning": "#7B5C0A",
      "--danger": "#BC1D1B",
      "--on-primary": "#000000",
      "--theme-primary-rgb": "161,90,255",
      "--theme-deep-rgb": "22,13,33"
    },
    "logo": {
      "ink": "#F4F1F9",
      "primary": "#A15AFF"
    }
  },
  "solar-storm": {
    "label": "04 太阳风暴",
    "hex": "#FF6A3D",
    "tokens": {
      "--primary": "#FF6A3D",
      "--secondary": "#33FFC8",
      "--accent": "#648BF7",
      "--navy": "#F9F3F1",
      "--blue": "#FF6A3D",
      "--dark": "#21120D",
      "--cloud": "#21120D",
      "--card": "#32241F",
      "--line": "#51443F",
      "--muted": "#BDB4B1",
      "--panel": "#2E201B",
      "--success": "#176E56",
      "--warning": "#7F5C0A",
      "--danger": "#BC251B",
      "--on-primary": "#000000",
      "--theme-primary-rgb": "255,106,61",
      "--theme-deep-rgb": "33,18,13"
    },
    "logo": {
      "ink": "#F9F3F1",
      "primary": "#FF6A3D"
    }
  },
  "deep-space-oasis": {
    "label": "05 深空绿洲",
    "hex": "#15BDAD",
    "tokens": {
      "--primary": "#15BDAD",
      "--secondary": "#EB47A9",
      "--accent": "#F79F64",
      "--navy": "#F1F9F8",
      "--blue": "#15BDAD",
      "--dark": "#0D211F",
      "--cloud": "#0D211F",
      "--card": "#1F3230",
      "--line": "#3F514F",
      "--muted": "#B1BDBB",
      "--panel": "#1B2E2C",
      "--success": "#176E54",
      "--warning": "#7F5D0A",
      "--danger": "#C51C1E",
      "--on-primary": "#000000",
      "--theme-primary-rgb": "21,189,173",
      "--theme-deep-rgb": "13,33,31"
    },
    "logo": {
      "ink": "#F1F9F8",
      "primary": "#15BDAD"
    }
  },
  "acid-future": {
    "label": "06 酸性未来",
    "hex": "#CBEA35",
    "tokens": {
      "--primary": "#CBEA35",
      "--secondary": "#46CFEC",
      "--accent": "#F764DE",
      "--navy": "#F7F9F1",
      "--blue": "#CBEA35",
      "--dark": "#1E210D",
      "--cloud": "#1E210D",
      "--card": "#2F321F",
      "--line": "#4E513F",
      "--muted": "#BABDB1",
      "--panel": "#2B2E1B",
      "--success": "#176E5A",
      "--warning": "#895B0B",
      "--danger": "#C51C1C",
      "--on-primary": "#000000",
      "--theme-primary-rgb": "203,234,53",
      "--theme-deep-rgb": "30,33,13"
    },
    "logo": {
      "ink": "#F7F9F1",
      "primary": "#CBEA35"
    }
  }
};
  const STORAGE_KEY = "leosop.theme";
  const DEFAULT_THEME = "electric-orbit";
  const SVG_COLORS = { ink: "#edf4ff", primary: "#2997ff" };
  let current = DEFAULT_THEME;
  const svgCache = new Map();

  const root = document.documentElement;
  const store = {
    get() { try { return localStorage.getItem(STORAGE_KEY); } catch (e) { return null; } },
    set(value) { try { localStorage.setItem(STORAGE_KEY, value); } catch (e) { /* ignore */ } }
  };

  function themeFor(key) {
    return THEMES[key] || THEMES[DEFAULT_THEME];
  }

  async function fetchText(url) {
    const response = await fetch(url, { cache: "no-cache" });
    if (!response.ok) throw new Error("failed to load " + url);
    return response.text();
  }

  async function themedSvg(url, theme) {
    const key = url + "|" + current;
    if (svgCache.has(key)) return svgCache.get(key);
    let text = await fetchText(url);
    text = text
      .split(SVG_COLORS.ink).join(theme.logo.ink)
      .split(SVG_COLORS.ink.toUpperCase()).join(theme.logo.ink)
      .split(SVG_COLORS.primary).join(theme.logo.primary)
      .split(SVG_COLORS.primary.toUpperCase()).join(theme.logo.primary)
      .split("#002044").join(theme.logo.ink)
      .split("#007BFF").join(theme.logo.primary)
      .split("#007bff").join(theme.logo.primary);
    const blob = new Blob([text], { type: "image/svg+xml" });
    const objectUrl = URL.createObjectURL(blob);
    svgCache.set(key, objectUrl);
    return objectUrl;
  }

  async function recolorLogos(theme) {
    try {
      const horizontal = await themedSvg("assets/leosop-horizontal-reverse.svg", theme);
      const icon = await themedSvg("assets/leosop-icon-reverse.svg", theme);
      document.querySelectorAll(".brand-wordmark, .footer-logo").forEach((img) => {
        img.src = horizontal;
      });
      document.querySelectorAll(".brand-icon").forEach((img) => {
        img.src = icon;
      });
      const favicon = await themedSvg("assets/favicon.svg", theme);
      document.querySelectorAll('link[rel="icon"][type="image/svg+xml"]').forEach((link) => {
        link.href = favicon;
      });
    } catch (e) {
      /* keep the default SVG if the recolored copy cannot be produced */
    }
  }

  function buildSelect() {
    const actions = document.querySelector(".topbar-actions");
    if (!actions || actions.querySelector(".theme-select")) return;
    const select = document.createElement("select");
    select.id = "theme-select";
    select.className = "theme-select";
    select.setAttribute("aria-label", "配色方案");
    for (const [key, theme] of Object.entries(THEMES)) {
      const option = document.createElement("option");
      option.value = key;
      option.textContent = theme.label;
      select.appendChild(option);
    }
    select.addEventListener("change", () => apply(select.value));
    actions.insertBefore(select, actions.firstChild);
  }

  function apply(key, persist) {
    const theme = themeFor(key);
    current = Object.keys(THEMES).find((name) => THEMES[name] === theme) || DEFAULT_THEME;
    for (const [name, value] of Object.entries(theme.tokens)) {
      root.style.setProperty(name, value);
    }
    root.dataset.theme = current;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme.tokens["--dark"]);
    document.querySelectorAll(".theme-select").forEach((select) => {
      select.value = current;
    });
    recolorLogos(theme);
    if (persist !== false) store.set(current);
    window.dispatchEvent(new CustomEvent("leosop-theme", { detail: theme }));
  }

  function init() {
    buildSelect();
    const saved = store.get();
    apply(THEMES[saved] ? saved : DEFAULT_THEME, false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }

  window.LeoSOPTheme = {
    apply,
    themes: THEMES,
    get current() { return current; },
  };
})();
