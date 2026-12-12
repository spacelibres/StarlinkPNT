(() => {
  const button = document.getElementById("nav-toggle");
  const bar = document.querySelector(".topbar");
  if (!button || !bar) return;
  button.addEventListener("click", () => {
    const open = bar.classList.toggle("nav-open");
    button.setAttribute("aria-expanded", String(open));
  });
})();
