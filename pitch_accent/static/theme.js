"use strict";

const mode = document.getElementById("mode");
mode.addEventListener("click", () => {
  const dark = document.documentElement.toggleAttribute("data-alt");
  mode.textContent = dark ? "Light mode" : "Dark mode";
});
