// libaoint ドキュメント：コードのコピーボタンと目次の現在位置表示
(() => {
  "use strict";

  const copyText = async (text) => {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.append(area);
    area.select();
    const copied = document.execCommand("copy");
    area.remove();
    if (!copied) {
      throw new Error("copy failed");
    }
  };

  for (const pre of document.querySelectorAll("pre")) {
    let block = pre.parentElement;
    if (!block.classList.contains("code-block")) {
      block = document.createElement("div");
      block.className = "code-block code-block--float";
      pre.replaceWith(block);
      block.append(pre);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "code-copy";
    button.textContent = "コピー";
    button.setAttribute("aria-live", "polite");
    let timer = 0;
    button.addEventListener("click", async () => {
      try {
        await copyText(pre.textContent);
        button.textContent = "コピーしました";
      } catch {
        button.textContent = "コピーできませんでした";
      }
      clearTimeout(timer);
      timer = setTimeout(() => { button.textContent = "コピー"; }, 2000);
    });
    const head = block.querySelector(":scope > .code-head");
    (head ?? block).append(button);
  }

  const tocLinks = [...document.querySelectorAll('.toc a[href^="#"]')];
  const sections = tocLinks
    .map((link) => document.getElementById(decodeURIComponent(link.hash.slice(1))))
    .filter(Boolean);
  if (sections.length === 0) {
    return;
  }
  let pending = false;
  const update = () => {
    pending = false;
    let current = sections[0];
    for (const section of sections) {
      if (section.getBoundingClientRect().top <= 120) {
        current = section;
      }
    }
    for (const link of tocLinks) {
      const active = link.hash === `#${current.id}`;
      link.classList.toggle("is-current", active);
      if (active) {
        link.setAttribute("aria-current", "location");
      } else {
        link.removeAttribute("aria-current");
      }
    }
  };
  addEventListener("scroll", () => {
    if (!pending) {
      pending = true;
      requestAnimationFrame(update);
    }
  }, { passive: true });
  update();
})();
