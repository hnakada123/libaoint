// libaoint ドキュメント：コードのコピーボタンと目次の現在位置表示
(() => {
  "use strict";

  // ボタンの文言はページの言語（html の lang 属性）に合わせる
  const labels = document.documentElement.lang === "en"
    ? { copy: "Copy", copied: "Copied", failed: "Copy failed" }
    : { copy: "コピー", copied: "コピーしました", failed: "コピーできませんでした" };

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
    button.textContent = labels.copy;
    button.setAttribute("aria-live", "polite");
    let timer = 0;
    button.addEventListener("click", async () => {
      try {
        await copyText(pre.textContent);
        button.textContent = labels.copied;
      } catch {
        button.textContent = labels.failed;
      }
      clearTimeout(timer);
      timer = setTimeout(() => { button.textContent = labels.copy; }, 2000);
    });
    const head = block.querySelector(":scope > .code-head");
    (head ?? block).append(button);
  }

  const tocLinks = [...document.querySelectorAll('.toc-bar a[href^="#"]')];
  const sections = tocLinks
    .map((link) => document.getElementById(decodeURIComponent(link.hash.slice(1))))
    .filter(Boolean);
  if (sections.length === 0) {
    return;
  }
  const bar = tocLinks[0].closest("ol");
  const barHeight = () => bar.closest(".toc-bar").getBoundingClientRect().height;
  let shown = null;
  let pending = false;
  const update = () => {
    pending = false;
    let current = sections[0];
    for (const section of sections) {
      if (section.getBoundingClientRect().top <= barHeight() + 48) {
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
    // 狭い画面で横にはみ出した現在の項目を、目次バーの中で見える位置まで横スクロールする
    const active = tocLinks.find((link) => link.hash === `#${current.id}`);
    if (active && active !== shown) {
      shown = active;
      const linkBox = active.getBoundingClientRect();
      const barBox = bar.getBoundingClientRect();
      if (linkBox.left < barBox.left || linkBox.right > barBox.right) {
        bar.scrollLeft += linkBox.left - barBox.left - 16;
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
