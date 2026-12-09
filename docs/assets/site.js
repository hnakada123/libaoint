/* SPDX-License-Identifier: Apache-2.0
 * Offline UI helpers for libaoint documentation: theme toggle, tabs, copy code.
 */
(function () {
  var root = document.documentElement;
  var saved = null;
  try {
    saved = localStorage.getItem('libaoint-docs-theme');
  } catch (e) {}
  if (saved === 'light' || saved === 'dark') {
    root.setAttribute('data-theme', saved);
  }

  function currentTheme() {
    var attr = root.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light';
  }

  function syncThemeButtons() {
    var t = currentTheme();
    var btns = document.querySelectorAll('[data-theme-toggle]');
    for (var i = 0; i < btns.length; ++i) {
      btns[i].textContent = t === 'dark' ? '☀ Light' : '☾ Dark';
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    syncThemeButtons();

    var btns = document.querySelectorAll('[data-theme-toggle]');
    for (var i = 0; i < btns.length; ++i) {
      btns[i].addEventListener('click', function () {
        var next = currentTheme() === 'dark' ? 'light' : 'dark';
        root.setAttribute('data-theme', next);
        try {
          localStorage.setItem('libaoint-docs-theme', next);
        } catch (e) {}
        syncThemeButtons();
        window.dispatchEvent(new Event('resize'));
      });
    }

    // Interactive tab groups
    var tabGroups = document.querySelectorAll('[data-tabs]');
    for (var g = 0; g < tabGroups.length; ++g) {
      (function (group) {
        var buttons = group.querySelectorAll('.tab-btn');
        var panes = group.querySelectorAll('.tab-pane');
        for (var b = 0; b < buttons.length; ++b) {
          (function (idx) {
            buttons[idx].addEventListener('click', function () {
              for (var k = 0; k < buttons.length; ++k) {
                buttons[k].classList.toggle('active', k === idx);
              }
              for (var p = 0; p < panes.length; ++p) {
                panes[p].classList.toggle('active', p === idx);
              }
            });
          })(b);
        }
      })(tabGroups[g]);
    }

    // Copy buttons on code blocks
    var pres = document.querySelectorAll('pre[data-copyable]');
    for (var p = 0; p < pres.length; ++p) {
      (function (pre) {
        var code = pre.querySelector('code');
        if (!code || !navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') return;
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'copy-btn';
        btn.textContent = 'Copy';
        btn.addEventListener('click', function () {
          navigator.clipboard.writeText(code.textContent).then(function () {
            btn.textContent = 'Copied';
            setTimeout(function () {
              btn.textContent = 'Copy';
            }, 1400);
          }).catch(function () {});
        });
        pre.appendChild(btn);
      })(pres[p]);
    }
  });
})();
