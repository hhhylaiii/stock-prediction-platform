(function (global) {
  'use strict';

  const KEY = 'twp-prefs';
  const CHOICES = { updown: ['red-up', 'green-up'], theme: ['dark', 'light'] };
  const doc = global.document;
  const root = doc.documentElement;
  const listeners = [];
  let cache = {};

  function read() {
    let saved = null;
    try { saved = JSON.parse(global.localStorage.getItem(KEY)); } catch (e) { saved = null; }
    const valid = saved !== null && typeof saved === 'object' && !Array.isArray(saved);
    const prefs = {};
    Object.keys(CHOICES).forEach(name => {
      const value = valid ? saved[name] : undefined;
      prefs[name] = CHOICES[name].includes(value) ? value : CHOICES[name][0];
    });
    return prefs;
  }

  let current = read();
  const apply = () => Object.keys(current).forEach(name => root.setAttribute('data-' + name, current[name]));
  apply();

  function color(name) {
    if (!(name in cache)) cache[name] = global.getComputedStyle(root).getPropertyValue('--' + name).trim();
    return cache[name];
  }

  function alpha(name, opacity) {
    const key = name + '/' + opacity;
    if (!(key in cache)) {
      const hex = /^#([0-9a-f]{6})$/i.exec(color(name));
      const n = hex ? parseInt(hex[1], 16) : 0;
      cache[key] = hex ? 'rgba(' + (n >> 16) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + opacity + ')' : color(name);
    }
    return cache[key];
  }

  function onChange(fn) {
    listeners.push(fn);
    return () => { const i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); };
  }

  function save() {
    try { global.localStorage.setItem(KEY, JSON.stringify(current)); } catch (e) { return; }
  }

  function set(name, value) {
    if (!CHOICES[name] || !CHOICES[name].includes(value) || current[name] === value) return;
    current = Object.assign({}, current, { [name]: value });
    save();
    cache = {};
    apply();
    listeners.slice().forEach(fn => fn(current));
  }

  function bindPanel() {
    const toggle = doc.getElementById('prefs-toggle');
    const panel = doc.getElementById('prefs-panel');
    if (!toggle || !panel) return;
    const sync = () => panel.querySelectorAll('[data-pref]').forEach(b => b.setAttribute('aria-pressed', String(current[b.dataset.pref] === b.dataset.value)));
    const open = show => { panel.hidden = !show; toggle.setAttribute('aria-expanded', String(show)); };
    sync();
    toggle.addEventListener('click', () => open(panel.hidden));
    panel.addEventListener('click', e => {
      const b = e.target.closest('[data-pref]');
      if (b) { set(b.dataset.pref, b.dataset.value); sync(); }
    });
    doc.addEventListener('pointerdown', e => { if (!panel.hidden && !panel.contains(e.target) && !toggle.contains(e.target)) open(false); });
    doc.addEventListener('keydown', e => { if (e.key === 'Escape' && !panel.hidden) { open(false); toggle.focus(); } });
  }

  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', bindPanel);
  else bindPanel();

  global.TwpPrefs = { CHOICES: CHOICES, get: () => current, set: set, color: color, alpha: alpha, onChange: onChange };
})(window);
